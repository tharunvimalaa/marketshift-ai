"""End-to-end check on SYNTHETIC data: no network, GPU or credentials. Writes to artifacts/smoke, never to real results."""
import json
import os
import shutil
import subprocess
import sys

os.environ["MARKETSHIFT_ARTIFACTS"] = "artifacts/smoke"
os.environ.setdefault("OMP_NUM_THREADS", "4")
from marketshift.config import ART, ROOT, load_config
from marketshift.datasets.synthetic import generate_events, write_tardis_csv

cfg = load_config("smoke")
hf = cfg["hf"]
raw = ROOT / cfg["paths"]["raw"] / hf["exchange"]
for d in (ART, ROOT / "data/smoke"):
    shutil.rmtree(d, ignore_errors=True)
ART.mkdir(parents=True)
jobs = [(str(d), s, k) for ds in hf["splits"].values() for d in ds for k, s in enumerate(hf["assets"])]
jobs += [(str(d), hf["reserved_asset"], 2) for ds in hf["reserved_splits"].values() for d in ds]
for i, (day, sym, k) in enumerate(jobs):
    import datetime as dt

    start = int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC).timestamp()) * 1_000_000
    ev = generate_events(1500, seed=100 + i, rate=25, mid0=[30_000, 2_000, 150][k] * 1.0, start=start)
    write_tardis_csv(ev, raw / "incremental_book_L2" / day / f"{sym}.csv.gz", raw / "trades" / day / f"{sym}.csv.gz", sym)
(ART / "SYNTHETIC").write_text("All results in this directory come from generated data and carry no research meaning.\n")


def run(script: str, *args: str) -> None:
    print(f"\n### {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts" / script), *args], check=True, cwd=ROOT)


P = ("--profile", "smoke")
run("prepare_data.py", *P, "--which", "hf")
run("train_baselines.py", *P, "--trials", "2", "--tune-stride", "2")
run("train_models.py", *P, "--arch", "tcn", "--seeds", "1", "--epochs", "3")
run("select_model.py", "--profile", "smoke", "--iters", "300")
run("predict.py", *P, "--family", "baseline")
run("predict.py", *P, "--family", "neural")
run("evaluate.py", *P, "--reps", "100")
run("simulate.py", *P, "--every", "120", "--latency-ms", "100", "0")
s = json.loads((ART / "simulations/summary.json").read_text())
assert s["scenarios"], "simulation produced no scenarios"
run("verify_native.py", *P)
print("\nSMOKE PASSED (synthetic data)")
