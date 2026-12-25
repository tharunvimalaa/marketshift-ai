"""Raw files -> features, targets, books and a data-quality report."""
import argparse
import json

from marketshift.config import ART, load_config
from marketshift.preprocessing.sessions import prepare_hf, prepare_hourly

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--which", default="all", choices=["all", "hourly", "hf"])
a = p.parse_args()
cfg = load_config(a.profile)
out = ART / "data_quality"
out.mkdir(parents=True, exist_ok=True)
for name, fn in (("hourly", prepare_hourly), ("hf", prepare_hf)):
    if a.which in ("all", name) and name in cfg:
        rep = fn(cfg)
        (out / f"{name}.json").write_text(json.dumps(rep, indent=1))
        ok = [r for r in rep if not r.get("missing")]
        print(f"{name}: {len(ok)} sessions, {len(rep) - len(ok)} missing, "
              f"{sum(r['valid'] for r in ok)}/{sum(r['samples'] for r in ok)} valid samples")
