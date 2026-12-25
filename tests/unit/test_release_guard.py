"""Nothing private may reach a Docker build or the public copy."""
import pytest
from scripts import release_guard as g

from marketshift.config import ROOT


@pytest.mark.parametrize(("name", "text"), [(".env", "X=1"), ("a/.env.local", "X=1"), ("k.pem", "x"), ("a.py", "TARDIS_API_KEY=" + "abcdefgh1234"), ("b.md", "TD." + "abcdEFGH1234_x"), ("c.txt", "-----BEGIN RSA " + "PRIVATE KEY-----"),
                                           ("d.json", '"/Users/' + 'someone/x"'), ("e.parquet", "x"), ("m.onnx", "x"), ("big.json", "x" * (g.MAX_BYTES + 1)),
                                           ("f.json", '{"api_' + 'key": "abcd1234efgh5678"}'), ("g.yaml", "pass" + "word: hunter2hunter2"), ("h.py", "Authorization: Bear" + "er abcd1234efgh5678ij"),
                                           ("i.md", "https://me:" + "pass1234@example.com"), ("j.feather", "x"), ("k.arrow", "x")])
def test_scan_finds_planted_problems(tmp_path, name, text):
    (tmp_path / "ok.py").write_text("print('TARDIS_API_KEY')\n")
    assert g.scan(tmp_path) == []
    f = tmp_path / name
    f.parent.mkdir(exist_ok=True)
    f.write_text(text)
    assert len(g.scan(tmp_path)) == 1


def test_private_values_of_this_machine_are_found_but_not_printed(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "local_values", lambda: [b"very-private"])
    (tmp_path / "x.txt").write_text("a very-private b")
    assert g.scan(tmp_path) == ["x.txt: a private value from this machine"]


def test_docker_context_is_an_allowlist():
    rules = [r for r in (ROOT / ".dockerignore").read_text().splitlines() if r and not r.startswith("#")]
    allowed = {r[1:] for r in rules if r.startswith("!")}
    assert rules[0] == "*" and rules.index("**/.env*") > max(i for i, r in enumerate(rules) if r.startswith("!"))
    assert not allowed & {".env", ".git", "data", "artifacts", "docs", "."}


def test_public_list_shares_results_but_not_private_notes_or_binance_files():
    share = ["README.md", "docs/results.md", "docs/research_report.md", "artifacts/metrics/hf.json", "artifacts/simulations/fills.parquet", *g.MODELS]
    keep = ["PROJECT_SPEC.md", "BLOCKERS.md", "data/manifests/x.json", ".env", "docs/resume_bullets.md", "docs/interview_guide.md", "docs/demo_script.md",
            "artifacts/metrics/hf_crossvenue.json", "artifacts/experiments/hf-lstm-xv-s0.json", "artifacts/majors2026/data_quality/binance.json"]
    assert all(map(g.is_public, share)) and not any(map(g.is_public, keep))


def test_only_named_binaries_pass_in_the_public_copy(tmp_path):
    for f in ("artifacts/onnx/hf/lstm-s1.onnx", "artifacts/onnx/hf/other.onnx", "artifacts/predictions/a.npy", "notes.md"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x")
    bad = g.scan(tmp_path, shared=True)
    assert not [b for b in bad if "lstm-s1" in b] and {b.split(":")[0] for b in bad} == {"artifacts/onnx/hf/other.onnx", "artifacts/predictions/a.npy", "notes.md"}


def test_public_documents_link_only_to_public_files():
    import re

    broken = []
    for d in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        if g.is_public(d.relative_to(ROOT).as_posix()):
            for t in re.findall(r"\]\((?!https?:|#|mailto:)([^)#]+)", d.read_text()):
                f = (d.parent / t).resolve()
                if not f.exists() or not g.is_public(f.relative_to(ROOT).as_posix()):
                    broken.append((d.name, t))
    assert not broken


def test_exported_models_carry_no_paths_of_this_machine():
    from onnx import helper

    from marketshift.export.onnx_export import strip_debug

    n = helper.make_node("Relu", ["x"], ["y"])
    n.metadata_props.add(key="trace", value="File /some/" + "folder/x.py")
    m = helper.make_model(helper.make_graph([n], "g", [], []))
    helper.set_model_props(m, {"features": "a"})
    strip_debug(m)
    assert b"folder" not in m.SerializeToString() and m.metadata_props[0].value == "a"
