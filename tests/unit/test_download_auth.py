"""The Tardis key must reach Tardis only and never land in a manifest."""
import httpx

from marketshift.ingestion import download as d


def test_key_is_sent_to_tardis_only():
    assert d.auth_headers(f"{d.TARDIS}/coinbase/x.csv.gz", "k") == {"Authorization": "Bearer k"}
    for url in (f"{d.ZENODO}/1", "https://datasets.tardis.dev.evil.example/v1/x", "http://datasets.tardis.dev/v1/x"):
        assert d.auth_headers(url, "k") == {}
    assert d.auth_headers(f"{d.TARDIS}/x", None) == {}


def test_key_read_from_env_file_and_kept_out_of_manifest_and_redirects(tmp_path, monkeypatch):
    monkeypatch.delenv("TARDIS_API_KEY", raising=False)
    monkeypatch.setattr(d, "ROOT", tmp_path)
    assert d.tardis_key() is None
    (tmp_path / ".env").write_text("OTHER=1\nTARDIS_API_KEY=sekret\n")
    assert d.tardis_key() == "sekret"
    seen = []

    def handler(r: httpx.Request) -> httpx.Response:
        seen.append((r.url.host, r.headers.get("authorization")))
        if r.url.host == "datasets.tardis.dev":
            return httpx.Response(302, headers={"location": "https://cdn.example/f"})
        return httpx.Response(200, content=b"abc")

    item = d.Item(f"{d.TARDIS}/coinbase/f.csv.gz", tmp_path / "raw" / "f.csv.gz")
    with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as c:
        d.fetch(c, item, tmp_path / "man", 0, 3)
    assert seen == [("datasets.tardis.dev", "Bearer sekret"), ("cdn.example", None)]
    assert all("sekret" not in f.read_text() for f in (tmp_path / "man").iterdir())


def test_tardis_coinbase_data_needs_a_stated_permission(monkeypatch):
    import pytest

    monkeypatch.delenv("MARKETSHIFT_TARDIS_COINBASE_PERMISSION", raising=False)
    item = lambda ds, venue: d.Item("https://x.example", d.ROOT / "x", {"dataset": ds, "venue": venue})
    d.require_tardis_permission([item("zenodo", ""), item("lobstream", "coinbase"), item("tardis", "kraken")])
    with pytest.raises(SystemExit, match="data_licensing"):
        d.require_tardis_permission([item("tardis", "coinbase")])
    monkeypatch.setenv("MARKETSHIFT_TARDIS_COINBASE_PERMISSION", "yes")
    d.require_tardis_permission([item("tardis", "coinbase")])


def test_a_download_run_stops_at_the_permission_gate_before_any_request(monkeypatch):
    import pytest

    from marketshift.config import load_config

    monkeypatch.delenv("MARKETSHIFT_TARDIS_COINBASE_PERMISSION", raising=False)
    monkeypatch.setattr(d, "remote_size", lambda *_: pytest.fail("a request was made"))
    with pytest.raises(SystemExit, match="data_licensing"):
        d.run(load_config("local"), "tardis")
