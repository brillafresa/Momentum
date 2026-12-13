"""ops handoff pack includes ledger/snapshots, never uploads."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "pack_ops_continuity",
    ROOT / "scripts" / "pack_ops_continuity.py",
)
assert _SPEC and _SPEC.loader
pack = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pack)


def test_iter_include_skips_uploads(tmp_path, monkeypatch):
    root = tmp_path
    state = root / "state"
    (state / "sessions").mkdir(parents=True)
    (state / "daily_snapshots").mkdir(parents=True)
    (state / "uploads").mkdir(parents=True)
    (state / "portfolio_state.json").write_text("{}", encoding="utf-8")
    (state / "breadth_history.csv").write_text("d\n", encoding="utf-8")
    (state / "latest_meta.json").write_text("{}", encoding="utf-8")
    (state / "sessions" / "2026-12-13.json").write_text("{}", encoding="utf-8")
    (state / "daily_snapshots" / "x.json").write_text("{}", encoding="utf-8")
    (state / "uploads" / "0621.csv").write_text("secret", encoding="utf-8")

    monkeypatch.setattr(pack, "ROOT", root)
    monkeypatch.setattr(pack, "STATE", state)

    rels = {p.relative_to(root).as_posix() for p in pack._iter_include_paths()}
    assert "state/portfolio_state.json" in rels
    assert "state/sessions/2026-12-13.json" in rels
    assert "state/uploads/0621.csv" not in rels


def test_pack_and_unpack_roundtrip(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    state = root / "state"
    (state / "sessions").mkdir(parents=True)
    (state / "daily_snapshots").mkdir(parents=True)
    (state / "portfolio_state.json").write_text('{"asof":"2026-12-13"}', encoding="utf-8")
    (state / "sessions" / "d.json").write_text('{"date":"2026-12-13"}', encoding="utf-8")
    (state / "breadth_history.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (state / "latest_meta.json").write_text("{}", encoding="utf-8")
    (state / "daily_snapshots" / "d.parquet").write_bytes(b"pq")
    (root / "symbol_names_cache.json").write_text('{"ACM":"AECOM"}', encoding="utf-8")

    monkeypatch.setattr(pack, "ROOT", root)
    monkeypatch.setattr(pack, "STATE", state)

    zpath = tmp_path / "hand.zip"
    pack.cmd_pack(zpath)
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
    assert "state/portfolio_state.json" in names
    assert "symbol_names_cache.json" in names
    assert all("uploads" not in n for n in names)

    # unpack into a fresh tree
    root2 = tmp_path / "ops"
    root2.mkdir()
    monkeypatch.setattr(pack, "ROOT", root2)
    pack.cmd_unpack(zpath)
    assert (root2 / "state" / "portfolio_state.json").read_text(encoding="utf-8") == (
        '{"asof":"2026-12-13"}'
    )


def test_unpack_refuses_uploads_member(tmp_path, monkeypatch):
    root = tmp_path / "ops"
    root.mkdir()
    zpath = tmp_path / "bad.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("state/uploads/0621.csv", "nope")
    monkeypatch.setattr(pack, "ROOT", root)
    try:
        pack.cmd_unpack(zpath)
        assert False, "expected SystemExit"
    except SystemExit as e:
        assert "refused" in str(e).lower() or "uploads" in str(e).lower()
