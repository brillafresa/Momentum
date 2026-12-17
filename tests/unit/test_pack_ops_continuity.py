"""ops continuity pack includes ledger + ops-mutated deploy files; never uploads/audit."""

from __future__ import annotations

import zipfile
from pathlib import Path

from adapters.ops_continuity import (
    CONTINUITY_MANIFEST,
    CRITICAL_RELATIVE,
    pack_continuity,
    unpack_continuity,
    unpack_continuity_bytes,
    iter_include_paths,
    list_include_relative,
)


def _seed_ops_tree(root: Path) -> None:
    state = root / "state"
    (state / "sessions").mkdir(parents=True)
    (state / "daily_snapshots").mkdir(parents=True)
    (state / "uploads").mkdir(parents=True)
    (state / "portfolio_state.json").write_text('{"asof":"2026-12-15"}', encoding="utf-8")
    (state / "breadth_history.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (state / "latest_meta.json").write_text("{}", encoding="utf-8")
    (state / "settings.json").write_text('{"theme":"dark"}', encoding="utf-8")
    (state / "sessions" / "2026-12-15.json").write_text(
        '{"date":"2026-12-15","pre_holdings":{"AAPL":10}}',
        encoding="utf-8",
    )
    (state / "ops_performance").mkdir(parents=True)
    (state / "ops_performance" / "2026-12.jsonl").write_text(
        '{"event":"commit","date":"2026-12-15","pre_holdings":{"AAPL":10}}\n',
        encoding="utf-8",
    )
    (state / "daily_snapshots" / "d.parquet").write_bytes(b"pq")
    (state / "uploads" / "0621.csv").write_text("secret", encoding="utf-8")
    (root / "symbol_names_cache.json").write_text('{"ACM":"AECOM"}', encoding="utf-8")
    (root / "universe_last_updated.txt").write_text("2026-12-15", encoding="utf-8")
    (root / "watchlist_free.csv").write_text("Symbol\nAAPL\n", encoding="utf-8")
    (root / "screened_universe.csv").write_text("Symbol\nMSFT\n", encoding="utf-8")
    (root / "korean_universe.csv").write_text("Symbol,Name\n005930.KS,삼성전자\n", encoding="utf-8")


def test_manifest_registers_ops_mutated_deploy_files():
    """New ops-state features must land in CONTINUITY_MANIFEST (harness contract)."""
    from adapters.ops_continuity import CONTINUITY_GLOBS

    for required in (
        "state/portfolio_state.json",
        "watchlist_free.csv",
        "screened_universe.csv",
        "symbol_names_cache.json",
    ):
        assert required in CONTINUITY_MANIFEST
    assert "state/ops_performance/*.jsonl" in CONTINUITY_GLOBS


def test_iter_include_skips_uploads_and_includes_deploy_mutables(tmp_path):
    root = tmp_path
    _seed_ops_tree(root)
    rels = set(list_include_relative(root))
    assert "state/portfolio_state.json" in rels
    assert "state/sessions/2026-12-15.json" in rels
    assert "state/ops_performance/2026-12.jsonl" in rels
    assert "state/settings.json" in rels
    assert "watchlist_free.csv" in rels
    assert "screened_universe.csv" in rels
    assert "korean_universe.csv" in rels
    assert "universe_last_updated.txt" in rels
    assert "state/uploads/0621.csv" not in rels
    assert all("uploads" not in r for r in rels)


def test_pack_and_unpack_roundtrip_restores_key_state(tmp_path):
    root = tmp_path / "repo"
    _seed_ops_tree(root)

    zpath = tmp_path / "hand.zip"
    result = pack_continuity(root, dest=zpath)
    assert result.path == zpath
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
    assert "state/portfolio_state.json" in names
    assert "state/ops_performance/2026-12.jsonl" in names
    assert "watchlist_free.csv" in names
    assert "screened_universe.csv" in names
    assert "symbol_names_cache.json" in names
    assert all("uploads" not in n for n in names)
    assert all("audit" not in n for n in names)

    root2 = tmp_path / "ops"
    root2.mkdir()
    # mutate then restore
    (root2 / "state").mkdir()
    (root2 / "state" / "portfolio_state.json").write_text('{"asof":"stale"}', encoding="utf-8")
    unpack_continuity(root2, zpath)

    assert (root2 / "state" / "portfolio_state.json").read_text(encoding="utf-8") == (
        '{"asof":"2026-12-15"}'
    )
    assert (root2 / "watchlist_free.csv").read_text(encoding="utf-8") == "Symbol\nAAPL\n"
    assert (root2 / "screened_universe.csv").read_text(encoding="utf-8") == "Symbol\nMSFT\n"
    restored_session = (root2 / "state" / "sessions" / "2026-12-15.json").read_text(
        encoding="utf-8"
    )
    assert '"pre_holdings"' in restored_session
    restored_ledger = (root2 / "state" / "ops_performance" / "2026-12.jsonl").read_text(
        encoding="utf-8"
    )
    assert restored_ledger.startswith('{"event":"commit"')
    assert '"pre_holdings"' in restored_ledger
    assert not (root2 / "state" / "uploads").exists() or not any(
        (root2 / "state" / "uploads").iterdir()
    )


def test_pack_to_bytes_roundtrip(tmp_path):
    root = tmp_path / "repo"
    _seed_ops_tree(root)
    packed = pack_continuity(root, to_bytes=True)
    assert packed.blob and packed.size_bytes == len(packed.blob)
    assert packed.path is None

    dest = tmp_path / "ops2"
    dest.mkdir()
    unpack_continuity_bytes(dest, packed.blob)
    assert (dest / CRITICAL_RELATIVE).read_text(encoding="utf-8") == '{"asof":"2026-12-15"}'


def test_unpack_refuses_uploads_member(tmp_path):
    root = tmp_path / "ops"
    root.mkdir()
    zpath = tmp_path / "bad.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("state/uploads/0621.csv", "nope")
    try:
        unpack_continuity(root, zpath)
        assert False, "expected ValueError"
    except ValueError as e:
        assert "upload" in str(e).lower() or "refus" in str(e).lower()


def test_unpack_refuses_unknown_root_file(tmp_path):
    root = tmp_path / "ops"
    root.mkdir()
    zpath = tmp_path / "bad2.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("secrets.env", "x=1")
    try:
        unpack_continuity(root, zpath)
        assert False, "expected ValueError"
    except ValueError as e:
        assert "allowlist" in str(e).lower() or "refus" in str(e).lower()


def test_pack_refuses_without_portfolio_ledger(tmp_path):
    root = tmp_path / "empty"
    (root / "state" / "sessions").mkdir(parents=True)
    (root / "state" / "sessions" / "d.json").write_text("{}", encoding="utf-8")
    try:
        pack_continuity(root, dest=tmp_path / "x.zip")
        assert False, "expected ValueError"
    except ValueError as e:
        assert "portfolio_state" in str(e) or "REFUSE" in str(e)
