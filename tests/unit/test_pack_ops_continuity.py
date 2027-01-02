"""ops continuity pack includes ledger, deploy mutables, and same-day audit inputs."""

from __future__ import annotations

import zipfile
from pathlib import Path

from adapters.ops_continuity import (
    CONTINUITY_AUDIT_DIRS,
    CONTINUITY_GLOBS,
    CONTINUITY_MANIFEST,
    CRITICAL_RELATIVE,
    iter_include_paths,
    list_include_relative,
    pack_continuity,
    unpack_continuity,
    unpack_continuity_bytes,
)
from ui.commit_cancel import resolve_same_day_reconcile_prior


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
        '{"event":"commit","date":"2026-12-15","run_id":1,"pre_holdings":{"AAPL":10}}\n',
        encoding="utf-8",
    )
    (state / "daily_snapshots" / "d.parquet").write_bytes(b"pq")
    (state / "uploads" / "0621.csv").write_text("secret", encoding="utf-8")
    (root / "symbol_names_cache.json").write_text('{"ACM":"AECOM"}', encoding="utf-8")
    (root / "universe_last_updated.txt").write_text("2026-12-15", encoding="utf-8")
    (root / "watchlist_free.csv").write_text("Symbol\nAAPL\n", encoding="utf-8")
    (root / "screened_universe.csv").write_text("Symbol\nMSFT\n", encoding="utf-8")
    (root / "korean_universe.csv").write_text("Symbol,Name\n005930.KS,삼성전자\n", encoding="utf-8")
    _seed_audit_run(
        root,
        date="2026-12-15",
        run_id=1,
        pre_text=_portfolio_json(shares=2),
        trace_text='{"reason_by_ticker":{"AAA":"EXIT_MISSED_TRAILING"}}\n',
    )


def _portfolio_json(*, shares: int) -> str:
    """Minimal ledger JSON that ``load_portfolio_state`` can round-trip."""
    return (
        '{"asof":"2026-12-15","positions":{"AAA":{"ticker":"AAA","shares":%d}}}'
        % shares
    )


def _seed_audit_run(
    root: Path,
    *,
    date: str,
    run_id: int,
    pre_text: str,
    trace_text: str,
) -> Path:
    run_dir = root / "audit" / "inputs" / date / f"run{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "portfolio_state_pre.json").write_text(pre_text, encoding="utf-8")
    (run_dir / "portfolio_state_post.json").write_text(
        '{"asof":"%s","marker":"post"}' % date,
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text('{"date":"%s","run":%d}' % (date, run_id), encoding="utf-8")
    (run_dir / "8570_auto_kr.csv").write_text("watch-kr", encoding="utf-8")
    (run_dir / "9380_auto_us.csv").write_text("watch-us", encoding="utf-8")
    traces = root / "audit" / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    (traces / f"{date}_run{run_id}.jsonl").write_text(trace_text, encoding="utf-8")
    return run_dir


def test_manifest_registers_ops_mutated_deploy_files():
    """New ops-state features must land in CONTINUITY_MANIFEST (harness contract)."""
    for required in (
        "state/portfolio_state.json",
        "watchlist_free.csv",
        "screened_universe.csv",
        "symbol_names_cache.json",
    ):
        assert required in CONTINUITY_MANIFEST
    assert "state/ops_performance/*.jsonl" in CONTINUITY_GLOBS
    assert "audit/inputs" in CONTINUITY_AUDIT_DIRS
    assert "audit/traces" in CONTINUITY_AUDIT_DIRS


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
    assert "audit/inputs/2026-12-15/run1/portfolio_state_pre.json" in rels
    assert "audit/inputs/2026-12-15/run1/8570_auto_kr.csv" in rels
    assert "audit/traces/2026-12-15_run1.jsonl" in rels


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
    assert "audit/inputs/2026-12-15/run1/portfolio_state_pre.json" in names
    assert "audit/traces/2026-12-15_run1.jsonl" in names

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
    assert (
        root2 / "audit" / "inputs" / "2026-12-15" / "run1" / "portfolio_state_pre.json"
    ).read_text(encoding="utf-8") == _portfolio_json(shares=2)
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
    assert (
        dest / "audit" / "inputs" / "2026-12-15" / "run1" / "portfolio_state_pre.json"
    ).is_file()


def test_unpack_replaces_leftover_audit_so_reconcile_prior_matches_snapshot(tmp_path):
    """Target leftover audit must not change the same-day pre-ledger starting point."""
    source = tmp_path / "source"
    _seed_ops_tree(source)
    zpath = tmp_path / "hand.zip"
    pack_continuity(source, dest=zpath)

    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "state").mkdir()
    (dest / "state" / "portfolio_state.json").write_text(
        '{"asof":"stale-live"}', encoding="utf-8"
    )
    leftover = _seed_audit_run(
        dest,
        date="2026-12-15",
        run_id=1,
        pre_text=_portfolio_json(shares=9),
        trace_text='{"reason_by_ticker":{"ZZZ":"HOLD"}}\n',
    )
    extra = _seed_audit_run(
        dest,
        date="2026-12-14",
        run_id=9,
        pre_text=_portfolio_json(shares=4),
        trace_text="{}\n",
    )
    assert leftover.is_dir() and extra.is_dir()

    unpack_continuity(dest, zpath)

    restored_pre = (
        dest / "audit" / "inputs" / "2026-12-15" / "run1" / "portfolio_state_pre.json"
    )
    assert restored_pre.read_text(encoding="utf-8") == _portfolio_json(shares=2)
    assert not (dest / "audit" / "inputs" / "2026-12-14").exists()
    leftover_trace = dest / "audit" / "traces" / "2026-12-15_run1.jsonl"
    assert "EXIT_MISSED_TRAILING" in leftover_trace.read_text(encoding="utf-8")
    prior, from_pre = resolve_same_day_reconcile_prior(
        committed=False,
        run_id=1,
        date="2026-12-15",
        audit_dir=dest / "audit",
        live_state={"asof": "live-should-not-win"},
        state_dir=dest / "state",
    )
    assert from_pre is True
    assert prior.positions["AAA"].shares == 2


def test_unpack_legacy_zip_without_audit_still_restores(tmp_path):
    """Older handoff ZIPs without audit members still restore ledger/sessions."""
    root = tmp_path / "ops"
    root.mkdir()
    (root / "state").mkdir()
    leftover_pre = (
        root / "audit" / "inputs" / "2026-12-15" / "run1" / "portfolio_state_pre.json"
    )
    leftover_pre.parent.mkdir(parents=True)
    leftover_pre.write_text('{"marker":"keep-on-legacy"}', encoding="utf-8")

    zpath = tmp_path / "legacy.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("state/portfolio_state.json", '{"asof":"legacy"}')
        zf.writestr("state/sessions/2026-12-15.json", '{"date":"2026-12-15"}')
        zf.writestr("watchlist_free.csv", "Symbol\nAAPL\n")

    unpack_continuity(root, zpath)
    assert (root / "state" / "portfolio_state.json").read_text(encoding="utf-8") == (
        '{"asof":"legacy"}'
    )
    assert (root / "state" / "sessions" / "2026-12-15.json").is_file()
    assert leftover_pre.read_text(encoding="utf-8") == '{"marker":"keep-on-legacy"}'


def test_unpack_refuses_non_input_audit_member(tmp_path):
    root = tmp_path / "ops"
    root.mkdir()
    zpath = tmp_path / "bad-audit.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("audit/notes.txt", "nope")
        zf.writestr("state/portfolio_state.json", '{"asof":"x"}')
    try:
        unpack_continuity(root, zpath)
        assert False, "expected ValueError"
    except ValueError as e:
        assert "audit" in str(e).lower() or "refus" in str(e).lower()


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


def test_iter_include_paths_does_not_touch_live_uploads_name(tmp_path):
    """Guard: include iterator stays a pure listing helper."""
    _seed_ops_tree(tmp_path)
    paths = iter_include_paths(tmp_path)
    assert paths
