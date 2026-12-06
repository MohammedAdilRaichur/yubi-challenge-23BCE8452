"""End-to-end 50-account, 504-day integration, determinism, and artifact verification tests."""

from __future__ import annotations

import json
from pathlib import Path

from apms.config import SimulationConfig
from apms.orchestrator.engine import SimulationOrchestrator
from apms.reporting.audit_ledger import AuditLedger
from apms.reporting.report_generator import ReportGenerator


def test_full_50_account_504_day_simulation_zero_breaches(tmp_path: Path) -> None:
    config = SimulationConfig(
        num_accounts=50,
        num_days=504,
        seed=42,
        output_dir=str(tmp_path),
    )
    result = SimulationOrchestrator(config=config).run()

    assert len(result.clients) == 50
    assert len(result.snapshots) == 504
    assert result.stats.compliance_breaches == 0
    assert result.stats.unsuitable_trades == 0
    assert result.stats.orders_executed > 0
    assert result.elapsed_seconds < 180.0
    assert result.ledger.verify_chain() is True

    # Verify every account ends with non-negative cash and zero short positions
    for client in result.clients:
        pf = result.portfolios[client.client_id]
        assert pf.cash >= 0.0
        assert pf.nav > 0.0
        for pos in pf.positions.values():
            assert pos.quantity >= 0.0

    reporter = ReportGenerator()
    summary = reporter.build_summary(result)
    summary_path, ledger_path = reporter.export_artifacts(result, summary, output_dir=tmp_path)

    assert summary_path.exists()
    assert ledger_path.exists()
    assert AuditLedger.verify_jsonl(ledger_path) is True

    parsed = json.loads(summary_path.read_text(encoding="utf-8"))
    assert parsed["compliance_and_execution"]["compliance_breaches"] == 0
    assert parsed["compliance_and_execution"]["unsuitable_trades"] == 0
    assert parsed["compliance_and_execution"]["audit_chain_verified"] is True
    assert len(parsed["accounts"]) == 50


def test_simulation_is_bit_for_bit_reproducible() -> None:
    cfg = SimulationConfig(num_accounts=10, num_days=120, seed=123)
    run1 = SimulationOrchestrator(config=cfg).run()
    run2 = SimulationOrchestrator(config=cfg).run()

    assert len(run1.ledger) == len(run2.ledger)
    assert run1.ledger.entries[-1].entry_hash == run2.ledger.entries[-1].entry_hash
    for cid in run1.portfolios:
        assert run1.portfolios[cid].nav == run2.portfolios[cid].nav
