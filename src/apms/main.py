"""CLI entry point for the Autonomous Portfolio Management System (APMS)."""

from __future__ import annotations

import typer

from apms.config import SimulationConfig
from apms.orchestrator.engine import SimulationOrchestrator
from apms.reporting.report_generator import ReportGenerator

app = typer.Typer(add_completion=False, help="Autonomous Portfolio Management System (APMS)")


@app.command()
def run_simulation(
    accounts: int = typer.Option(50, "--accounts", min=1, help="Number of client accounts."),
    days: int = typer.Option(504, "--days", min=2, help="Number of trading days to simulate."),
    seed: int = typer.Option(42, "--seed", help="Deterministic RNG seed."),
    output_dir: str = typer.Option(
        "artifacts", "--output-dir", help="Directory for summary_report.json and audit_ledger.jsonl."
    ),
) -> None:
    """Run end-to-end multi-agent simulation, verify audit chain, and emit reports."""
    config = SimulationConfig(
        num_accounts=accounts,
        num_days=days,
        seed=seed,
        output_dir=output_dir,
    )
    orchestrator = SimulationOrchestrator(config=config)
    result = orchestrator.run()

    reporter = ReportGenerator()
    summary = reporter.build_summary(result)
    summary_path, ledger_path = reporter.export_artifacts(result, summary, output_dir=output_dir)
    reporter.render_dashboard(summary, summary_path=summary_path, ledger_path=ledger_path)

    comp = summary["compliance_and_execution"]
    if (
        comp["compliance_breaches"] != 0
        or comp["unsuitable_trades"] != 0
        or not comp["audit_chain_verified"]
    ):
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
