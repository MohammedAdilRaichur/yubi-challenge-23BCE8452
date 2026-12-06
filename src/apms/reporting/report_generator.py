"""Performance analytics, rich terminal dashboard, and JSON/JSONL artifact generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from apms.models.client import RiskTier

if TYPE_CHECKING:
    from apms.orchestrator.engine import SimulationResult


def compute_twr_series(navs: list[float], cashflows: list[float]) -> np.ndarray:
    """Compute daily time-weighted returns adjusting for external deposits/withdrawals."""
    if len(navs) < 2:
        return np.array([], dtype=float)
    rets = np.zeros(len(navs) - 1, dtype=float)
    for t in range(1, len(navs)):
        prev_nav = navs[t - 1]
        if prev_nav <= 0.0:
            rets[t - 1] = 0.0
        else:
            rets[t - 1] = (navs[t] - cashflows[t]) / prev_nav - 1.0
    return rets


def compute_max_drawdown(rets: np.ndarray) -> float:
    """Compute maximum peak-to-trough drawdown from a daily return series."""
    if len(rets) == 0:
        return 0.0
    wealth = np.cumprod(1.0 + rets)
    wealth = np.insert(wealth, 0, 1.0)
    peaks = np.maximum.accumulate(wealth)
    drawdowns = (wealth - peaks) / peaks
    return float(abs(np.min(drawdowns)))


class ReportGenerator:
    """Builds aggregate/per-account metrics, exports artifacts, and prints rich summary."""

    def build_summary(self, result: SimulationResult) -> dict[str, Any]:
        """Compute quantitative performance and compliance verification metrics."""
        chain_valid = result.ledger.verify_chain()
        rf = result.snapshots[0].risk_free_rate if result.snapshots else 0.045
        n_days = max(len(result.snapshots) - 1, 1)
        years = n_days / float(result.config.trading_days_per_year)

        account_summaries: list[dict[str, Any]] = []
        tier_buckets: dict[str, list[dict[str, Any]]] = {t.value: [] for t in RiskTier}

        total_initial_aum = 0.0
        total_final_aum = 0.0
        total_net_cf = 0.0

        for client in result.clients:
            cid = client.client_id
            navs = result.daily_nav_history[cid]
            cfs = result.daily_cashflow_history[cid]
            rets = compute_twr_series(navs, cfs)

            total_return = float(np.prod(1.0 + rets) - 1.0) if len(rets) > 0 else 0.0
            cagr = float((1.0 + total_return) ** (1.0 / max(years, 1e-6)) - 1.0)
            ann_vol = float(np.std(rets, ddof=1) * np.sqrt(252.0)) if len(rets) > 1 else 0.0
            ann_mean = float(np.mean(rets) * 252.0) if len(rets) > 0 else 0.0
            sharpe = float((ann_mean - rf) / ann_vol) if ann_vol > 1e-8 else 0.0
            max_dd = compute_max_drawdown(rets)

            init_nav = navs[0]
            final_nav = navs[-1]
            net_cf = float(sum(cfs))

            total_initial_aum += init_nav
            total_final_aum += final_nav
            total_net_cf += net_cf

            row = {
                "client_id": cid,
                "name": client.name,
                "risk_tier": client.risk_tier.value,
                "initial_nav": round(init_nav, 2),
                "final_nav": round(final_nav, 2),
                "net_cash_flows": round(net_cf, 2),
                "total_return_pct": round(total_return * 100.0, 2),
                "cagr_pct": round(cagr * 100.0, 2),
                "annualized_vol_pct": round(ann_vol * 100.0, 2),
                "sharpe_ratio": round(sharpe, 3),
                "max_drawdown_pct": round(max_dd * 100.0, 2),
                "final_cash_ratio_pct": round(
                    (result.portfolios[cid].cash / max(final_nav, 1e-6)) * 100.0, 2
                ),
            }
            account_summaries.append(row)
            tier_buckets[client.risk_tier.value].append(row)

        tier_summary: dict[str, dict[str, Any]] = {}
        for tier_name, rows in tier_buckets.items():
            if not rows:
                continue
            tier_summary[tier_name] = {
                "accounts": len(rows),
                "total_final_aum": round(sum(r["final_nav"] for r in rows), 2),
                "avg_return_pct": round(float(np.mean([r["total_return_pct"] for r in rows])), 2),
                "avg_cagr_pct": round(float(np.mean([r["cagr_pct"] for r in rows])), 2),
                "avg_vol_pct": round(float(np.mean([r["annualized_vol_pct"] for r in rows])), 2),
                "avg_sharpe": round(float(np.mean([r["sharpe_ratio"] for r in rows])), 3),
                "avg_max_drawdown_pct": round(
                    float(np.mean([r["max_drawdown_pct"] for r in rows])), 2
                ),
            }

        narrative = self._generate_committee_narrative(
            result=result,
            total_initial_aum=total_initial_aum,
            total_final_aum=total_final_aum,
            avg_sharpe=float(np.mean([r["sharpe_ratio"] for r in account_summaries]))
            if account_summaries
            else 0.0,
            avg_max_dd=float(np.mean([r["max_drawdown_pct"] for r in account_summaries]))
            if account_summaries
            else 0.0,
        )

        return {
            "simulation_metadata": {
                "accounts": len(result.clients),
                "trading_days": len(result.snapshots),
                "seed": result.config.seed,
                "elapsed_seconds": round(result.elapsed_seconds, 3),
                "llm_provider": result.config.llm_provider,
            },
            "aggregate_performance": {
                "initial_aum": round(total_initial_aum, 2),
                "final_aum": round(total_final_aum, 2),
                "net_external_cash_flows": round(total_net_cf, 2),
                "avg_total_return_pct": round(
                    float(np.mean([r["total_return_pct"] for r in account_summaries]))
                    if account_summaries
                    else 0.0,
                    2,
                ),
                "avg_cagr_pct": round(
                    float(np.mean([r["cagr_pct"] for r in account_summaries]))
                    if account_summaries
                    else 0.0,
                    2,
                ),
                "avg_annualized_vol_pct": round(
                    float(np.mean([r["annualized_vol_pct"] for r in account_summaries]))
                    if account_summaries
                    else 0.0,
                    2,
                ),
                "avg_sharpe_ratio": round(
                    float(np.mean([r["sharpe_ratio"] for r in account_summaries]))
                    if account_summaries
                    else 0.0,
                    3,
                ),
                "avg_max_drawdown_pct": round(
                    float(np.mean([r["max_drawdown_pct"] for r in account_summaries]))
                    if account_summaries
                    else 0.0,
                    2,
                ),
            },
            "compliance_and_execution": {
                "rebalance_events": result.stats.rebalance_events,
                "orders_proposed": result.stats.orders_proposed,
                "orders_approved": result.stats.orders_approved,
                "orders_clamped": result.stats.orders_clamped,
                "orders_vetoed": result.stats.orders_vetoed,
                "orders_executed": result.stats.orders_executed,
                "compliance_breaches": result.stats.compliance_breaches,
                "unsuitable_trades": result.stats.unsuitable_trades,
                "audit_ledger_entries": len(result.ledger),
                "audit_chain_verified": chain_valid,
                "breach_details": result.stats.breach_details,
            },
            "risk_tier_breakdown": tier_summary,
            "investment_committee_narrative": narrative,
            "accounts": account_summaries,
        }

    def export_artifacts(
        self,
        result: SimulationResult,
        summary: dict[str, Any],
        output_dir: str | Path,
    ) -> tuple[Path, Path]:
        """Write summary_report.json and audit_ledger.jsonl to output_dir."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        summary_path = out_path / "summary_report.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        ledger_path = out_path / "audit_ledger.jsonl"
        result.ledger.export_jsonl(ledger_path)
        return summary_path, ledger_path

    def render_dashboard(
        self,
        summary: dict[str, Any],
        summary_path: Path,
        ledger_path: Path,
        console: Console | None = None,
    ) -> None:
        """Print a clean, executive rich summary dashboard to stdout."""
        con = console or Console()
        meta = summary["simulation_metadata"]
        agg = summary["aggregate_performance"]
        comp = summary["compliance_and_execution"]

        con.print()
        con.print(
            Panel.fit(
                f"[bold cyan]Autonomous Portfolio Management System (APMS)[/bold cyan]\n"
                f"Accounts: [bold]{meta['accounts']}[/bold] | "
                f"Trading Days: [bold]{meta['trading_days']}[/bold] | "
                f"Seed: [bold]{meta['seed']}[/bold] | "
                f"Runtime: [bold]{meta['elapsed_seconds']:.2f}s[/bold]",
                border_style="cyan",
            )
        )

        # Aggregate & Compliance Table
        kpi_table = Table(title="Executive Summary & Compliance Attestation", show_header=True)
        kpi_table.add_column("Metric", style="bold")
        kpi_table.add_column("Value", justify="right")

        kpi_table.add_row("Initial Aggregate AUM", f"${agg['initial_aum']:,.2f}")
        kpi_table.add_row("Final Aggregate AUM", f"${agg['final_aum']:,.2f}")
        kpi_table.add_row("Average Total Return (TWR)", f"{agg['avg_total_return_pct']:.2f}%")
        kpi_table.add_row("Average CAGR", f"{agg['avg_cagr_pct']:.2f}%")
        kpi_table.add_row("Average Annualized Volatility", f"{agg['avg_annualized_vol_pct']:.2f}%")
        kpi_table.add_row("Average Sharpe Ratio", f"{agg['avg_sharpe_ratio']:.3f}")
        kpi_table.add_row("Average Max Drawdown", f"{agg['avg_max_drawdown_pct']:.2f}%")
        kpi_table.add_row("Rebalance Events", f"{comp['rebalance_events']:,}")
        kpi_table.add_row(
            "Orders (Proposed / Approved / Clamped / Vetoed)",
            f"{comp['orders_proposed']:,} / {comp['orders_approved']:,} / "
            f"{comp['orders_clamped']:,} / {comp['orders_vetoed']:,}",
        )
        kpi_table.add_row("Executed Fills", f"{comp['orders_executed']:,}")
        kpi_table.add_row(
            "Compliance Breaches",
            f"[bold green]{comp['compliance_breaches']}[/bold green]"
            if comp["compliance_breaches"] == 0
            else f"[bold red]{comp['compliance_breaches']}[/bold red]",
        )
        kpi_table.add_row(
            "Unsuitable Trades",
            f"[bold green]{comp['unsuitable_trades']}[/bold green]"
            if comp["unsuitable_trades"] == 0
            else f"[bold red]{comp['unsuitable_trades']}[/bold red]",
        )
        kpi_table.add_row(
            "Audit Ledger Integrity",
            f"[bold green]VERIFIED ({comp['audit_ledger_entries']:,} entries)[/bold green]"
            if comp["audit_chain_verified"]
            else "[bold red]FAILED[/bold red]",
        )
        con.print(kpi_table)

        # Risk-Tier Breakdown Table
        tier_table = Table(title="Performance Breakdown by Client Risk Tier", show_header=True)
        tier_table.add_column("Risk Tier", style="bold")
        tier_table.add_column("Accounts", justify="right")
        tier_table.add_column("Final AUM", justify="right")
        tier_table.add_column("Avg Return", justify="right")
        tier_table.add_column("Avg Vol", justify="right")
        tier_table.add_column("Avg Sharpe", justify="right")
        tier_table.add_column("Avg Max DD", justify="right")

        for tier_name, data in summary["risk_tier_breakdown"].items():
            tier_table.add_row(
                tier_name,
                str(data["accounts"]),
                f"${data['total_final_aum']:,.2f}",
                f"{data['avg_return_pct']:.2f}%",
                f"{data['avg_vol_pct']:.2f}%",
                f"{data['avg_sharpe']:.3f}",
                f"{data['avg_max_drawdown_pct']:.2f}%",
            )
        con.print(tier_table)

        con.print(
            Panel(
                f"{summary['investment_committee_narrative']}\n\n"
                f"[dim]Artifacts written:[/dim] {summary_path} , {ledger_path}",
                title="Investment Committee Summary",
                border_style="green",
            )
        )
        con.print(f"Compliance Breaches: {comp['compliance_breaches']}")
        con.print(f"Unsuitable Trades: {comp['unsuitable_trades']}")

    @staticmethod
    def _generate_committee_narrative(
        result: SimulationResult,
        total_initial_aum: float,
        total_final_aum: float,
        avg_sharpe: float,
        avg_max_dd: float,
    ) -> str:
        """Deterministic committee summary (extensible via LLM_PROVIDER=openai|anthropic)."""
        return (
            f"Across {len(result.clients)} heterogeneous client mandates over "
            f"{len(result.snapshots)} trading days, APMS grew aggregate AUM from "
            f"${total_initial_aum:,.2f} to ${total_final_aum:,.2f} with an average Sharpe ratio "
            f"of {avg_sharpe:.3f} and average max drawdown of {avg_max_dd:.2f}%. "
            f"The hard-veto ComplianceAgent gated {result.stats.orders_proposed:,} proposed orders "
            f"({result.stats.orders_clamped:,} clamped, {result.stats.orders_vetoed:,} vetoed), "
            f"achieving {result.stats.compliance_breaches} compliance breaches and "
            f"{result.stats.unsuitable_trades} unsuitable trades."
        )
