# Autonomous Portfolio Management System (APMS)

An enterprise-grade, deterministic multi-agent wealth management system that autonomously manages **50 heterogeneous client accounts** across a **504-trading-day (2-year) horizon** with **zero compliance breaches**, **zero unsuitable trades**, and a **SHA-256 hash-chained audit ledger** in under 3 seconds.

---

## Architecture Overview

APMS enforces strict **Separation of Concerns with Hard Veto Authority**:

1. **Market & Macro Intelligence Agent (`MarketAgent`)** — Consumes daily `MarketSnapshot`s across 18 correlated instruments, updates 20/60-day rolling return windows once per trading day (vectorized 18×18 covariance matrix), detects regime shifts (`BULL`, `SIDEWAYS`, `HIGH_VOLATILITY`, `CRASH_SHOCK`, `RECOVERY`), and emits `MarketIntelligenceReport`s.
2. **Client Suitability & IPS Monitor Agent (`SuitabilityAgent`)** — Filters the 18-asset universe to each client's eligible universe (risk tier, ESG floor, sector exclusions, non-leveraged) and detects drift breaches, passive concentration breaches, cash-floor breaches, upcoming withdrawal liquidity needs, and volatility spikes.
3. **Portfolio Optimization & Rebalancing Agent (`StrategistAgent`)** — Computes risk- and regime-aware constrained target weights within the eligible universe and generates **SELL-first** `TradeOrder` proposals.
4. **Compliance & Risk Gatekeeper Agent (`ComplianceAgent`)** — **Zero-trust hard veto gate.** Independently simulates post-trade `PortfolioState` against all **10 Hard Invariants**, issuing `APPROVED`, `CLAMPED` (resized to exact legal maximum), or `VETOED` `ComplianceVerdict`s with canonical `ViolationCode`s.
5. **Execution & Ledger Agent (`ExecutionAgent`)** — Refuses any unverified or `VETOED` order, routes authorized orders to `ExecutionEngine` (regime-aware slippage, commissions, FIFO tax lots, wash-sale loss tracking), and logs every event to the SHA-256 hash-chained `AuditLedger`.

---

## Quickstart

### Single-Command Local Execution

```bash
make run
```

This executes:
```bash
PYTHONPATH=src python3 -m apms.main --accounts 50 --days 504 --seed 42 --output-dir artifacts/
```

### Containerized Execution (Docker)

```bash
make docker-run
# or directly:
docker build -t apms-sim . && docker run --rm apms-sim
```

### Automated Test Suite & Linting

```bash
make test
make lint
```

---

## Verified Output Summary (`seed=42`, 50 Accounts × 504 Trading Days)

| Metric | Observed Value |
| --- | --- |
| **Runtime** | ~1.5s (hard budget: < 180s) |
| **Initial Aggregate AUM** | `$56,972,200.00` |
| **Final Aggregate AUM** | `$70,428,688.45` |
| **Average Total Return (TWR)** | `23.38%` (`11.06%` CAGR) |
| **Average Annualized Volatility** | `9.60%` |
| **Average Sharpe Ratio** | `0.641` |
| **Average Max Drawdown** | `10.67%` |
| **Orders (Proposed / Approved / Clamped / Vetoed)** | `10,438 / 10,324 / 106 / 8` |
| **Compliance Breaches** | **`0`** |
| **Unsuitable Trades** | **`0`** |
| **Audit Ledger Integrity** | **`VERIFIED` (31,525 SHA-256 hash-chained entries)** |

Generated artifacts:
- `artifacts/summary_report.json` — Aggregate, tier-level, and per-account performance and compliance metrics.
- `artifacts/audit_ledger.jsonl` — Append-only SHA-256 hash-chained ledger verifiable via `AuditLedger.verify_jsonl()`.
