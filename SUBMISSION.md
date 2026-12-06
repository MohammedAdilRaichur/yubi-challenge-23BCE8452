# Technical Submission: Autonomous Portfolio Management System (`apms`)

**Submission Header:**  Autonomous Portfolio Management System 
**Candidate Name:** Mohammed Adil Raichur  
**Institution & Roll Identifier:** VIT-AP University 23BCE8452  
**GitHub Repository Link:** [https://github.com/MohammedAdilRaichur/yubi-challenge-23BCE8452.git]  
**Target Commit Hash:** [c9d6d504f5dc58a4f8c87ed45e9129395a465c1c]  

---

## 1. Problem Definition

Institutional wealth management requires managing heterogeneous client portfolios simultaneously across shifting macroeconomic regimes while enforcing strict **Investment Policy Statement (IPS)** mandates and regulatory constraints. Unlike single-account backtesting, multi-client portfolio automation introduces compounding failure modes:

- **Suitability & Mandate Drift:** Each client has bespoke constraints on asset risk rating, ESG score floors, excluded sectors (e.g., `Energy`, `Defense`, `Tobacco`), single-asset concentration caps, cash reserve floors, monthly turnover limits, and portfolio volatility ceilings.
- **Tax-Lot & Regulatory Coupling:** Selling a losing position triggers a 30-day wash-sale window that forbids re-entry; unexpected client withdrawals require raising cash without breaching non-negative cash invariants or short-selling bans.
- **Scale & Determinism Constraints:** Managing **50 distinct accounts** over **504 trading days (25,200 account-days)** must execute reproducibly under a **< 3-minute** single-command runtime budget (`make run` / `docker run`), with **0 compliance breaches**, **0 unsuitable trades**, and cryptographic verifiability of every decision.

---

## 2. Solution Approach with Use Case

### End-to-End Operator Workflow (Step-by-Step)

1. **Single-Command Invocation:** The operator runs `make run` (or `docker run --rm apms-sim`), invoking `src/apms/main.py` (`--accounts 50 --days 504 --seed 42 --output-dir artifacts/`).
2. **Deterministic Universe & Client Initialization (Day 0):**
   - `MarketGenerator` simulates 504 correlated trading days across 18 ETFs/instruments spanning `EQUITY`, `FIXED_INCOME`, `COMMODITY`, `ALTERNATIVE`, and `CASH`.
   - `ClientGenerator` instantiates 50 heterogeneous `ClientProfile`s across all 5 `RiskTier`s (`CONSERVATIVE` through `AGGRESSIVE`, \$50k–\$5M capital, varied ESG/sector bans, scheduled deposits/withdrawals) and funds Day-0 IPS-compliant `PortfolioState`s.
3. **Daily Macro & Covariance Broadcast (`MarketAgent`):** Once per trading day, `MarketAgent` computes the 18×18 shrinkage-stabilized annualized covariance matrix, rolling volatility, regime-change flags, and expected returns.
4. **Scheduled Cash Flow Settlement:** `SimulationOrchestrator` applies same-day client deposits or withdrawals. If a withdrawal exceeds cash, `StrategistAgent.propose_liquidation_for_cash()` generates pro-rata `SELL` orders cleared through `ComplianceAgent` and `ExecutionAgent` *before* debiting cash.
5. **Suitability & IPS Monitoring (`SuitabilityAgent`):** Filters the 18-asset universe to each client's eligible set and detects hard breaches (`INELIGIBLE_HOLDING`, `CONCENTRATION_BREACH`, `LIQUIDITY_NEED`, `VOLATILITY_BREACH`) as well as discretionary triggers (`DRIFT_BREACH`, `REGIME_SHIFT`, `MONTHLY_REVIEW`).
6. **Constrained Trade Proposal (`StrategistAgent`):** Emits **SELL-first** `TradeOrder` proposals with defensive equity tilts during `CRASH_SHOCK` and `HIGH_VOLATILITY` regimes so sale proceeds fund subsequent buys cleanly.
7. **Zero-Trust Compliance Gate (`ComplianceAgent`):** Independently validates every proposed order against all 10 hard invariants, returning `APPROVED`, `CLAMPED` (resized to exact legal maximum), or `VETOED` with canonical `ViolationCode`s.
8. **Fail-Closed Execution & Hash-Chained Audit (`ExecutionAgent` + `AuditLedger`):** Refuses unverified/vetoed orders (`RuntimeError`), applies regime-dependent slippage and commissions via `ExecutionEngine` (with FIFO `TaxLot` accounting), and appends every decision to `AuditLedger`.
9. **End-of-Day Global Invariant Audit & Reporting:** Verifies `cash >= 0` and `quantity >= 0` across all 50 accounts daily, validates `AuditLedger.verify_chain()`, renders a `rich` terminal dashboard, and exports `artifacts/summary_report.json` and `artifacts/audit_ledger.jsonl`.

### Key Decision Trade-Offs & Rationale

| Decision | Chosen Approach | Alternative Rejected | Rationale |
| --- | --- | --- | --- |
| **Agent Orchestration** | Deterministic typed Python DAG (`SimulationOrchestrator`) with optional `LLM_PROVIDER` hook | Live LLM calls inside the 25,200 account-day loop | Live LLM calls violate the <3m budget, require runtime API keys in Docker, and introduce non-deterministic compliance risk. |
| **Compliance Boundary** | Separate zero-trust `ComplianceAgent` re-computing post-trade state | Compliance constraints baked solely into `StrategistAgent` | Defense-in-depth guarantees no upstream optimizer bug or stale flag can cause an unsuitable fill or cash breach. |
| **Portfolio Sizing** | Vectorized class-target + Sharpe-score heuristic with analytical volatility scaling | Per-account numerical `scipy.optimize` / CVXPY QP on every rebalance | Eliminates ~1,300+ iterative QP solver invocations, keeping full 25,200 account-day simulation under **2 seconds** while preserving strict constraint satisfaction via `ComplianceAgent`. |
| **Order Sequencing** | Strict `SELL`-before-`BUY` ordering | Simultaneous net order batch | Frees cash and reduces portfolio volatility/concentration *before* `BUY` orders are evaluated sequentially. |

---

## 3. User Interface Design

APMS provides a clean CLI and structured terminal dashboard powered by `typer` and `rich` (`src/apms/main.py` and `src/apms/reporting/report_generator.py`), plus machine-readable artifacts:

- **CLI Options:** `apms` exposes `--accounts`, `--days`, `--seed`, and `--output-dir` with sensible defaults (`50`, `504`, `42`, `artifacts/`), allowing zero-arg container execution (`CMD ["python", "-m", "apms.main"]`).
- **Terminal Dashboard (`rich`):**
  1. **Header Panel:** Displays accounts, trading days, seed, and exact wall-clock runtime.
  2. **Executive Summary & Compliance Attestation Table:** Highlights Initial/Final AUM, TWR, CAGR, Volatility, Sharpe, Max Drawdown, Order funnel (`Proposed / Approved / Clamped / Vetoed`), Executed Fills, color-coded **`Compliance Breaches: 0`**, **`Unsuitable Trades: 0`**, and **`Audit Ledger Integrity: VERIFIED`**.
  3. **Performance Breakdown by Risk Tier Table:** Compares all 5 `RiskTier`s side-by-side (AUM, return, vol, Sharpe, max DD).
  4. **Investment Committee Summary Panel:** Deterministic executive narrative and output file paths.
- **Fail-Closed Exit Semantics:** `run_simulation()` exits with status code `1` if `compliance_breaches != 0`, `unsuitable_trades != 0`, or `not audit_chain_verified`.
- **Exported Artifacts:** `artifacts/summary_report.json` (21 KB, full firm/tier/account metrics) and `artifacts/audit_ledger.jsonl` (14 MB, 31,525 newline-delimited cryptographic audit records).

---

## 4. System Architecture & Technical Approach

### Mathematical & Domain Formulation

1. **Correlated Regime-Switching Market Model (`MarketGenerator`):**
   - Constructed an 18×18 positive-definite correlation matrix $R$ via asset-class/sector factor correlations with eigenvalue flooring ($\lambda_{\min} \ge 10^{-4}$), Cholesky-decomposed as $R = L L^\top$.
   - Daily correlated log-returns for asset $i$ under regime $r_t \in \{\text{BULL}, \text{SIDEWAYS}, \text{RECOVERY}, \text{HIGH\_VOLATILITY}, \text{CRASH\_SHOCK}\}$ follow:
     $$\ln\left(\frac{S_{t,i}}{S_{t-1,i}}\right) = \left(\mu_i(r_t) - \frac{1}{2}\sigma_i(r_t)^2\right)\Delta t + \sigma_i(r_t)\sqrt{\Delta t}\,(L z_t)_i, \quad \Delta t = \frac{1}{252}$$
2. **Daily Shrinkage Covariance Estimation (`MarketAgent`):**
   - Computed once per trading day using a 60-day rolling empirical covariance matrix $\hat{\Sigma}_{\text{emp}}$ blended with a structural prior $\Sigma_{\text{prior}} = \text{diag}(\sigma_{20\text{d}})\,R\,\text{diag}(\sigma_{20\text{d}})$ and 10% diagonal variance floor:
     $$\Sigma_t = 0.90\left(\beta \hat{\Sigma}_{\text{emp}} + (1 - \beta)\Sigma_{\text{prior}}\right) + 0.10\,\text{diag}(\Sigma_{\text{prior}}), \quad \beta = \min\left(0.75, \frac{n_{\text{buf}}}{60}\right)$$
3. **Analytical Pre-Trade Clamping Equations (`ComplianceAgent`):**
   - Given market price $p$, BUY execution price $p_{\text{exec}} = p(1 + s)$, total cash outflow per share $c = p_{\text{exec}}(1 + f_{\text{comm}})$, and friction $\delta = c - p$:
     - **Cash Reserve Floor ($\text{cash}_{\text{post}} / \text{NAV}_{\text{post}} \ge m$):**
       $$q_{\max,\text{cash}} = \frac{\text{cash} - m \cdot \text{NAV}}{c - m\,\delta}$$
     - **Single-Asset Concentration Cap ($v_{\text{post}} / \text{NAV}_{\text{post}} \le w_{\max}$):**
       $$q_{\max,\text{conc}} = \frac{w_{\max}\cdot \text{NAV} - v_{\text{cur}}}{p + w_{\max}\,\delta}$$
     - **Volatility Ceiling ($\sqrt{w_{\text{post}}^\top \Sigma_t w_{\text{post}}} \le \sigma_{\max}$):** Solved via 24-iteration binary search over $\alpha \in [0, 1]$ on $q \cdot \alpha$ whenever a trade increases projected volatility above `max_portfolio_volatility`.
4. **Time-Weighted Returns (TWR) & Risk Metrics (`ReportGenerator`):**
   - Strips external client deposits/withdrawals $CF_t$: $r_t = \frac{\text{NAV}_t - CF_t}{\text{NAV}_{t-1}} - 1$, ensuring cash flows never distort Sharpe ratio ($\frac{\bar{r}_{\text{ann}} - r_f}{\sigma_{\text{ann}}}$) or peak-to-trough max drawdown.
5. **Cryptographic Audit Trail (`AuditLedger`):**
   - Genesis hash $H_{-1} = \text{"0"}^{64}$; each entry computes $H_k = \text{SHA256}(H_{k-1} \,\|\, \text{canonical\_json}(E_k))$ with sorted keys and compact separators.

### Data Structures, Algorithms & Runtime Primitives

- **`pydantic>=2.7` Models (`src/apms/models/`):** Enforce strict schema boundaries (`Asset`, `MarketSnapshot`, `ClientProfile`, `IPSConstraints`, `PortfolioState`, `TradeOrder`, `Fill`, `ComplianceVerdict`, `AuditEntry`) with range validators (`Field(ge=0, le=100)`, etc.).
- **`numpy` Vectorized Matrices:** Daily 18×18 covariance matrix is computed once per day and passed by reference to all 50 client evaluations, reducing covariance complexity from $O(D \cdot C \cdot N^2)$ to $O(D \cdot N^2)$.
- **FIFO `TaxLot` List (`Position.tax_lots`):** Tracks per-lot `cost_basis` and `acquired_day` so partial/full `SELL`s compute exact FIFO realized PnL for 30-day wash-sale tracking.
- **$O(1)$ Pre-Indexed Lookups:** `liquidity_lookup[(client_id, day_index)]` and `ticker_index[ticker]` eliminate inner-loop scans across 25,200 account-days.

---

## 5. Invariants, Concurrency & Edge Conditions

### Non-Negotiable System Invariants

`ComplianceAgent` (`src/apms/agents/compliance_agent.py`) and `tests/test_invariants.py` enforce **10 hard invariants** on every order and post-trade state:

1. **`UNSUITABLE_RISK_RATING`:** No `BUY` if `risk_rating > max_asset_risk_rating`, `is_leveraged=True`, or `is_restricted_default=True`.
2. **`EXCLUDED_SECTOR`:** No `BUY` if `asset.sector in ips.excluded_sectors`.
3. **`ESG_BELOW_MINIMUM`:** No `BUY` if `asset.esg_score < ips.min_esg_score`.
4. **`SHORT_OR_MARGIN_FORBIDDEN`:** Post-trade `cash >= 0` at all times (`allow_margin=False`).
5. **`CASH_FLOOR_BREACH`:** No `BUY` may push post-trade `cash / nav < ips.min_cash_ratio`.
6. **`CONCENTRATION_LIMIT`:** No `BUY` may push post-trade `position_value / nav > ips.max_single_asset_weight`.
7. **`INSUFFICIENT_HOLDINGS`:** No `SELL` may exceed currently held `position.quantity`.
8. **`WASH_SALE_RISK`:** No `BUY` within `wash_sale_window_days` (30 days) of a realized FIFO loss on the same ticker.
9. **`TURNOVER_CAP_EXCEEDED`:** Rolling 30-day traded notional / NAV $\le$ `ips.max_monthly_turnover` (exempting mandatory risk-reduction or liquidity-raising `SELL`s: `CONCENTRATION_TRIM`, `VOLATILITY_DERISK`, `LIQUIDITY_RAISE`, `INELIGIBLE_LIQUIDATION`).
10. **`VOLATILITY_CAP_EXCEEDED`:** Projected post-trade annualized volatility $\le$ `ips.max_portfolio_volatility` for risk-increasing trades (risk-reducing `SELL`s remain permitted).

Additionally, `ExecutionAgent` raises `RuntimeError` if called with `verdict=None` or `VETOED`, and `SimulationOrchestrator._audit_end_of_day()` asserts post-trade `cash >= -1e-6` and `pos.quantity >= -1e-8` across all 50 accounts every day.

### Concurrency & Double-Allocation Prevention

Within each trading day, accounts are independent state machines, while intra-account orders execute **strictly sequentially** through `ComplianceAgent -> ExecutionAgent` (`_run_order_pipeline`). Because each fill immediately updates `portfolio.cash`, `portfolio.positions`, `rolling_30d_traded_notional`, and `realized_losses_by_ticker` before the next order is evaluated by `ComplianceAgent`, **two `BUY` orders can never double-allocate the same cash pool** or bypass cumulative turnover/volatility limits.

### Adversarial & Edge-Case Test Coverage (`tests/`)

- [test_compliance_agent.py](file:///Users/Adil/Desktop/Projects/yubi-ps5/tests/test_compliance_agent.py): Direct unit tests for all 10 `ViolationCode`s (`VETOED` vs `CLAMPED`) plus fail-closed `ExecutionAgent` rejection.
- [test_edge_cases.py](file:///Users/Adil/Desktop/Projects/yubi-ps5/tests/test_edge_cases.py): `-25%` flash crash shock; `$60,000` large withdrawal forcing pro-rata liquidation; tax-loss harvest immediately followed by wash-sale trap; zero-cash account attempting `BUY`; multi-constraint simultaneous conflict; and `AuditLedger` payload tampering detection.
- [test_invariants.py](file:///Users/Adil/Desktop/Projects/yubi-ps5/tests/test_invariants.py): `hypothesis` property-based fuzzing (40 randomized multi-day command sequences of 5–25 arbitrary orders across all 18 tickers including `TQQQ`, `TOBC`, `XLE`, `EEM`).
- [test_market_simulation.py](file:///Users/Adil/Desktop/Projects/yubi-ps5/tests/test_market_simulation.py), [test_suitability.py](file:///Users/Adil/Desktop/Projects/yubi-ps5/tests/test_suitability.py), [test_end_to_end.py](file:///Users/Adil/Desktop/Projects/yubi-ps5/tests/test_end_to_end.py): Determinism, SPD covariance validation, tier/ESG filtering, 50×504 integration, and disk JSONL chain verification.

---

## 6. Empirical Benchmarks & Performance Metrics

### Test Environment & Baseline Assumptions

- **Platform:** Python `3.14.7`, `macOS-26.6.2-arm64` (`arm64` CPU), `numpy 2.5.3`, `pandas 3.0.5`, `pydantic 2.14.4`, `scipy 1.18.1`.
- **Simulation Parameters:** `accounts = 50`, `days = 504`, `seed = 42`, `risk_free_rate = 0.045`, slippage `5 bps` (`BULL`/`SIDEWAYS`/`RECOVERY`), `10 bps` (`HIGH_VOLATILITY`), `15 bps` (`CRASH_SHOCK`), commission `1.5 bps`.

### Latency & Throughput Benchmarks

| Component / Metric | Measured Result | Budget / Target |
| --- | --- | --- |
| `MarketGenerator.generate()` (504d × 18 assets) | `24.10 ms` | ~200 ms |
| `ClientGenerator.generate()` (50 clients) | `2.52 ms` | ~50 ms |
| Daily multi-agent step latency (50 accounts) | `p50 = 1.30 ms` \| `p95 = 9.94 ms` \| `p99 = 21.97 ms` \| `max = 27.22 ms` | — |
| Full `SimulationOrchestrator.run()` (25,200 account-days) | `1.692 s` (**14,897 account-days/s**) | < 180.0 s (hard), < 45.0 s (target) |
| `ReportGenerator.build_summary()` | `159.18 ms` | < 1.0 s |
| `AuditLedger.verify_chain()` (31,525 entries) | `150.22 ms` | < 1.0 s |
| Automated Test Suite (`pytest -v`, 26 tests) | `2.64 s` (26/26 passed) | — |

### Portfolio Performance & Compliance Results (`seed=42`)

- **Aggregate AUM Growth:** `\$56,972,200.00` → `\$70,428,688.45` (net external cash flows: `+\$241,471.97`)
- **Aggregate TWR & Risk:** `23.38%` avg total return (`11.06%` CAGR), `9.60%` avg annualized volatility, **`0.641` avg Sharpe ratio**, `10.67%` avg max drawdown.
- **Compliance & Audit:** `1,362` rebalance events, `10,438` proposed orders (`10,324` approved, `106` clamped, `8` vetoed, `10,430` executed fills), **`0` compliance breaches**, **`0` unsuitable trades**, **`31,525` verified SHA-256 ledger entries**.

| Risk Tier (10 Accounts Each) | Final AUM | Avg TWR | Avg CAGR | Avg Vol | Avg Sharpe | Avg Max DD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CONSERVATIVE` | \$10,595,344.56 | 11.99% | 5.83% | 3.84% | 0.324 | 2.51% |
| `MODERATE_CONSERVATIVE` | \$20,672,748.87 | 20.27% | 9.69% | 6.16% | 0.801 | 5.17% |
| `BALANCED` | \$14,974,020.00 | 24.94% | 11.80% | 10.13% | 0.708 | 10.93% |
| `GROWTH` | \$10,787,214.64 | 28.12% | 13.22% | 13.00% | 0.674 | 15.48% |
| `AGGRESSIVE` | \$13,399,360.35 | 31.59% | 14.75% | 14.87% | 0.697 | 19.25% |

---

## 7. Trade-Off Analysis & Scalability Limits

### Explicit Architectural Trade-Offs

1. **In-Memory `AuditLedger` + Batch JSONL Export vs. Streaming SQLite/Database:** Keeping all `AuditEntry` Pydantic objects in RAM enables sub-200ms end-to-end verification and zero external DB setup, at the cost of linear memory growth ($O(\text{orders})$).
2. **Per-Order Sequential Gatekeeping vs. Joint Portfolio QP Optimization:** Validating orders one-by-one in `ComplianceAgent` guarantees deterministic clamping and zero cash double-allocation, though clamping an early `BUY` does not re-optimize weights across other assets until the next rebalance.
3. **Single-Process Execution vs. Multiprocessing:** Avoids IPC serialization overhead (which would dominate `1.30 ms` p50 daily steps at 50 accounts), while bounding single-core throughput.

### Bottlenecks at 10×–100× Scale & Remediation Architecture

At **10× scale** (500 accounts × 504 days $\approx 252,000$ account-days, $\sim 315,000$ ledger entries, $\sim 140\text{ MB}$ JSONL) or **100× scale** (5,000 accounts):

1. **Bottleneck 1 — Memory & Serialization of `AuditLedger`:** Holding 300k–3M Pydantic `AuditEntry` models + `daily_nav_history` floats in memory and serializing JSON strings synchronously will spike RAM and GC pauses.
   - *Remediation:* Stream `AuditEntry` hashes incrementally to partitioned Parquet / WAL-mode SQLite or buffered NDJSON per shard while storing only the rolling `prev_hash` in memory.
2. **Bottleneck 2 — Python Per-Account Pydantic & Volatility Loop:** Constructing `TradeOrder`/`ComplianceVerdict` Pydantic models and running Python loops for `portfolio_vol` inside `ComplianceAgent` scales linearly $O(C \cdot D)$.
   - *Remediation:* Broadcast the immutable daily `MarketIntelligenceReport` once, then shard client accounts across a `ProcessPoolExecutor` / Ray worker pool (since accounts share no mutable state), and batch-compute $W \Sigma W^\top$ across all accounts on a worker via a single NumPy matrix multiply.

---

## 8. AI Assistance Audit Log (Mandatory)

### Tools & Models Utilized

- **Antigravity Agentic IDE (Gemini):** Used for system architecture scaffolding, Pydantic schema authoring, multi-agent module implementation, Hypothesis/pytest test generation, benchmarking, and documentation.
- **Static & Runtime Verification Tooling:** `ruff` (`0.17.6`), `pytest` (`9.2.0`), and `hypothesis` (`6.170.29`) used locally to audit every generated module.

### Documented AI-Generated Bugs, Diagnosis & Fixes

1. **Bug 1 — Runtime Circular Import Across Package `__init__.py`:**
   - *What Happened:* Initial code generation added an eager top-level import `from apms.orchestrator.engine import SimulationResult` in `src/apms/reporting/report_generator.py`. Because `src/apms/reporting/__init__.py` re-exported `ReportGenerator`, importing `ExecutionAgent` (which imports `AuditLedger` from `apms.reporting.audit_ledger`) triggered `orchestrator.engine -> agents.execution_agent -> reporting.__init__ -> reporting.report_generator -> orchestrator.engine`, crashing on the very first `make run` with `ImportError`.
   - *Diagnosis & Fix:* Inspected the traceback import chain and moved `SimulationResult` inside an `if TYPE_CHECKING:` guard in `src/apms/reporting/report_generator.py` (taking advantage of `from __future__ import annotations`).
2. **Bug 2 — Daily Rebalance Churn / Whipsaw Loop During Drawdown & Volatility Regimes:**
   - *What Happened:* On the first working 50-account simulation run, `SuitabilityAgent` lacked any discretionary rebalance cooldown or turnover-budget awareness. Whenever `CRASH_SHOCK` or `HIGH_VOLATILITY` caused portfolio weights to drift while `ComplianceAgent` blocked/clamped trades due to volatility or turnover caps, `SuitabilityAgent` re-triggered `StrategistAgent` every single trading day—producing **3,570 rebalance events**, **22,541 proposed orders**, **3,943 vetoed orders**, and `2.98s` runtime.
   - *Diagnosis & Fix:* Separated mandatory risk/liquidity triggers (`INELIGIBLE_HOLDING`, `CONCENTRATION_BREACH`, `LIQUIDITY_NEED`, `VOLATILITY_BREACH`) from discretionary triggers (`DRIFT_BREACH`, `REGIME_SHIFT`, `MONTHLY_REVIEW`) in `src/apms/agents/suitability_agent.py`, gating discretionary triggers on a 5-day cooldown (`last_rebalance_day`) and `rolling_30d_traded_notional < 0.95 * max_monthly_turnover * nav`. Re-running `make run` reduced rebalance events by **62%** (`3,570 → 1,362`), cut vetoed orders from `3,943` to `8`, improved runtime (`2.98s → ~1.7s`), and raised final aggregate AUM from `\$70.29M` to `\$70.43M` with `0` breaches.
