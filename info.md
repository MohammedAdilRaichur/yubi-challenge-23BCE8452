# What Is This Project? (Simple Guide)

**APMS (Autonomous Portfolio Management System)** is a simulated robot wealth manager. Imagine a financial firm that looks after **50 different clients** every single trading day for **2 years (504 trading days)**—buying and selling ETFs and bonds automatically while **never breaking a single safety rule**.

---

## How It Works (The 5-Agent Team)

Think of the system as a 5-person investment team where every person has one clear job:

1. **Market Watcher (`MarketAgent`)**
   Looks at daily market prices across 18 investments (stocks, bonds, gold, real estate, and cash) and figures out whether the market is calm, booming, volatile, or crashing.

2. **Client Checker (`SuitabilityAgent`)**
   Checks each client's personal rules (their **Investment Policy Statement** or IPS). For example:
   - A conservative retiree cannot own risky emerging-market stocks or leveraged ETFs.
   - An eco-friendly client might ban fossil fuel (`Energy`), `Defense`, or `Tobacco` funds.
   - It also checks if a client's portfolio has drifted off-target or if they need cash soon for a scheduled withdrawal.

3. **Portfolio Planner (`StrategistAgent`)**
   If the Client Checker says a portfolio needs an adjustment, the Planner decides what to sell first (to raise cash) and what to buy to get back on target.

4. **Strict Rule Guard (`ComplianceAgent`) — The Safety Gate**
   Before any trade is allowed to happen, the Rule Guard double-checks **everything from scratch** against **10 hard rules** (listed below). It never trusts anyone else's math:
   - **APPROVED:** Trade is safe, go ahead.
   - **CLAMPED:** Trade is a bit too big (e.g., would leave too little cash or put too much money in one fund), so the guard shrinks the size to the maximum safe amount.
   - **VETOED:** Trade breaks a hard rule (e.g., banned sector, wrong risk level, or wash-sale tax trap), so the guard blocks it completely.

5. **Trade Executor & Notary (`ExecutionAgent` + `AuditLedger`)**
   Executes only trades signed off by the Rule Guard (and crashes with an error if an unapproved trade ever tries to sneak through). Every action is recorded in a tamper-proof, SHA-256 hash-chained logbook (`artifacts/audit_ledger.jsonl`).

---

## The 10 Safety Rules (Never Broken)

1. **No Too-Risky or Leveraged Assets:** Never buy assets above the client's risk limit or leveraged ETFs (`TQQQ`).
2. **No Banned Sectors:** Never buy sectors the client excluded (like `Tobacco`, `Energy`, or `Defense`).
3. **Minimum ESG Score:** Never buy funds below the client's ethical/ESG score floor.
4. **No Borrowing / Negative Cash:** Never spend more cash than the account holds.
5. **Minimum Cash Cushion:** Always keep at least the client's minimum cash percentage untouched after buys.
6. **No Over-Concentration:** Never let a single fund exceed the client's max single-asset limit.
7. **No Short Selling:** Never sell more shares than the account actually owns.
8. **No Wash-Sale Tax Traps:** After selling a fund at a loss, block buying it back for 30 days.
9. **Monthly Turnover Limit:** Cap how much trading happens every 30 days (unless an emergency sell is needed to cut risk or raise withdrawal cash).
10. **Portfolio Volatility Limit:** Block trades that would push the portfolio's overall risk above the client's volatility ceiling.

---

## How to Run It

Open your terminal in the project folder and run:

```bash
make run
```

*(If you don't want to use `make`, you can run `PYTHONPATH=src python3 -m apms.main` directly, or if you have Docker installed, run `make docker-run`.)*

---

## What Happens When You Run It?

In ~1.5–2 seconds, it simulates all 50 clients over 504 days (including a simulated market crash and high-volatility spike) and creates two files in `artifacts/`:

- `artifacts/summary_report.json` — Easy-to-read numbers for the whole firm, each risk tier, and every single one of the 50 clients (returns, volatility, Sharpe ratio, max drawdown).
- `artifacts/audit_ledger.jsonl` — Every proposed trade, compliance check, and executed fill, chained together with SHA-256 hashes so any tampering can be caught immediately.

---

## How to Check That Everything Works

1. **Run the automated test suite (26 tests):**
   ```bash
   make test
   ```
   This tests market crashes, wash-sale traps, zero-cash accounts, random fuzz testing with Hypothesis, audit-log tampering detection, and a full 50-account simulation.

2. **Run the code linter:**
   ```bash
   make lint
   ```

3. **Verify the audit logbook from disk after running `make run`:**
   ```bash
   PYTHONPATH=src python3 -c "from apms.reporting import AuditLedger; print('Chain valid:', AuditLedger.verify_jsonl('artifacts/audit_ledger.jsonl'))"
   ```
   You should see `Chain valid: True`, plus `Compliance Breaches: 0` and `Unsuitable Trades: 0` at the bottom of `make run`.
