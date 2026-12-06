"""Deterministic generator for 50 diverse client accounts and Day-0 IPS-compliant portfolios."""

from __future__ import annotations

import numpy as np

from apms.models.client import ClientProfile, IPSConstraints, RiskTier
from apms.models.market import Asset, AssetClass, MarketSnapshot
from apms.models.portfolio import PortfolioState, Position, TaxLot

_FIRST_NAMES = [
    "Aarav", "Sophia", "Liam", "Maya", "Noah", "Elena", "Ethan", "Priya", "Lucas", "Zara",
    "Mateo", "Hannah", "Julian", "Nadia", "Oliver", "Ananya", "Gabriel", "Claire", "Daniel", "Riya",
    "Samuel", "Olivia", "Sebastian", "Meera", "Benjamin",
]

_LAST_NAMES = [
    "Patel", "Chen", "Vance", "Rodriguez", "Kapoor", "Lindqvist", "Brooks", "Nair", "Kim", "Okafor",
    "Sinclair", "Alvarez", "Rossi", "Mehta", "Foster", "Tanaka", "Sato", "Ibrahim", "Kowalski", "Wright",
]

_ESG_PROFILES: list[tuple[int, list[str]]] = [
    (0, []),
    (40, ["Tobacco"]),
    (55, ["Tobacco", "Defense"]),
    (60, ["Energy", "Tobacco", "Defense", "Energy & Metals"]),
    (70, ["Energy", "Tobacco", "Defense", "Energy & Metals"]),
]


class ClientGenerator:
    """Generates deterministic, heterogeneous client profiles across all 5 risk tiers."""

    def __init__(self, num_accounts: int = 50, num_days: int = 504, seed: int = 42) -> None:
        self.num_accounts = num_accounts
        self.num_days = num_days
        self.seed = seed

    def generate(self) -> list[ClientProfile]:
        """Create `num_accounts` unique ClientProfile instances with realistic IPS mandates."""
        rng = np.random.default_rng(self.seed + 101)
        tiers = [
            RiskTier.CONSERVATIVE,
            RiskTier.MODERATE_CONSERVATIVE,
            RiskTier.BALANCED,
            RiskTier.GROWTH,
            RiskTier.AGGRESSIVE,
        ]
        clients: list[ClientProfile] = []

        for idx in range(self.num_accounts):
            tier = tiers[idx % len(tiers)]
            client_id = f"CLT-{idx + 1:03d}"
            first = _FIRST_NAMES[idx % len(_FIRST_NAMES)]
            last = _LAST_NAMES[(idx * 3 + idx // len(_FIRST_NAMES)) % len(_LAST_NAMES)]
            name = f"{first} {last}"

            # Capital distributed log-uniformly between $50k and $5M
            log_cap = rng.uniform(np.log10(50_000.0), np.log10(5_000_000.0))
            initial_capital = float(round(10**log_cap, -2))

            min_esg, excluded_sectors = _ESG_PROFILES[idx % len(_ESG_PROFILES)]
            ips, horizon, tax_bracket = self._build_ips_for_tier(
                tier=tier,
                min_esg=min_esg,
                excluded_sectors=list(excluded_sectors),
                rng=rng,
            )

            liquidity_events = self._generate_liquidity_events(initial_capital, rng)

            clients.append(
                ClientProfile(
                    client_id=client_id,
                    name=name,
                    risk_tier=tier,
                    initial_capital=initial_capital,
                    investment_horizon_years=horizon,
                    tax_bracket=tax_bracket,
                    liquidity_event_days=liquidity_events,
                    ips=ips,
                )
            )

        return clients

    def _build_ips_for_tier(
        self,
        tier: RiskTier,
        min_esg: int,
        excluded_sectors: list[str],
        rng: np.random.Generator,
    ) -> tuple[IPSConstraints, int, float]:
        tax_bracket = float(rng.choice([0.15, 0.22, 0.24, 0.32, 0.37]))

        if tier == RiskTier.CONSERVATIVE:
            # Cap ESG at 70 so IEF/BND/MUB/LQD and USMV remain eligible
            min_esg = min(min_esg, 65)
            min_cash = float(round(rng.uniform(0.08, 0.14), 3))
            target_weights = {
                AssetClass.EQUITY: 0.15,
                AssetClass.FIXED_INCOME: 0.60,
                AssetClass.CASH: 0.25,
            }
            ips = IPSConstraints(
                target_weights=target_weights,
                drift_tolerance=0.04,
                max_single_asset_weight=0.25,
                min_cash_ratio=min_cash,
                max_portfolio_volatility=0.085,
                max_asset_risk_rating=2,
                excluded_sectors=excluded_sectors,
                min_esg_score=min_esg,
                max_monthly_turnover=0.35,
                allow_margin=False,
                wash_sale_window_days=30,
            )
            return ips, int(rng.integers(2, 7)), tax_bracket

        if tier == RiskTier.MODERATE_CONSERVATIVE:
            # Keep GLD (esg=62) accessible if commodity target > 0, or fall back cleanly
            min_esg_adj = min(min_esg, 60)
            min_cash = float(round(rng.uniform(0.05, 0.09), 3))
            target_weights = {
                AssetClass.EQUITY: 0.35,
                AssetClass.FIXED_INCOME: 0.48,
                AssetClass.COMMODITY: 0.05,
                AssetClass.CASH: 0.12,
            }
            ips = IPSConstraints(
                target_weights=target_weights,
                drift_tolerance=0.045,
                max_single_asset_weight=0.22,
                min_cash_ratio=min_cash,
                max_portfolio_volatility=0.115,
                max_asset_risk_rating=3,
                excluded_sectors=excluded_sectors,
                min_esg_score=min_esg_adj,
                max_monthly_turnover=0.40,
                allow_margin=False,
                wash_sale_window_days=30,
            )
            return ips, int(rng.integers(5, 11)), tax_bracket

        if tier == RiskTier.BALANCED:
            min_cash = float(round(rng.uniform(0.03, 0.06), 3))
            target_weights = {
                AssetClass.EQUITY: 0.55,
                AssetClass.FIXED_INCOME: 0.30,
                AssetClass.COMMODITY: 0.05,
                AssetClass.ALTERNATIVE: 0.04,
                AssetClass.CASH: 0.06,
            }
            ips = IPSConstraints(
                target_weights=target_weights,
                drift_tolerance=0.05,
                max_single_asset_weight=0.20,
                min_cash_ratio=min_cash,
                max_portfolio_volatility=0.145,
                max_asset_risk_rating=4,
                excluded_sectors=excluded_sectors,
                min_esg_score=min_esg,
                max_monthly_turnover=0.45,
                allow_margin=False,
                wash_sale_window_days=30,
            )
            return ips, int(rng.integers(8, 16)), tax_bracket

        if tier == RiskTier.GROWTH:
            min_cash = float(round(rng.uniform(0.02, 0.04), 3))
            target_weights = {
                AssetClass.EQUITY: 0.72,
                AssetClass.FIXED_INCOME: 0.15,
                AssetClass.COMMODITY: 0.04,
                AssetClass.ALTERNATIVE: 0.05,
                AssetClass.CASH: 0.04,
            }
            ips = IPSConstraints(
                target_weights=target_weights,
                drift_tolerance=0.05,
                max_single_asset_weight=0.22,
                min_cash_ratio=min_cash,
                max_portfolio_volatility=0.185,
                max_asset_risk_rating=4,
                excluded_sectors=excluded_sectors,
                min_esg_score=min_esg,
                max_monthly_turnover=0.50,
                allow_margin=False,
                wash_sale_window_days=30,
            )
            return ips, int(rng.integers(12, 25)), tax_bracket

        # AGGRESSIVE
        min_cash = float(round(rng.uniform(0.02, 0.03), 3))
        target_weights = {
            AssetClass.EQUITY: 0.82,
            AssetClass.FIXED_INCOME: 0.08,
            AssetClass.COMMODITY: 0.03,
            AssetClass.ALTERNATIVE: 0.04,
            AssetClass.CASH: 0.03,
        }
        ips = IPSConstraints(
            target_weights=target_weights,
            drift_tolerance=0.06,
            max_single_asset_weight=0.25,
            min_cash_ratio=min_cash,
            max_portfolio_volatility=0.24,
            max_asset_risk_rating=5,
            excluded_sectors=excluded_sectors,
            min_esg_score=min_esg,
            max_monthly_turnover=0.55,
            allow_margin=False,
            wash_sale_window_days=30,
        )
        return ips, int(rng.integers(15, 35)), tax_bracket

    def _generate_liquidity_events(
        self, initial_capital: float, rng: np.random.Generator
    ) -> list[tuple[int, float]]:
        if self.num_days < 30:
            return []
        events: list[tuple[int, float]] = []
        n_events = int(rng.integers(2, 5))
        days = sorted(int(d) for d in rng.choice(range(15, self.num_days - 5), size=n_events, replace=False))
        for d in days:
            # Mix of deposits (+) and withdrawals (-) between 2% and 7% of initial capital
            is_deposit = bool(rng.random() < 0.45)
            pct = float(rng.uniform(0.02, 0.07))
            amount = round(initial_capital * pct, 2)
            events.append((d, amount if is_deposit else -amount))
        return events

    @staticmethod
    def build_initial_portfolio(
        client: ClientProfile,
        assets: list[Asset],
        day0_snapshot: MarketSnapshot,
        cov_matrix: np.ndarray,
        ticker_index: dict[str, int],
    ) -> PortfolioState:
        """Fund Day-0 portfolio strictly compliant with the client's IPS constraints."""
        eligible = [
            a
            for a in assets
            if not a.is_leveraged
            and not a.is_restricted_default
            and a.risk_rating <= client.ips.max_asset_risk_rating
            and a.sector not in client.ips.excluded_sectors
            and a.esg_score >= client.ips.min_esg_score
        ]

        # Group eligible assets by asset class
        by_class: dict[AssetClass, list[Asset]] = {}
        for a in eligible:
            by_class.setdefault(a.asset_class, []).append(a)

        # Compute target weights per ticker while respecting single-asset caps and empty classes
        desired_ticker_weights: dict[str, float] = {}
        unallocated_weight = 0.0

        # Keep an extra 1% buffer above min_cash_ratio in physical cash
        reserved_cash_weight = min(0.95, client.ips.min_cash_ratio + 0.01)

        for ac, ac_weight in client.ips.target_weights.items():
            if ac == AssetClass.CASH:
                # Hold min_cash_ratio + buffer in cash; any remaining CASH target in SGOV if eligible
                extra_cash_etf = max(0.0, ac_weight - reserved_cash_weight)
                if extra_cash_etf > 0 and AssetClass.CASH in by_class:
                    sgov = by_class[AssetClass.CASH][0]
                    desired_ticker_weights[sgov.ticker] = min(
                        extra_cash_etf, client.ips.max_single_asset_weight
                    )
                continue

            candidates = by_class.get(ac, [])
            if not candidates:
                unallocated_weight += ac_weight
                continue

            # Equal-weight within asset class, capped at max_single_asset_weight * 0.92 for drift headroom
            cap = client.ips.max_single_asset_weight * 0.92
            per_asset = min(ac_weight / len(candidates), cap)
            for c in candidates:
                desired_ticker_weights[c.ticker] = desired_ticker_weights.get(c.ticker, 0.0) + per_asset
            used = per_asset * len(candidates)
            if used < ac_weight:
                unallocated_weight += ac_weight - used

        # Route any leftover weight into Fixed Income (or Cash if none)
        if unallocated_weight > 1e-6:
            fi_candidates = by_class.get(AssetClass.FIXED_INCOME, [])
            cap = client.ips.max_single_asset_weight * 0.92
            for c in fi_candidates:
                if unallocated_weight <= 1e-6:
                    break
                cur = desired_ticker_weights.get(c.ticker, 0.0)
                room = max(0.0, cap - cur)
                add = min(room, unallocated_weight)
                if add > 0:
                    desired_ticker_weights[c.ticker] = cur + add
                    unallocated_weight -= add

        # Ensure total invested weight leaves at least reserved_cash_weight
        total_invested = sum(desired_ticker_weights.values())
        max_invested = 1.0 - reserved_cash_weight
        if total_invested > max_invested and total_invested > 0:
            scale = max_invested / total_invested
            desired_ticker_weights = {t: w * scale for t, w in desired_ticker_weights.items()}

        # Verify projected portfolio volatility <= max_portfolio_volatility; de-risk into cash if needed
        tickers = list(desired_ticker_weights.keys())
        if tickers:
            w_vec = np.zeros(len(ticker_index), dtype=float)
            for t, w in desired_ticker_weights.items():
                w_vec[ticker_index[t]] = w
            proj_vol = float(np.sqrt(max(0.0, float(w_vec @ cov_matrix @ w_vec))))
            if proj_vol > client.ips.max_portfolio_volatility * 0.95 and proj_vol > 0:
                vol_scale = (client.ips.max_portfolio_volatility * 0.92) / proj_vol
                desired_ticker_weights = {t: w * vol_scale for t, w in desired_ticker_weights.items()}

        # Convert weights into initial Positions and cash
        capital = client.initial_capital
        positions: dict[str, Position] = {}
        spent = 0.0
        for ticker, weight in desired_ticker_weights.items():
            if weight <= 1e-5:
                continue
            price = day0_snapshot.prices[ticker]
            notional = capital * weight
            qty = round(notional / price, 6)
            if qty <= 0:
                continue
            mkt_val = qty * price
            spent += mkt_val
            positions[ticker] = Position(
                ticker=ticker,
                quantity=qty,
                avg_cost=price,
                market_value=mkt_val,
                tax_lots=[
                    TaxLot(
                        ticker=ticker,
                        quantity=qty,
                        cost_basis=price,
                        acquired_day=day0_snapshot.day_index,
                    )
                ],
            )

        return PortfolioState(
            client_id=client.client_id,
            cash=capital - spent,
            positions=positions,
        )
