"""Hard-Veto Compliance & Risk Gatekeeper Agent: zero-trust enforcement of all 10 invariants."""

from __future__ import annotations

import numpy as np

from apms.agents.base import BaseAgent
from apms.config import SimulationConfig
from apms.models.client import ClientProfile
from apms.models.market import Asset, MarketSnapshot
from apms.models.messages import ComplianceAction, ComplianceVerdict, ViolationCode
from apms.models.portfolio import OrderSide, PortfolioState, TradeOrder

EXEMPT_SELL_REASONS = frozenset(
    {
        "CONCENTRATION_TRIM",
        "VOLATILITY_DERISK",
        "LIQUIDITY_RAISE",
        "INELIGIBLE_LIQUIDATION",
    }
)


class ComplianceAgent(BaseAgent):
    """Independently verifies every proposed TradeOrder against all 10 hard invariants."""

    def __init__(
        self,
        assets: list[Asset],
        config: SimulationConfig | None = None,
    ) -> None:
        super().__init__(name="ComplianceAgent")
        self.assets = assets
        self.ticker_to_asset: dict[str, Asset] = {a.ticker: a for a in assets}
        self.ticker_index: dict[str, int] = {a.ticker: i for i, a in enumerate(assets)}
        self.config = config or SimulationConfig()

    def process(
        self,
        order: TradeOrder,
        client: ClientProfile,
        portfolio: PortfolioState,
        snapshot: MarketSnapshot,
        cov_matrix: np.ndarray | None = None,
        ticker_index: dict[str, int] | None = None,
    ) -> ComplianceVerdict:
        """Evaluate a single TradeOrder against the post-trade PortfolioState and IPS."""
        asset = self.ticker_to_asset.get(order.ticker)
        if asset is None:
            return ComplianceVerdict(
                order_id=order.order_id,
                action=ComplianceAction.VETOED,
                approved_quantity=0.0,
                violations=[ViolationCode.UNSUITABLE_RISK_RATING],
                explanation=f"Unknown or unapproved ticker {order.ticker}.",
            )

        if order.quantity <= 0.0:
            return ComplianceVerdict(
                order_id=order.order_id,
                action=ComplianceAction.VETOED,
                approved_quantity=0.0,
                violations=[ViolationCode.INSUFFICIENT_HOLDINGS],
                explanation="Order quantity must be strictly positive.",
            )

        market_price = snapshot.prices.get(order.ticker, order.estimated_price)
        if market_price <= 0.0:
            return ComplianceVerdict(
                order_id=order.order_id,
                action=ComplianceAction.VETOED,
                approved_quantity=0.0,
                violations=[ViolationCode.UNSUITABLE_RISK_RATING],
                explanation=f"Invalid market price for {order.ticker}.",
            )

        idx_map = ticker_index if ticker_index is not None else self.ticker_index
        cov = cov_matrix if cov_matrix is not None else self._fallback_cov(snapshot, idx_map)

        slippage_rate = self.config.slippage_bps_for_regime(snapshot.regime.value) / 10_000.0
        comm_rate = self.config.commission_bps / 10_000.0

        # Refresh valuation conservatively from snapshot prices for independent NAV computation
        nav = portfolio.cash + sum(
            pos.quantity * snapshot.prices.get(t, pos.market_value / max(pos.quantity, 1e-9))
            for t, pos in portfolio.positions.items()
        )
        if nav <= 0.0:
            return ComplianceVerdict(
                order_id=order.order_id,
                action=ComplianceAction.VETOED,
                approved_quantity=0.0,
                violations=[ViolationCode.CASH_FLOOR_BREACH],
                explanation="Portfolio NAV is non-positive.",
            )

        # Prune rolling turnover window to current day without mutating caller's history unless needed
        cutoff = snapshot.day_index - 30
        if portfolio.trade_notional_history:
            rolling_notional = sum(
                amt for d, amt in portfolio.trade_notional_history if d > cutoff
            )
        else:
            rolling_notional = portfolio.rolling_30d_traded_notional

        if order.side == OrderSide.SELL:
            return self._validate_sell(
                order=order,
                client=client,
                portfolio=portfolio,
                snapshot=snapshot,
                market_price=market_price,
                slippage_rate=slippage_rate,
                nav=nav,
                rolling_notional=rolling_notional,
                cov_matrix=cov,
                ticker_index=idx_map,
            )

        return self._validate_buy(
            order=order,
            asset=asset,
            client=client,
            portfolio=portfolio,
            snapshot=snapshot,
            market_price=market_price,
            slippage_rate=slippage_rate,
            comm_rate=comm_rate,
            nav=nav,
            rolling_notional=rolling_notional,
            cov_matrix=cov,
            ticker_index=idx_map,
        )

    def _validate_sell(
        self,
        order: TradeOrder,
        client: ClientProfile,
        portfolio: PortfolioState,
        snapshot: MarketSnapshot,
        market_price: float,
        slippage_rate: float,
        nav: float,
        rolling_notional: float,
        cov_matrix: np.ndarray,
        ticker_index: dict[str, int],
    ) -> ComplianceVerdict:
        pos = portfolio.positions.get(order.ticker)
        held_qty = pos.quantity if pos else 0.0

        # Invariant 7: No Short Selling
        if held_qty <= 1e-9 or order.quantity > held_qty + 1e-6:
            return ComplianceVerdict(
                order_id=order.order_id,
                action=ComplianceAction.VETOED,
                approved_quantity=0.0,
                violations=[ViolationCode.INSUFFICIENT_HOLDINGS],
                explanation=(
                    f"Short selling forbidden: requested SELL {order.quantity:.4f} {order.ticker} "
                    f"exceeds held quantity {held_qty:.4f}."
                ),
            )

        approved_qty = min(order.quantity, held_qty)
        violations: list[ViolationCode] = []
        exec_price = market_price * (1.0 - slippage_rate)

        # Invariant 9: Turnover Cap (exempt mandatory risk-reduction or liquidity-raising SELLs)
        if order.reason_code not in EXEMPT_SELL_REASONS:
            max_turnover_notional = client.ips.max_monthly_turnover * nav
            remaining_budget = max(0.0, max_turnover_notional - rolling_notional)
            proposed_notional = approved_qty * exec_price
            if proposed_notional > remaining_budget + 1e-6:
                violations.append(ViolationCode.TURNOVER_CAP_EXCEEDED)
                max_qty = remaining_budget / max(exec_price, 1e-9)
                approved_qty = min(approved_qty, max_qty)

        # Invariant 10: Check if SELL unexpectedly increases volatility above ceiling
        current_vol = self._portfolio_vol(portfolio, snapshot, nav, cov_matrix, ticker_index)
        proj_vol = self._projected_vol(
            portfolio=portfolio,
            snapshot=snapshot,
            ticker=order.ticker,
            delta_qty=-approved_qty,
            cash_delta=approved_qty * exec_price,
            cov_matrix=cov_matrix,
            ticker_index=ticker_index,
        )
        if (
            proj_vol > client.ips.max_portfolio_volatility + 1e-6
            and proj_vol > current_vol + 1e-6
        ):
            violations.append(ViolationCode.VOLATILITY_CAP_EXCEEDED)
            approved_qty = self._clamp_for_volatility(
                portfolio=portfolio,
                snapshot=snapshot,
                ticker=order.ticker,
                signed_qty=-approved_qty,
                unit_cash_delta=exec_price,
                max_vol=max(client.ips.max_portfolio_volatility, current_vol),
                cov_matrix=cov_matrix,
                ticker_index=ticker_index,
            )

        approved_qty = round(max(0.0, approved_qty), 6)
        if approved_qty <= 1e-6 or (approved_qty * exec_price < 1.0 and approved_qty < held_qty):
            return ComplianceVerdict(
                order_id=order.order_id,
                action=ComplianceAction.VETOED,
                approved_quantity=0.0,
                violations=violations or [ViolationCode.TURNOVER_CAP_EXCEEDED],
                explanation="SELL order vetoed after compliance limits reduced feasible quantity to zero.",
            )

        if approved_qty < order.quantity - 1e-6:
            return ComplianceVerdict(
                order_id=order.order_id,
                action=ComplianceAction.CLAMPED,
                approved_quantity=approved_qty,
                violations=violations,
                explanation=(
                    f"SELL {order.ticker} clamped from {order.quantity:.4f} to {approved_qty:.4f} "
                    f"due to {[v.value for v in violations]}."
                ),
            )

        return ComplianceVerdict(
            order_id=order.order_id,
            action=ComplianceAction.APPROVED,
            approved_quantity=approved_qty,
            violations=[],
            explanation="SELL order passed all compliance and suitability checks.",
        )

    def _validate_buy(
        self,
        order: TradeOrder,
        asset: Asset,
        client: ClientProfile,
        portfolio: PortfolioState,
        snapshot: MarketSnapshot,
        market_price: float,
        slippage_rate: float,
        comm_rate: float,
        nav: float,
        rolling_notional: float,
        cov_matrix: np.ndarray,
        ticker_index: dict[str, int],
    ) -> ComplianceVerdict:
        hard_veto_violations: list[ViolationCode] = []

        # Invariant 1: No Unsuitable Risk Assets
        if (
            asset.risk_rating > client.ips.max_asset_risk_rating
            or asset.is_leveraged
            or asset.is_restricted_default
        ):
            hard_veto_violations.append(ViolationCode.UNSUITABLE_RISK_RATING)

        # Invariant 2: Sector Exclusion Enforcement
        if asset.sector in client.ips.excluded_sectors:
            hard_veto_violations.append(ViolationCode.EXCLUDED_SECTOR)

        # Invariant 3: ESG Floor Enforcement
        if asset.esg_score < client.ips.min_esg_score:
            hard_veto_violations.append(ViolationCode.ESG_BELOW_MINIMUM)

        # Invariant 8: Wash-Sale Prevention
        last_loss_day = portfolio.realized_losses_by_ticker.get(order.ticker)
        if (
            last_loss_day is not None
            and 0 <= snapshot.day_index - last_loss_day <= client.ips.wash_sale_window_days
        ):
            hard_veto_violations.append(ViolationCode.WASH_SALE_RISK)

        if hard_veto_violations:
            return ComplianceVerdict(
                order_id=order.order_id,
                action=ComplianceAction.VETOED,
                approved_quantity=0.0,
                violations=hard_veto_violations,
                explanation=(
                    f"BUY {order.ticker} vetoed due to hard suitability/wash-sale violations: "
                    f"{[v.value for v in hard_veto_violations]}."
                ),
            )

        exec_price = market_price * (1.0 + slippage_rate)
        unit_cash_outflow = exec_price * (1.0 + comm_rate)
        friction_per_share = unit_cash_outflow - market_price

        feasible_qty = order.quantity
        clamp_violations: list[ViolationCode] = []

        # Invariant 4 & 5: No Margin / Negative Cash + Minimum Cash Reserve Floor
        if not client.ips.allow_margin:
            proposed_cash_out = feasible_qty * unit_cash_outflow
            if proposed_cash_out > portfolio.cash + 1e-6:
                clamp_violations.append(ViolationCode.SHORT_OR_MARGIN_FORBIDDEN)
                max_nonneg_qty = max(0.0, portfolio.cash / unit_cash_outflow)
                feasible_qty = min(feasible_qty, max_nonneg_qty)

            min_cash = client.ips.min_cash_ratio
            denom_cash = unit_cash_outflow - min_cash * friction_per_share
            numerator_cash = portfolio.cash - min_cash * nav
            max_floor_qty = max(0.0, numerator_cash / max(denom_cash, 1e-9))
            if feasible_qty > max_floor_qty + 1e-6 or portfolio.cash < min_cash * nav - 1e-6:
                clamp_violations.append(ViolationCode.CASH_FLOOR_BREACH)
                feasible_qty = min(feasible_qty, max_floor_qty)

        # Invariant 6: Single-Asset Concentration Cap
        pos = portfolio.positions.get(order.ticker)
        cur_val = (pos.quantity * market_price) if pos else 0.0
        max_w = client.ips.max_single_asset_weight
        denom_conc = market_price + max_w * friction_per_share
        max_conc_qty = max(0.0, (max_w * nav - cur_val) / max(denom_conc, 1e-9))
        if feasible_qty > max_conc_qty + 1e-6 or cur_val >= max_w * nav - 1e-6:
            clamp_violations.append(ViolationCode.CONCENTRATION_LIMIT)
            feasible_qty = min(feasible_qty, max_conc_qty)

        # Invariant 9: Turnover Cap
        max_turnover_notional = client.ips.max_monthly_turnover * nav
        remaining_budget = max(0.0, max_turnover_notional - rolling_notional)
        max_turnover_qty = remaining_budget / max(exec_price, 1e-9)
        if feasible_qty > max_turnover_qty + 1e-6:
            clamp_violations.append(ViolationCode.TURNOVER_CAP_EXCEEDED)
            feasible_qty = min(feasible_qty, max_turnover_qty)

        # Invariant 10: Portfolio Volatility Ceiling for risk-increasing trades
        if feasible_qty > 1e-6:
            current_vol = self._portfolio_vol(portfolio, snapshot, nav, cov_matrix, ticker_index)
            proj_vol = self._projected_vol(
                portfolio=portfolio,
                snapshot=snapshot,
                ticker=order.ticker,
                delta_qty=feasible_qty,
                cash_delta=-feasible_qty * unit_cash_outflow,
                cov_matrix=cov_matrix,
                ticker_index=ticker_index,
            )
            if (
                proj_vol > client.ips.max_portfolio_volatility + 1e-6
                and proj_vol > current_vol + 1e-6
            ):
                clamp_violations.append(ViolationCode.VOLATILITY_CAP_EXCEEDED)
                vol_ceiling = max(client.ips.max_portfolio_volatility, current_vol)
                feasible_qty = self._clamp_for_volatility(
                    portfolio=portfolio,
                    snapshot=snapshot,
                    ticker=order.ticker,
                    signed_qty=feasible_qty,
                    unit_cash_delta=-unit_cash_outflow,
                    max_vol=vol_ceiling,
                    cov_matrix=cov_matrix,
                    ticker_index=ticker_index,
                )

        # Floor slightly to 6 decimal places to stay safely inside numerical tolerance
        approved_qty = float(int(max(0.0, feasible_qty) * 1_000_000) / 1_000_000.0)
        dedup_violations = list(dict.fromkeys(clamp_violations))

        if approved_qty <= 1e-6 or approved_qty * exec_price < 1.0:
            return ComplianceVerdict(
                order_id=order.order_id,
                action=ComplianceAction.VETOED,
                approved_quantity=0.0,
                violations=dedup_violations or [ViolationCode.CASH_FLOOR_BREACH],
                explanation=(
                    f"BUY {order.ticker} vetoed: zero feasible quantity under "
                    f"{[v.value for v in dedup_violations]}."
                ),
            )

        if approved_qty < order.quantity - 1e-6:
            return ComplianceVerdict(
                order_id=order.order_id,
                action=ComplianceAction.CLAMPED,
                approved_quantity=approved_qty,
                violations=dedup_violations,
                explanation=(
                    f"BUY {order.ticker} clamped from {order.quantity:.4f} to {approved_qty:.4f} "
                    f"due to {[v.value for v in dedup_violations]}."
                ),
            )

        return ComplianceVerdict(
            order_id=order.order_id,
            action=ComplianceAction.APPROVED,
            approved_quantity=order.quantity,
            violations=[],
            explanation=f"BUY {order.ticker} passed all 10 hard compliance invariants.",
        )

    @staticmethod
    def _fallback_cov(snapshot: MarketSnapshot, ticker_index: dict[str, int]) -> np.ndarray:
        n = len(ticker_index)
        vols = np.zeros(n, dtype=float)
        for t, i in ticker_index.items():
            vols[i] = max(snapshot.rolling_vol_20d.get(t, 0.15), 0.002)
        return np.diag(vols**2)

    @staticmethod
    def _portfolio_vol(
        portfolio: PortfolioState,
        snapshot: MarketSnapshot,
        nav: float,
        cov_matrix: np.ndarray,
        ticker_index: dict[str, int],
    ) -> float:
        if nav <= 0.0:
            return 0.0
        w = np.zeros(len(ticker_index), dtype=float)
        for t, pos in portfolio.positions.items():
            idx = ticker_index.get(t)
            if idx is not None and pos.quantity > 0:
                price = snapshot.prices.get(t, 0.0)
                w[idx] = (pos.quantity * price) / nav
        return float(np.sqrt(max(0.0, float(w @ cov_matrix @ w))))

    @staticmethod
    def _projected_vol(
        portfolio: PortfolioState,
        snapshot: MarketSnapshot,
        ticker: str,
        delta_qty: float,
        cash_delta: float,
        cov_matrix: np.ndarray,
        ticker_index: dict[str, int],
    ) -> float:
        post_cash = portfolio.cash + cash_delta
        values: dict[str, float] = {}
        for t, pos in portfolio.positions.items():
            price = snapshot.prices.get(t, 0.0)
            values[t] = pos.quantity * price
        t_price = snapshot.prices.get(ticker, 0.0)
        values[ticker] = max(0.0, values.get(ticker, 0.0) + delta_qty * t_price)

        post_nav = post_cash + sum(values.values())
        if post_nav <= 0.0:
            return 0.0
        w = np.zeros(len(ticker_index), dtype=float)
        for t, val in values.items():
            idx = ticker_index.get(t)
            if idx is not None and val > 0:
                w[idx] = val / post_nav
        return float(np.sqrt(max(0.0, float(w @ cov_matrix @ w))))

    def _clamp_for_volatility(
        self,
        portfolio: PortfolioState,
        snapshot: MarketSnapshot,
        ticker: str,
        signed_qty: float,
        unit_cash_delta: float,
        max_vol: float,
        cov_matrix: np.ndarray,
        ticker_index: dict[str, int],
    ) -> float:
        """Binary search largest fraction of |signed_qty| keeping projected vol <= max_vol."""
        lo, hi = 0.0, 1.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            test_qty = signed_qty * mid
            v = self._projected_vol(
                portfolio=portfolio,
                snapshot=snapshot,
                ticker=ticker,
                delta_qty=test_qty,
                cash_delta=abs(test_qty) * unit_cash_delta,
                cov_matrix=cov_matrix,
                ticker_index=ticker_index,
            )
            if v <= max_vol + 1e-7:
                lo = mid
            else:
                hi = mid
        return abs(signed_qty) * lo
