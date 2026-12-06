"""Portfolio Optimization & Rebalancing Agent: computes constrained target weights and orders."""

from __future__ import annotations

import numpy as np

from apms.agents.base import BaseAgent
from apms.agents.market_agent import MarketIntelligenceReport
from apms.agents.suitability_agent import SuitabilityReport
from apms.config import SimulationConfig
from apms.models.client import ClientProfile
from apms.models.market import Asset, AssetClass, MarketRegime
from apms.models.portfolio import OrderSide, PortfolioState, TradeOrder


class StrategistAgent(BaseAgent):
    """Translates market intelligence and suitability diagnostics into ordered TradeOrders."""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        super().__init__(name="StrategistAgent")
        self.config = config or SimulationConfig()
        self._order_seq = 0

    def _next_order_id(self, day_index: int, client_id: str) -> str:
        self._order_seq += 1
        return f"ORD-{day_index:03d}-{client_id}-{self._order_seq:06d}"

    def process(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        intel: MarketIntelligenceReport,
        suitability: SuitabilityReport,
    ) -> list[TradeOrder]:
        """Generate SELL-first ordered TradeOrder proposals for the client."""
        if not suitability.needs_rebalance:
            return []

        nav = max(portfolio.nav, 1e-6)
        day_idx = intel.day_index

        # 1. Compute target dollar allocations per eligible ticker
        target_weights = self._compute_target_weights(
            client=client,
            intel=intel,
            eligible_assets=suitability.eligible_assets,
            cash_to_raise=suitability.cash_to_raise,
            nav=nav,
        )

        sell_orders: list[TradeOrder] = []
        buy_orders: list[TradeOrder] = []

        # Track tickers already handled by mandatory trims so we don't double-sell
        planned_sell_qty: dict[str, float] = {}

        # 2. Mandatory ineligible liquidations
        for ticker in suitability.ineligible_held_tickers:
            pos = portfolio.positions.get(ticker)
            if pos and pos.quantity > 1e-6:
                price = intel.prices[ticker]
                sell_orders.append(
                    TradeOrder(
                        order_id=self._next_order_id(day_idx, client.client_id),
                        client_id=client.client_id,
                        day_index=day_idx,
                        ticker=ticker,
                        side=OrderSide.SELL,
                        quantity=round(pos.quantity, 6),
                        estimated_price=price,
                        reason_code="INELIGIBLE_LIQUIDATION",
                        rationale=f"Liquidate ineligible holding {ticker} under client IPS.",
                    )
                )
                planned_sell_qty[ticker] = pos.quantity

        # 3. Handle positions that exceed target weight (including concentration & vol de-risk)
        for ticker, pos in sorted(portfolio.positions.items()):
            if ticker in suitability.ineligible_held_tickers or pos.quantity <= 1e-6:
                continue
            price = intel.prices.get(ticker, 0.0)
            if price <= 0:
                continue

            cur_val = pos.quantity * price
            tgt_weight = target_weights.get(ticker, 0.0)
            # Enforce concentration headroom strictly
            tgt_weight = min(tgt_weight, client.ips.max_single_asset_weight * 0.94)
            tgt_val = tgt_weight * nav
            excess_val = cur_val - tgt_val

            is_overweight = ticker in suitability.overweight_tickers
            is_vol_breach = suitability.current_volatility > client.ips.max_portfolio_volatility
            is_liq = suitability.cash_to_raise > self.config.min_trade_notional

            min_threshold = 25.0 if (is_overweight or is_vol_breach or is_liq) else self.config.min_trade_notional
            if excess_val > min_threshold:
                sell_qty = min(pos.quantity, round(excess_val / price, 6))
                if sell_qty > 1e-6:
                    if is_overweight:
                        reason = "CONCENTRATION_TRIM"
                    elif is_vol_breach:
                        reason = "VOLATILITY_DERISK"
                    elif is_liq:
                        reason = "LIQUIDITY_RAISE"
                    else:
                        reason = "REBALANCE_SELL"
                    sell_orders.append(
                        TradeOrder(
                            order_id=self._next_order_id(day_idx, client.client_id),
                            client_id=client.client_id,
                            day_index=day_idx,
                            ticker=ticker,
                            side=OrderSide.SELL,
                            quantity=sell_qty,
                            estimated_price=price,
                            reason_code=reason,
                            rationale=(
                                f"Trim {ticker} from {cur_val / nav:.1%} toward {tgt_weight:.1%} "
                                f"({', '.join(suitability.triggers)})."
                            ),
                        )
                    )
                    planned_sell_qty[ticker] = sell_qty

        # 4. If cash is still short of liquidity need, raise cash pro-rata from remaining holdings
        expected_cash_after_sells = portfolio.cash + sum(
            o.quantity * o.estimated_price * 0.998 for o in sell_orders
        )
        required_cash = client.ips.min_cash_ratio * nav + suitability.cash_to_raise
        if expected_cash_after_sells < required_cash - self.config.min_trade_notional:
            shortfall = required_cash - expected_cash_after_sells
            sell_orders.extend(
                self.propose_liquidation_for_cash(
                    client=client,
                    portfolio=portfolio,
                    intel=intel,
                    cash_needed=shortfall,
                    already_selling=planned_sell_qty,
                )
            )
            # If we had to raise emergency liquidity, skip discretionary BUYs this cycle
            return sell_orders

        # 5. Propose BUY orders for under-allocated eligible assets (skip if raising liquidity)
        if suitability.cash_to_raise <= self.config.min_trade_notional:
            for ticker, tgt_weight in sorted(target_weights.items()):
                # Avoid wash-sale traps proactively (ComplianceAgent also checks independently)
                last_loss_day = portfolio.realized_losses_by_ticker.get(ticker)
                if (
                    last_loss_day is not None
                    and 0 <= day_idx - last_loss_day <= client.ips.wash_sale_window_days
                ):
                    continue

                price = intel.prices.get(ticker, 0.0)
                if price <= 0:
                    continue
                pos = portfolio.positions.get(ticker)
                cur_val = (pos.quantity * price) if pos else 0.0
                tgt_val = tgt_weight * nav
                deficit_val = tgt_val - cur_val

                if deficit_val > self.config.min_trade_notional:
                    buy_qty = round(deficit_val / price, 6)
                    if buy_qty > 1e-6:
                        buy_orders.append(
                            TradeOrder(
                                order_id=self._next_order_id(day_idx, client.client_id),
                                client_id=client.client_id,
                                day_index=day_idx,
                                ticker=ticker,
                                side=OrderSide.BUY,
                                quantity=buy_qty,
                                estimated_price=price,
                                reason_code="REBALANCE_BUY",
                                rationale=(
                                    f"Allocate {ticker} toward target {tgt_weight:.1%} "
                                    f"under regime {intel.regime.value}."
                                ),
                            )
                        )

        return sell_orders + buy_orders

    def propose_liquidation_for_cash(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        intel: MarketIntelligenceReport,
        cash_needed: float,
        already_selling: dict[str, float] | None = None,
    ) -> list[TradeOrder]:
        """Generate pro-rata SELL orders to raise `cash_needed` cleanly."""
        if cash_needed <= 0.0:
            return []
        already_selling = already_selling or {}
        available_holdings: list[tuple[str, float, float]] = []
        total_available_val = 0.0

        for ticker, pos in sorted(portfolio.positions.items()):
            rem_qty = pos.quantity - already_selling.get(ticker, 0.0)
            price = intel.prices.get(ticker, 0.0)
            if rem_qty > 1e-6 and price > 0:
                val = rem_qty * price
                available_holdings.append((ticker, rem_qty, price))
                total_available_val += val

        if total_available_val <= 1e-6:
            return []

        # Gross up slightly for slippage & commission
        gross_target = min(total_available_val, cash_needed * 1.005)
        orders: list[TradeOrder] = []
        for ticker, rem_qty, price in available_holdings:
            share_of_raise = (rem_qty * price) / total_available_val
            sell_notional = gross_target * share_of_raise
            sell_qty = min(rem_qty, round(sell_notional / price, 6))
            if sell_qty > 1e-6:
                orders.append(
                    TradeOrder(
                        order_id=self._next_order_id(intel.day_index, client.client_id),
                        client_id=client.client_id,
                        day_index=intel.day_index,
                        ticker=ticker,
                        side=OrderSide.SELL,
                        quantity=sell_qty,
                        estimated_price=price,
                        reason_code="LIQUIDITY_RAISE",
                        rationale=f"Pro-rata liquidity raise of ${sell_notional:,.2f} from {ticker}.",
                    )
                )
        return orders

    def _compute_target_weights(
        self,
        client: ClientProfile,
        intel: MarketIntelligenceReport,
        eligible_assets: list[Asset],
        cash_to_raise: float,
        nav: float,
    ) -> dict[str, float]:
        """Compute risk- and regime-aware weights within eligible assets."""
        by_class: dict[AssetClass, list[Asset]] = {}
        for asset in eligible_assets:
            by_class.setdefault(asset.asset_class, []).append(asset)

        # Regime-aware tactical tilt staying well inside drift tolerance
        class_targets = dict(client.ips.target_weights)
        if intel.regime == MarketRegime.CRASH_SHOCK:
            eq_cut = min(
                class_targets.get(AssetClass.EQUITY, 0.0) * 0.20,
                client.ips.drift_tolerance * 0.65,
            )
            if eq_cut > 0:
                class_targets[AssetClass.EQUITY] = class_targets.get(AssetClass.EQUITY, 0.0) - eq_cut
                class_targets[AssetClass.FIXED_INCOME] = (
                    class_targets.get(AssetClass.FIXED_INCOME, 0.0) + eq_cut * 0.65
                )
                class_targets[AssetClass.CASH] = (
                    class_targets.get(AssetClass.CASH, 0.0) + eq_cut * 0.35
                )
        elif intel.regime == MarketRegime.HIGH_VOLATILITY:
            eq_cut = min(
                class_targets.get(AssetClass.EQUITY, 0.0) * 0.10,
                client.ips.drift_tolerance * 0.40,
            )
            if eq_cut > 0:
                class_targets[AssetClass.EQUITY] = class_targets.get(AssetClass.EQUITY, 0.0) - eq_cut
                class_targets[AssetClass.CASH] = class_targets.get(AssetClass.CASH, 0.0) + eq_cut

        reserved_cash = min(
            0.95,
            max(client.ips.min_cash_ratio + 0.008, client.ips.min_cash_ratio + cash_to_raise / nav),
        )
        cap = client.ips.max_single_asset_weight * 0.94

        weights: dict[str, float] = {}
        unallocated = 0.0

        for ac, ac_w in class_targets.items():
            if ac == AssetClass.CASH:
                extra = max(0.0, ac_w - reserved_cash)
                if extra > 0 and AssetClass.CASH in by_class:
                    sgov = by_class[AssetClass.CASH][0]
                    weights[sgov.ticker] = min(extra, cap)
                continue

            cands = by_class.get(ac, [])
            if not cands:
                unallocated += ac_w
                continue

            # Risk-adjusted score (mean-variance heuristic tilt within class)
            scores = []
            for a in cands:
                er = intel.expected_returns.get(a.ticker, 0.05)
                vol = max(intel.annualized_vol.get(a.ticker, 0.10), 0.01)
                scores.append(max(0.2, 1.0 + 0.35 * (er / vol)))
            score_sum = sum(scores)

            used = 0.0
            for a, sc in zip(cands, scores):
                w = min(cap, ac_w * (sc / score_sum))
                weights[a.ticker] = weights.get(a.ticker, 0.0) + w
                used += w
            if used < ac_w:
                unallocated += ac_w - used

        if unallocated > 1e-6:
            for a in by_class.get(AssetClass.FIXED_INCOME, []):
                if unallocated <= 1e-6:
                    break
                cur = weights.get(a.ticker, 0.0)
                add = min(max(0.0, cap - cur), unallocated)
                if add > 0:
                    weights[a.ticker] = cur + add
                    unallocated -= add

        total_inv = sum(weights.values())
        max_inv = max(0.0, 1.0 - reserved_cash)
        if total_inv > max_inv and total_inv > 0:
            scale = max_inv / total_inv
            weights = {t: w * scale for t, w in weights.items()}

        # Enforce volatility ceiling proactively
        w_vec = np.zeros(len(intel.ticker_index), dtype=float)
        for t, w in weights.items():
            if t in intel.ticker_index:
                w_vec[intel.ticker_index[t]] = w
        proj_vol = float(np.sqrt(max(0.0, float(w_vec @ intel.cov_matrix @ w_vec))))
        vol_target = client.ips.max_portfolio_volatility * 0.92
        if proj_vol > vol_target and proj_vol > 0:
            scale = vol_target / proj_vol
            weights = {t: w * scale for t, w in weights.items()}

        return weights
