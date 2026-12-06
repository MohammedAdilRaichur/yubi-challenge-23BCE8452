"""Client Suitability & IPS Monitor Agent: filters eligible assets and detects drift/risk triggers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from apms.agents.base import BaseAgent
from apms.agents.market_agent import MarketIntelligenceReport
from apms.config import SimulationConfig
from apms.models.client import ClientProfile
from apms.models.market import Asset, AssetClass
from apms.models.portfolio import PortfolioState


@dataclass(frozen=True)
class SuitabilityReport:
    """Per-client daily suitability, drift, concentration, and liquidity diagnostic."""

    client_id: str
    day_index: int
    eligible_assets: list[Asset]
    eligible_tickers: set[str]
    ineligible_held_tickers: list[str]
    class_weights: dict[AssetClass, float]
    max_drift: float
    overweight_tickers: list[str]
    cash_ratio: float
    cash_to_raise: float
    current_volatility: float
    needs_rebalance: bool
    triggers: list[str] = field(default_factory=list)


class SuitabilityAgent(BaseAgent):
    """Evaluates asset eligibility, IPS drift, passive concentration, liquidity, and volatility."""

    def __init__(self, assets: list[Asset], config: SimulationConfig | None = None) -> None:
        super().__init__(name="SuitabilityAgent")
        self.assets = assets
        self.ticker_to_asset: dict[str, Asset] = {a.ticker: a for a in assets}
        self.config = config or SimulationConfig()

    @staticmethod
    def is_asset_eligible(asset: Asset, client: ClientProfile) -> bool:
        """Check whether an individual asset is suitable under the client's IPS."""
        if asset.is_leveraged or asset.is_restricted_default:
            return False
        if asset.risk_rating > client.ips.max_asset_risk_rating:
            return False
        if asset.sector in client.ips.excluded_sectors:
            return False
        return asset.esg_score >= client.ips.min_esg_score

    def filter_eligible_universe(
        self, client: ClientProfile, assets: list[Asset] | None = None
    ) -> list[Asset]:
        """Return all assets in the universe satisfying the client's IPS constraints."""
        universe = assets if assets is not None else self.assets
        return [a for a in universe if self.is_asset_eligible(a, client)]

    def process(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        intel: MarketIntelligenceReport,
        last_rebalance_day: int | None = None,
    ) -> SuitabilityReport:
        """Analyze portfolio compliance posture and determine whether rebalancing is required."""
        eligible_assets = self.filter_eligible_universe(client)
        eligible_tickers = {a.ticker for a in eligible_assets}

        nav = max(portfolio.nav, 1e-6)
        cash_ratio = portfolio.cash / nav

        # Compute actual weights by AssetClass and check passive concentration / ineligible holdings
        class_values: dict[AssetClass, float] = {ac: 0.0 for ac in AssetClass}
        class_values[AssetClass.CASH] += portfolio.cash

        overweight_tickers: list[str] = []
        ineligible_held_tickers: list[str] = []
        w_vec = np.zeros(len(intel.ticker_index), dtype=float)

        conc_trigger_limit = max(
            0.01, client.ips.max_single_asset_weight - self.config.concentration_buffer
        )

        for ticker, pos in portfolio.positions.items():
            if pos.quantity <= 0:
                continue
            asset = self.ticker_to_asset.get(ticker)
            if asset is None:
                continue
            val = pos.market_value
            class_values[asset.asset_class] += val
            weight = val / nav
            if ticker in intel.ticker_index:
                w_vec[intel.ticker_index[ticker]] = weight
            if ticker not in eligible_tickers:
                ineligible_held_tickers.append(ticker)
            if weight > conc_trigger_limit:
                overweight_tickers.append(ticker)

        class_weights = {ac: val / nav for ac, val in class_values.items()}

        max_drift = max(
            abs(class_weights.get(ac, 0.0) - target_w)
            for ac, target_w in client.ips.target_weights.items()
        )

        current_volatility = float(np.sqrt(max(0.0, float(w_vec @ intel.cov_matrix @ w_vec))))

        # Upcoming withdrawal lookahead
        cash_to_raise = 0.0
        for event_day, amount in client.liquidity_event_days:
            if (
                amount < 0
                and 0 <= event_day - intel.day_index <= self.config.liquidity_lookahead_days
            ):
                needed = abs(amount) + client.ips.min_cash_ratio * (nav + amount)
                if portfolio.cash < needed:
                    cash_to_raise = max(cash_to_raise, needed - portfolio.cash)

        if cash_ratio < client.ips.min_cash_ratio:
            cash_to_raise = max(
                cash_to_raise, (client.ips.min_cash_ratio + 0.005) * nav - portfolio.cash
            )

        triggers: list[str] = []
        if ineligible_held_tickers:
            triggers.append("INELIGIBLE_HOLDING")
        if overweight_tickers:
            triggers.append("CONCENTRATION_BREACH")
        if cash_to_raise > self.config.min_trade_notional:
            triggers.append("LIQUIDITY_NEED")
        if current_volatility > client.ips.max_portfolio_volatility:
            triggers.append("VOLATILITY_BREACH")

        turnover_exhausted = (
            portfolio.rolling_30d_traded_notional >= client.ips.max_monthly_turnover * nav * 0.95
        )
        in_cooldown = last_rebalance_day is not None and (intel.day_index - last_rebalance_day) < 5

        if not turnover_exhausted and not in_cooldown:
            if max_drift > client.ips.drift_tolerance:
                triggers.append("DRIFT_BREACH")
            if intel.regime_changed:
                triggers.append("REGIME_SHIFT")
            if (
                intel.day_index > 0
                and intel.day_index % self.config.monthly_rebalance_interval == 0
                and max_drift > client.ips.drift_tolerance * 0.4
            ):
                triggers.append("MONTHLY_REVIEW")

        return SuitabilityReport(
            client_id=client.client_id,
            day_index=intel.day_index,
            eligible_assets=eligible_assets,
            eligible_tickers=eligible_tickers,
            ineligible_held_tickers=ineligible_held_tickers,
            class_weights=class_weights,
            max_drift=max_drift,
            overweight_tickers=overweight_tickers,
            cash_ratio=cash_ratio,
            cash_to_raise=cash_to_raise,
            current_volatility=current_volatility,
            needs_rebalance=len(triggers) > 0,
            triggers=triggers,
        )
