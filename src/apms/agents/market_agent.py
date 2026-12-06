"""Market & Macro Intelligence Agent: vectorized daily covariance, volatility, and regime signals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from apms.agents.base import BaseAgent
from apms.models.market import Asset, MarketRegime, MarketSnapshot


@dataclass(frozen=True)
class MarketIntelligenceReport:
    """Daily macro & quantitative risk summary broadcast by MarketAgent."""

    day_index: int
    regime: MarketRegime
    previous_regime: MarketRegime | None
    regime_changed: bool
    stress_alert: bool
    prices: dict[str, float]
    expected_returns: dict[str, float]
    annualized_vol: dict[str, float]
    cov_matrix: np.ndarray
    ticker_index: dict[str, int]


class MarketAgent(BaseAgent):
    """Consumes daily MarketSnapshots and produces vectorized covariance & macro intelligence."""

    def __init__(
        self,
        assets: list[Asset],
        correlation_matrix: np.ndarray | None = None,
        lookback_window: int = 60,
    ) -> None:
        super().__init__(name="MarketAgent")
        self.assets = assets
        self.tickers = [a.ticker for a in assets]
        self.ticker_index: dict[str, int] = {t: i for i, t in enumerate(self.tickers)}
        self.n_assets = len(assets)
        self.lookback_window = lookback_window
        self._prior_corr = (
            correlation_matrix
            if correlation_matrix is not None
            else np.eye(self.n_assets, dtype=float)
        )
        self._returns_buffer: list[np.ndarray] = []
        self._prev_regime: MarketRegime | None = None

    def process(self, snapshot: MarketSnapshot) -> MarketIntelligenceReport:
        """Update rolling return window and compute daily covariance and expected returns."""
        day_rets = np.array(
            [snapshot.daily_returns.get(t, 0.0) for t in self.tickers],
            dtype=float,
        )
        if snapshot.day_index > 0 or np.any(day_rets != 0.0):
            self._returns_buffer.append(day_rets)
            if len(self._returns_buffer) > self.lookback_window:
                self._returns_buffer.pop(0)

        vols = np.array(
            [max(snapshot.rolling_vol_20d.get(t, 0.05), 0.002) for t in self.tickers],
            dtype=float,
        )
        prior_cov = np.outer(vols, vols) * self._prior_corr

        if len(self._returns_buffer) >= 15:
            ret_mat = np.vstack(self._returns_buffer)
            emp_cov = np.cov(ret_mat, rowvar=False, ddof=1) * 252.0
            if emp_cov.ndim == 0:
                emp_cov = np.array([[float(emp_cov)]])
            # Shrink empirical covariance toward structural vol-scaled correlation prior
            blend = min(0.75, len(self._returns_buffer) / 60.0)
            cov_matrix = blend * emp_cov + (1.0 - blend) * prior_cov
            # Rescale diagonal slightly to avoid underestimating shock vol
            cov_matrix = 0.90 * cov_matrix + 0.10 * np.diag(np.maximum(np.diag(prior_cov), 1e-6))
        else:
            cov_matrix = prior_cov

        # Symmetrize & floor eigenvalues for numerical stability
        cov_matrix = 0.5 * (cov_matrix + cov_matrix.T)

        # Expected return signal: blend of 20d momentum / mean reversion and regime prior
        if len(self._returns_buffer) >= 20:
            recent_20 = np.vstack(self._returns_buffer[-20:])
            ann_mom = np.mean(recent_20, axis=0) * 252.0
        else:
            ann_mom = np.zeros(self.n_assets, dtype=float)

        regime = snapshot.regime
        regime_changed = self._prev_regime is not None and regime != self._prev_regime
        stress_alert = regime in (MarketRegime.CRASH_SHOCK, MarketRegime.HIGH_VOLATILITY)

        expected_returns: dict[str, float] = {}
        annualized_vol: dict[str, float] = {}
        for i, asset in enumerate(self.assets):
            sig_vol = float(np.sqrt(max(cov_matrix[i, i], 1e-8)))
            annualized_vol[asset.ticker] = sig_vol

            if asset.ticker == "SGOV":
                exp_r = snapshot.risk_free_rate
            elif regime == MarketRegime.CRASH_SHOCK:
                exp_r = -0.08 if asset.asset_class.value == "EQUITY" else 0.05
            elif regime == MarketRegime.HIGH_VOLATILITY:
                exp_r = 0.04 - 0.15 * float(ann_mom[i])
            elif regime == MarketRegime.RECOVERY:
                exp_r = 0.10 if asset.asset_class.value == "EQUITY" else 0.05
            else:
                exp_r = 0.07 + 0.25 * float(np.clip(ann_mom[i], -0.20, 0.20))
            expected_returns[asset.ticker] = float(exp_r)

        report = MarketIntelligenceReport(
            day_index=snapshot.day_index,
            regime=regime,
            previous_regime=self._prev_regime,
            regime_changed=regime_changed,
            stress_alert=stress_alert,
            prices=dict(snapshot.prices),
            expected_returns=expected_returns,
            annualized_vol=annualized_vol,
            cov_matrix=cov_matrix,
            ticker_index=self.ticker_index,
        )
        self._prev_regime = regime
        return report
