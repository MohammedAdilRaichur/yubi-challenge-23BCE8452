"""Deterministic 504-day multi-asset regime-switching market simulator."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from apms.models.market import Asset, AssetClass, MarketRegime, MarketSnapshot


def build_asset_universe() -> list[Asset]:
    """Return the 18 investable instruments with realistic ESG, risk, and sector metadata."""
    return [
        # Equities (9 including leveraged restriction test instrument)
        Asset(
            ticker="VTI",
            name="Vanguard Total Stock Market ETF",
            asset_class=AssetClass.EQUITY,
            sector="Broad Equity",
            esg_score=72,
            risk_rating=3,
            expense_ratio=0.0003,
        ),
        Asset(
            ticker="USMV",
            name="iShares MSCI USA Min Vol Factor ETF",
            asset_class=AssetClass.EQUITY,
            sector="Broad Equity",
            esg_score=79,
            risk_rating=2,
            expense_ratio=0.0015,
        ),
        Asset(
            ticker="QQQ",
            name="Invesco QQQ Trust (Tech Growth)",
            asset_class=AssetClass.EQUITY,
            sector="Technology",
            esg_score=78,
            risk_rating=4,
            expense_ratio=0.0020,
        ),
        Asset(
            ticker="XLV",
            name="Health Care Select Sector SPDR",
            asset_class=AssetClass.EQUITY,
            sector="Healthcare",
            esg_score=80,
            risk_rating=3,
            expense_ratio=0.0010,
        ),
        Asset(
            ticker="XLE",
            name="Energy Select Sector SPDR",
            asset_class=AssetClass.EQUITY,
            sector="Energy",
            esg_score=35,
            risk_rating=4,
            expense_ratio=0.0010,
        ),
        Asset(
            ticker="ITA",
            name="iShares U.S. Aerospace & Defense ETF",
            asset_class=AssetClass.EQUITY,
            sector="Defense",
            esg_score=28,
            risk_rating=4,
            expense_ratio=0.0040,
        ),
        Asset(
            ticker="TOBC",
            name="Global Tobacco & Sin Industries ETF",
            asset_class=AssetClass.EQUITY,
            sector="Tobacco",
            esg_score=15,
            risk_rating=4,
            expense_ratio=0.0045,
        ),
        Asset(
            ticker="EEM",
            name="iShares MSCI Emerging Markets ETF",
            asset_class=AssetClass.EQUITY,
            sector="Emerging Markets",
            esg_score=58,
            risk_rating=5,
            expense_ratio=0.0068,
        ),
        Asset(
            ticker="TQQQ",
            name="ProShares UltraPro QQQ (3x Leveraged)",
            asset_class=AssetClass.EQUITY,
            sector="Technology",
            esg_score=75,
            risk_rating=5,
            expense_ratio=0.0086,
            is_leveraged=True,
            is_restricted_default=True,
        ),
        # Fixed Income (5)
        Asset(
            ticker="IEF",
            name="iShares 7-10 Year Treasury Bond ETF",
            asset_class=AssetClass.FIXED_INCOME,
            sector="Sovereign Bonds",
            esg_score=85,
            risk_rating=1,
            expense_ratio=0.0015,
        ),
        Asset(
            ticker="BND",
            name="Vanguard Total Bond Market ETF",
            asset_class=AssetClass.FIXED_INCOME,
            sector="Aggregate Bonds",
            esg_score=76,
            risk_rating=2,
            expense_ratio=0.0003,
        ),
        Asset(
            ticker="MUB",
            name="iShares National Muni Bond ETF",
            asset_class=AssetClass.FIXED_INCOME,
            sector="Municipal Bonds",
            esg_score=84,
            risk_rating=2,
            expense_ratio=0.0005,
        ),
        Asset(
            ticker="LQD",
            name="iShares iBoxx Investment Grade Corp Bond ETF",
            asset_class=AssetClass.FIXED_INCOME,
            sector="Corporate Bonds",
            esg_score=70,
            risk_rating=2,
            expense_ratio=0.0014,
        ),
        Asset(
            ticker="HYG",
            name="iShares iBoxx High Yield Corp Bond ETF",
            asset_class=AssetClass.FIXED_INCOME,
            sector="High Yield Credit",
            esg_score=48,
            risk_rating=4,
            expense_ratio=0.0049,
        ),
        # Commodities (2)
        Asset(
            ticker="GLD",
            name="SPDR Gold Shares",
            asset_class=AssetClass.COMMODITY,
            sector="Precious Metals",
            esg_score=62,
            risk_rating=3,
            expense_ratio=0.0040,
        ),
        Asset(
            ticker="DBC",
            name="Invesco DB Commodity Index Tracking Fund",
            asset_class=AssetClass.COMMODITY,
            sector="Energy & Metals",
            esg_score=32,
            risk_rating=4,
            expense_ratio=0.0085,
        ),
        # Alternatives (1)
        Asset(
            ticker="VNQ",
            name="Vanguard Real Estate ETF",
            asset_class=AssetClass.ALTERNATIVE,
            sector="Real Estate",
            esg_score=70,
            risk_rating=3,
            expense_ratio=0.0012,
        ),
        # Cash / Money Market (1)
        Asset(
            ticker="SGOV",
            name="iShares 0-3 Month Treasury Bond ETF",
            asset_class=AssetClass.CASH,
            sector="Cash Equivalents",
            esg_score=90,
            risk_rating=1,
            expense_ratio=0.0007,
        ),
    ]


# Baseline annualized return (mu) and volatility (sigma) plus starting price per ticker
_ASSET_PARAMS: dict[str, tuple[float, float, float]] = {
    "VTI": (0.095, 0.16, 240.0),
    "USMV": (0.080, 0.115, 82.0),
    "QQQ": (0.120, 0.21, 405.0),
    "XLV": (0.085, 0.14, 138.0),
    "XLE": (0.075, 0.23, 86.0),
    "ITA": (0.085, 0.18, 125.0),
    "TOBC": (0.065, 0.16, 54.0),
    "EEM": (0.090, 0.22, 41.0),
    "TQQQ": (0.180, 0.62, 52.0),
    "IEF": (0.042, 0.065, 95.0),
    "BND": (0.045, 0.055, 73.0),
    "MUB": (0.038, 0.048, 107.0),
    "LQD": (0.052, 0.078, 109.0),
    "HYG": (0.068, 0.11, 77.0),
    "GLD": (0.060, 0.145, 192.0),
    "DBC": (0.050, 0.175, 23.0),
    "VNQ": (0.075, 0.17, 87.0),
    "SGOV": (0.046, 0.005, 100.2),
}


def _build_correlation_matrix(assets: list[Asset]) -> np.ndarray:
    """Construct a realistic positive-definite correlation matrix across the 18 assets."""
    n = len(assets)
    corr = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            ai, aj = assets[i], assets[j]
            if ai.ticker == "SGOV" or aj.ticker == "SGOV":
                rho = 0.02
            elif {ai.ticker, aj.ticker} == {"QQQ", "TQQQ"}:
                rho = 0.94
            elif ai.asset_class == AssetClass.EQUITY and aj.asset_class == AssetClass.EQUITY:
                rho = 0.78 if ai.sector == aj.sector else 0.66
            elif ai.asset_class == AssetClass.FIXED_INCOME and aj.asset_class == AssetClass.FIXED_INCOME:
                if "HYG" in (ai.ticker, aj.ticker):
                    rho = 0.45
                else:
                    rho = 0.80
            elif {ai.asset_class, aj.asset_class} == {AssetClass.EQUITY, AssetClass.FIXED_INCOME}:
                if "HYG" in (ai.ticker, aj.ticker):
                    rho = 0.48
                elif "IEF" in (ai.ticker, aj.ticker):
                    rho = -0.18
                else:
                    rho = -0.05
            elif {ai.asset_class, aj.asset_class} == {AssetClass.EQUITY, AssetClass.ALTERNATIVE}:
                rho = 0.62
            elif {ai.asset_class, aj.asset_class} == {AssetClass.EQUITY, AssetClass.COMMODITY}:
                if "DBC" in (ai.ticker, aj.ticker) and "XLE" in (ai.ticker, aj.ticker):
                    rho = 0.68
                else:
                    rho = 0.12
            elif {ai.asset_class, aj.asset_class} == {AssetClass.FIXED_INCOME, AssetClass.COMMODITY}:
                rho = 0.08
            else:
                rho = 0.25
            corr[i, j] = rho
            corr[j, i] = rho

    # Ensure strict positive-definiteness via eigenvalue floor
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-4)
    spd = (eigvecs * eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(spd))
    spd = spd / np.outer(d, d)
    np.fill_diagonal(spd, 1.0)
    return spd


def _regime_schedule(num_days: int) -> list[MarketRegime]:
    """Build deterministic regime sequence scaled cleanly to num_days."""
    if num_days <= 0:
        return []
    schedule: list[MarketRegime] = []
    # Canonical 504-day breakpoints (fractional so shorter runs still hit stress regimes)
    for d in range(num_days):
        frac = d / max(num_days, 1)
        if frac < 0.278:  # Days 0..139 in 504d
            schedule.append(MarketRegime.BULL)
        elif frac < 0.357:  # Days 140..179 (~20% equity drawdown shock)
            schedule.append(MarketRegime.CRASH_SHOCK)
        elif frac < 0.500:  # Days 180..251
            schedule.append(MarketRegime.RECOVERY)
        elif frac < 0.675:  # Days 252..339
            schedule.append(MarketRegime.SIDEWAYS)
        elif frac < 0.794:  # Days 340..399 (Year-2 volatility spike)
            schedule.append(MarketRegime.HIGH_VOLATILITY)
        else:  # Days 400..503
            schedule.append(MarketRegime.BULL)
    return schedule


def _regime_adjustments(
    asset: Asset, base_mu: float, base_sigma: float, regime: MarketRegime
) -> tuple[float, float]:
    """Adjust annualized drift and volatility according to asset class and macro regime."""
    if asset.ticker == "SGOV":
        return base_mu, base_sigma

    if regime == MarketRegime.BULL:
        return base_mu * 1.25, base_sigma * 0.90
    if regime == MarketRegime.SIDEWAYS:
        return base_mu * 0.35, base_sigma * 0.95
    if regime == MarketRegime.RECOVERY:
        if asset.asset_class == AssetClass.EQUITY:
            return base_mu * 1.90, base_sigma * 1.15
        return base_mu * 1.10, base_sigma * 1.00
    if regime == MarketRegime.HIGH_VOLATILITY:
        if asset.asset_class == AssetClass.EQUITY:
            return 0.01, base_sigma * 1.85
        if asset.asset_class == AssetClass.FIXED_INCOME:
            return base_mu * 0.80, base_sigma * 1.35
        return base_mu * 0.50, base_sigma * 1.50
    # CRASH_SHOCK
    if asset.asset_class == AssetClass.EQUITY:
        shock_mu = -1.35 if not asset.is_leveraged else -3.60
        return shock_mu, base_sigma * 2.15
    if asset.ticker == "HYG":
        return -0.35, base_sigma * 1.90
    if asset.asset_class == AssetClass.FIXED_INCOME:
        # Flight-to-quality rally in Treasuries/Aggregate
        return 0.14, base_sigma * 1.25
    if asset.ticker == "GLD":
        return 0.18, base_sigma * 1.30
    if asset.asset_class == AssetClass.ALTERNATIVE:
        return -0.85, base_sigma * 1.85
    return -0.25, base_sigma * 1.50


class MarketGenerator:
    """Generates correlated multi-asset daily prices, returns, and rolling volatilities."""

    def __init__(self, num_days: int = 504, seed: int = 42, start_date: str = "2024-01-02") -> None:
        self.num_days = num_days
        self.seed = seed
        self.start_date = date.fromisoformat(start_date)
        self.assets: list[Asset] = build_asset_universe()
        self.ticker_to_asset: dict[str, Asset] = {a.ticker: a for a in self.assets}
        self.correlation_matrix: np.ndarray = _build_correlation_matrix(self.assets)
        self._cholesky: np.ndarray = np.linalg.cholesky(self.correlation_matrix)

    def generate(self) -> list[MarketSnapshot]:
        """Simulate `num_days` trading days and return ordered MarketSnapshot list."""
        rng = np.random.default_rng(self.seed)
        n_assets = len(self.assets)
        dt = 1.0 / 252.0
        sqrt_dt = np.sqrt(dt)

        regimes = _regime_schedule(self.num_days)
        prices = np.array([_ASSET_PARAMS[a.ticker][2] for a in self.assets], dtype=float)
        base_mus = np.array([_ASSET_PARAMS[a.ticker][0] for a in self.assets], dtype=float)
        base_sigmas = np.array([_ASSET_PARAMS[a.ticker][1] for a in self.assets], dtype=float)

        returns_history = np.zeros((self.num_days, n_assets), dtype=float)
        snapshots: list[MarketSnapshot] = []

        # Generate correlated standard normals upfront for speed
        z_all = rng.standard_normal((self.num_days, n_assets))
        corr_shocks = z_all @ self._cholesky.T

        trading_date = self.start_date
        for day_idx in range(self.num_days):
            regime = regimes[day_idx]
            mus = np.empty(n_assets, dtype=float)
            sigmas = np.empty(n_assets, dtype=float)
            for i, asset in enumerate(self.assets):
                mus[i], sigmas[i] = _regime_adjustments(asset, base_mus[i], base_sigmas[i], regime)

            if day_idx == 0:
                daily_rets = np.zeros(n_assets, dtype=float)
            else:
                log_rets = (mus - 0.5 * sigmas**2) * dt + sigmas * sqrt_dt * corr_shocks[day_idx]
                daily_rets = np.exp(log_rets) - 1.0
                prices = prices * (1.0 + daily_rets)

            returns_history[day_idx] = daily_rets

            # Compute annualized 20-day rolling volatility; blend with regime sigma on early days
            if day_idx < 5:
                rolling_vol = sigmas.copy()
            else:
                start = max(1, day_idx - 19)
                window = returns_history[start : day_idx + 1]
                emp_vol = np.std(window, axis=0, ddof=1) * np.sqrt(252.0)
                blend = min(1.0, (day_idx - 4) / 15.0)
                rolling_vol = blend * emp_vol + (1.0 - blend) * sigmas

            # Ensure strictly positive floor
            rolling_vol = np.maximum(rolling_vol, 0.002)

            while trading_date.weekday() >= 5:
                trading_date += timedelta(days=1)

            snapshots.append(
                MarketSnapshot(
                    day_index=day_idx,
                    date=trading_date.isoformat(),
                    regime=regime,
                    prices={self.assets[i].ticker: float(prices[i]) for i in range(n_assets)},
                    daily_returns={
                        self.assets[i].ticker: float(daily_rets[i]) for i in range(n_assets)
                    },
                    rolling_vol_20d={
                        self.assets[i].ticker: float(rolling_vol[i]) for i in range(n_assets)
                    },
                    risk_free_rate=0.045,
                )
            )
            trading_date += timedelta(days=1)

        return snapshots
