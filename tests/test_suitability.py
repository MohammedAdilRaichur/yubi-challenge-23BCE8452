"""Unit tests for SuitabilityAgent universe filtering, IPS drift, concentration, and liquidity."""

from __future__ import annotations

from apms.agents.market_agent import MarketAgent
from apms.agents.suitability_agent import SuitabilityAgent
from apms.models.client import ClientProfile, IPSConstraints, RiskTier
from apms.models.market import Asset, AssetClass, MarketSnapshot
from apms.models.portfolio import PortfolioState, Position
from apms.simulation.client_generator import ClientGenerator


def test_eligible_universe_filters_across_all_risk_tiers(assets: list[Asset]) -> None:
    agent = SuitabilityAgent(assets=assets)
    clients = ClientGenerator(num_accounts=5, num_days=100, seed=7).generate()

    for client in clients:
        eligible = agent.filter_eligible_universe(client)
        tickers = {a.ticker for a in eligible}
        # Leveraged TQQQ is always excluded regardless of tier
        assert "TQQQ" not in tickers
        for asset in eligible:
            assert asset.risk_rating <= client.ips.max_asset_risk_rating
            assert asset.sector not in client.ips.excluded_sectors
            assert asset.esg_score >= client.ips.min_esg_score
            assert not asset.is_leveraged

        if client.risk_tier == RiskTier.CONSERVATIVE:
            assert "EEM" not in tickers
            assert "QQQ" not in tickers
            assert "IEF" in tickers


def test_esg_and_sector_exclusions_filter_sin_and_energy_assets(assets: list[Asset]) -> None:
    agent = SuitabilityAgent(assets=assets)
    strict_esg_client = ClientProfile(
        client_id="CLT-ESG",
        name="ESG Mandate",
        risk_tier=RiskTier.GROWTH,
        initial_capital=250_000.0,
        investment_horizon_years=15,
        tax_bracket=0.24,
        ips=IPSConstraints(
            target_weights={AssetClass.EQUITY: 0.70, AssetClass.FIXED_INCOME: 0.25, AssetClass.CASH: 0.05},
            drift_tolerance=0.05,
            max_single_asset_weight=0.25,
            min_cash_ratio=0.03,
            max_portfolio_volatility=0.20,
            max_asset_risk_rating=5,
            excluded_sectors=["Energy", "Defense", "Tobacco"],
            min_esg_score=65,
        ),
    )

    eligible_tickers = {a.ticker for a in agent.filter_eligible_universe(strict_esg_client)}
    for banned in ("XLE", "ITA", "TOBC", "DBC", "HYG", "EEM", "GLD", "TQQQ"):
        assert banned not in eligible_tickers
    for allowed in ("VTI", "QQQ", "XLV", "IEF", "BND", "SGOV"):
        assert allowed in eligible_tickers


def test_suitability_detects_concentration_and_upcoming_withdrawal(
    assets: list[Asset],
    market_agent: MarketAgent,
    sample_snapshot: MarketSnapshot,
    balanced_client: ClientProfile,
) -> None:
    agent = SuitabilityAgent(assets=assets)
    intel = market_agent.process(sample_snapshot)

    client_with_withdrawal = balanced_client.model_copy(
        update={"liquidity_event_days": [(sample_snapshot.day_index + 2, -25_000.0)]}
    )
    # Overweight VTI at 40% (> 25% cap) and low cash ($5k) ahead of $25k withdrawal
    pf = PortfolioState(
        client_id=client_with_withdrawal.client_id,
        cash=5_000.0,
        positions={
            "VTI": Position(ticker="VTI", quantity=400.0, avg_cost=90.0, market_value=40_000.0),
            "BND": Position(ticker="BND", quantity=550.0, avg_cost=100.0, market_value=55_000.0),
        },
    )

    report = agent.process(client_with_withdrawal, pf, intel)
    assert report.needs_rebalance is True
    assert "VTI" in report.overweight_tickers
    assert "CONCENTRATION_BREACH" in report.triggers
    assert "LIQUIDITY_NEED" in report.triggers
    assert report.cash_to_raise > 20_000.0
