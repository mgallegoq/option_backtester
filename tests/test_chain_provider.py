from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from option_backtester.data.chain_provider import (
    OptionChainGeneratorConfig,
    SyntheticOptionChainProvider,
)
from option_pricing_module.chain.volatility import (
    FlatVolatilitySurface,
    SyntheticVolatilitySurface,
)
from option_pricing_module.contracts import OptionContract
from option_pricing_module.market import MarketInputs


@pytest.fixture
def market() -> MarketInputs:
    return MarketInputs(
        symbol="SPY",
        valuation_date=date(2026, 1, 1),
        spot=100.0,
        volatility=0.20,
        rate=0.03,
        dividend_yield=0.015,
    )


@pytest.fixture
def config() -> OptionChainGeneratorConfig:
    return OptionChainGeneratorConfig(
        expiry_days=(30, 60),
        strike_multipliers=(0.95, 1.00, 1.05),
        contract_types=("call", "put"),
        multiplier=100,
        strike_rounding=1.0,
        slippage_bps=20.0,
    )


@pytest.fixture
def provider(config: OptionChainGeneratorConfig) -> SyntheticOptionChainProvider:
    return SyntheticOptionChainProvider(
        volatility_model=FlatVolatilitySurface(volatility=0.20),
        config=config,
    )


def test_config_accepts_valid_inputs() -> None:
    config = OptionChainGeneratorConfig(
        expiry_days=(30, 60, 90),
        strike_multipliers=(0.90, 1.00, 1.10),
        contract_types=("call", "put"),
        multiplier=100,
        strike_rounding=1.0,
        slippage_bps=20.0,
    )

    assert config.expiry_days == (30, 60, 90)
    assert config.strike_multipliers == (0.90, 1.00, 1.10)
    assert config.contract_types == ("call", "put")
    assert config.multiplier == 100
    assert config.strike_rounding == 1.0
    assert config.slippage_bps == 20.0


def test_config_rejects_empty_expiry_days() -> None:
    with pytest.raises(ValueError, match="expiry_days cannot be empty"):
        OptionChainGeneratorConfig(
            expiry_days=(),
            strike_multipliers=(1.0,),
        )


def test_config_rejects_empty_strike_multipliers() -> None:
    with pytest.raises(ValueError, match="strike_multipliers cannot be empty"):
        OptionChainGeneratorConfig(
            expiry_days=(30,),
            strike_multipliers=(),
        )


def test_config_rejects_invalid_contract_type() -> None:
    with pytest.raises(ValueError, match="Invalid contract types"):
        OptionChainGeneratorConfig(
            expiry_days=(30,),
            strike_multipliers=(1.0,),
            contract_types=("call", "invalid"),
        )


def test_config_rejects_non_positive_expiry_days() -> None:
    with pytest.raises(ValueError, match="expiry_day must be positive"):
        OptionChainGeneratorConfig(
            expiry_days=(0,),
            strike_multipliers=(1.0,),
        )


def test_config_rejects_non_positive_strike_multiplier() -> None:
    with pytest.raises(ValueError, match="strike_multiplier must be positive"):
        OptionChainGeneratorConfig(
            expiry_days=(30,),
            strike_multipliers=(0.0,),
        )


def test_config_rejects_non_positive_multiplier() -> None:
    with pytest.raises(ValueError, match="multiplier must be positive"):
        OptionChainGeneratorConfig(
            expiry_days=(30,),
            strike_multipliers=(1.0,),
            multiplier=0,
        )


def test_config_rejects_non_positive_strike_rounding() -> None:
    with pytest.raises(ValueError, match="strike_rounding must be positive"):
        OptionChainGeneratorConfig(
            expiry_days=(30,),
            strike_multipliers=(1.0,),
            strike_rounding=0.0,
        )


def test_config_rejects_negative_slippage_bps() -> None:
    with pytest.raises(ValueError, match="slippage_bps cannot be negative"):
        OptionChainGeneratorConfig(
            expiry_days=(30,),
            strike_multipliers=(1.0,),
            slippage_bps=-1.0,
        )


def test_expiries_for_date(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    expiries = provider.expiries_for_date(
        valuation_date=market.valuation_date,
    )

    assert expiries == [
        market.valuation_date + timedelta(days=30),
        market.valuation_date + timedelta(days=60),
    ]


def test_strikes_for_spot(
    provider: SyntheticOptionChainProvider,
) -> None:
    strikes = provider.strikes_for_spot(spot=100.0)

    assert strikes == [95.0, 100.0, 105.0]


def test_strikes_for_spot_removes_duplicates_after_rounding() -> None:
    config = OptionChainGeneratorConfig(
        expiry_days=(30,),
        strike_multipliers=(0.99, 1.00, 1.01),
        strike_rounding=5.0,
    )

    provider = SyntheticOptionChainProvider(
        volatility_model=FlatVolatilitySurface(volatility=0.20),
        config=config,
    )

    strikes = provider.strikes_for_spot(spot=100.0)

    assert strikes == [100.0]


def test_strikes_for_spot_rejects_non_positive_spot(
    provider: SyntheticOptionChainProvider,
) -> None:
    with pytest.raises(ValueError, match="spot must be positive"):
        provider.strikes_for_spot(spot=0.0)


def test_contracts_for_market_generates_expected_number_of_contracts(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    contracts = provider.contracts_for_market(market)

    expected_contracts = 2 * 3 * 2

    assert len(contracts) == expected_contracts
    assert all(isinstance(contract, OptionContract) for contract in contracts)


def test_contracts_for_market_have_expected_fields(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    contracts = provider.contracts_for_market(market)

    symbols = {contract.symbol for contract in contracts}
    contract_types = {contract.contract_type for contract in contracts}
    strikes = {contract.strike for contract in contracts}
    expiries = {contract.exp_date for contract in contracts}
    multipliers = {contract.multiplier for contract in contracts}

    assert symbols == {"SPY"}
    assert contract_types == {"call", "put"}
    assert strikes == {95.0, 100.0, 105.0}
    assert expiries == {
        date(2026, 1, 31),
        date(2026, 3, 2),
    }
    assert multipliers == {100}


def test_generate_chain_returns_dataframe(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    chain = provider.generate_chain(market)

    assert isinstance(chain, pd.DataFrame)


def test_generate_chain_has_expected_number_of_rows(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    chain = provider.generate_chain(market)

    expected_rows = 2 * 3 * 2

    assert len(chain) == expected_rows


def test_generate_chain_has_expected_columns(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    chain = provider.generate_chain(market)

    expected_columns = {
        "symbol",
        "valuation_date",
        "expiry_date",
        "days_to_expiry",
        "time_to_expiry",
        "contract_type",
        "strike",
        "spot",
        "moneyness",
        "moneyness_status",
        "volatility",
        "rate",
        "dividend_yield",
        "theoretical_price",
        "mid",
        "bid",
        "ask",
        "bid_ask_spread",
        "slippage_bps",
        "delta",
        "gamma",
        "vega",
        "theta",
        "rho",
    }

    assert expected_columns.issubset(set(chain.columns))


def test_generate_chain_uses_market_inputs(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    chain = provider.generate_chain(market)

    assert set(chain["symbol"]) == {"SPY"}
    assert set(chain["valuation_date"]) == {market.valuation_date}
    assert set(chain["spot"]) == {100.0}
    assert set(chain["rate"]) == {0.03}
    assert set(chain["dividend_yield"]) == {0.015}


def test_generate_chain_uses_flat_volatility_surface(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    chain = provider.generate_chain(market)

    assert set(chain["volatility"]) == {0.20}


def test_generate_chain_uses_configured_slippage_bps(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    chain = provider.generate_chain(market)

    assert set(chain["slippage_bps"]) == {20.0}


def test_generate_chain_has_valid_bid_mid_ask_relationship(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    chain = provider.generate_chain(market)

    assert (chain["bid"] <= chain["mid"]).all()
    assert (chain["mid"] <= chain["ask"]).all()
    assert (chain["bid_ask_spread"] >= 0).all()


def test_generate_chain_has_positive_prices(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    chain = provider.generate_chain(market)

    assert (chain["theoretical_price"] >= 0).all()
    assert (chain["mid"] >= 0).all()
    assert (chain["bid"] >= 0).all()
    assert (chain["ask"] >= 0).all()


def test_generate_chain_contains_both_calls_and_puts(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    chain = provider.generate_chain(market)

    assert set(chain["contract_type"]) == {"call", "put"}


def test_generate_chain_contains_expected_expiries(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    chain = provider.generate_chain(market)

    assert set(chain["expiry_date"]) == {
        market.valuation_date + timedelta(days=30),
        market.valuation_date + timedelta(days=60),
    }


def test_generate_chain_contains_expected_strikes(
    provider: SyntheticOptionChainProvider,
    market: MarketInputs,
) -> None:
    chain = provider.generate_chain(market)

    assert set(chain["strike"]) == {95.0, 100.0, 105.0}


def test_synthetic_volatility_surface_changes_chain_vols(
    config: OptionChainGeneratorConfig,
    market: MarketInputs,
) -> None:
    provider = SyntheticOptionChainProvider(
        volatility_model=SyntheticVolatilitySurface(
            base_volatility=0.20,
            term_slope=0.02,
            skew=-0.25,
            curvature=0.40,
        ),
        config=config,
    )

    chain = provider.generate_chain(market)

    assert chain["volatility"].nunique() > 1


def test_calls_and_puts_with_same_strike_and_expiry_have_same_volatility(
    config: OptionChainGeneratorConfig,
    market: MarketInputs,
) -> None:
    provider = SyntheticOptionChainProvider(
        volatility_model=SyntheticVolatilitySurface(
            base_volatility=0.20,
            term_slope=0.02,
            skew=-0.25,
            curvature=0.40,
        ),
        config=config,
    )

    chain = provider.generate_chain(market)

    grouped = chain.groupby(["expiry_date", "strike"])["volatility"].nunique()

    assert (grouped == 1).all()