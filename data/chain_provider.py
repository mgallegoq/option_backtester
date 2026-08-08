from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Sequence

import pandas as pd

from option_pricing_module.chain.generator import (
    generate_option_chain,
    generate_option_contracts,
)
from option_pricing_module.chain.volatility import VolatilitySurface
from option_pricing_module.contracts import OptionContract
from option_pricing_module.market import MarketInputs


def _validate_positive(value: float | int, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_non_empty_sequence(values: Sequence, name: str) -> None:
    if len(values) == 0:
        raise ValueError(f"{name} cannot be empty")


def _validate_contract_types(contract_types: Sequence[str]) -> tuple[str, ...]:
    _validate_non_empty_sequence(contract_types, "contract_types")

    normalized = tuple(contract_type.lower() for contract_type in contract_types)

    invalid = [
        contract_type
        for contract_type in normalized
        if contract_type not in {"call", "put"}
    ]

    if invalid:
        raise ValueError(f"Invalid contract types: {invalid}")

    return normalized


def _round_strike(strike: float, strike_rounding: float) -> float:
    _validate_positive(strike, "strike")
    _validate_positive(strike_rounding, "strike_rounding")

    return round(strike / strike_rounding) * strike_rounding


@dataclass(frozen=True)
class OptionChainGeneratorConfig:
    """
    Configuration for synthetic option-chain generation.

    Expiries are generated as calendar-day offsets from the market valuation
    date.

    Strikes are generated as spot-relative multiples. For example, if spot is
    100 and strike_multipliers contains 0.95, 1.00 and 1.05, the generated
    strikes are approximately 95, 100 and 105.
    """

    expiry_days: Sequence[int] = (30, 60, 90)
    strike_multipliers: Sequence[float] = (
        0.80,
        0.85,
        0.90,
        0.95,
        1.00,
        1.05,
        1.10,
        1.15,
        1.20,
    )
    contract_types: Sequence[str] = ("call", "put")
    multiplier: int = 100
    strike_rounding: float = 1.0
    slippage_bps: float = 20.0

    def __post_init__(self) -> None:
        _validate_non_empty_sequence(self.expiry_days, "expiry_days")
        _validate_non_empty_sequence(
            self.strike_multipliers,
            "strike_multipliers",
        )
        _validate_contract_types(self.contract_types)
        _validate_positive(self.multiplier, "multiplier")
        _validate_positive(self.strike_rounding, "strike_rounding")

        if self.slippage_bps < 0:
            raise ValueError("slippage_bps cannot be negative")

        for expiry_day in self.expiry_days:
            _validate_positive(expiry_day, "expiry_day")

        for strike_multiplier in self.strike_multipliers:
            _validate_positive(strike_multiplier, "strike_multiplier")


@dataclass(frozen=True)
class SyntheticOptionChainProvider:
    """
    Generate synthetic option chains from MarketInputs.

    This provider belongs to the backtester layer. It delegates contract
    construction and pricing to option_pricing_module.
    """

    volatility_model: VolatilitySurface
    config: OptionChainGeneratorConfig = OptionChainGeneratorConfig()

    def expiries_for_date(self, valuation_date: date) -> list[date]:
        """
        Generate option expiries from a valuation date.
        """
        return [
            valuation_date + timedelta(days=int(expiry_days))
            for expiry_days in self.config.expiry_days
        ]

    def strikes_for_spot(self, spot: float) -> list[float]:
        """
        Generate spot-relative strikes.

        Duplicate strikes caused by rounding are removed.
        """
        _validate_positive(spot, "spot")

        strikes = {
            _round_strike(
                strike=spot * strike_multiplier,
                strike_rounding=self.config.strike_rounding,
            )
            for strike_multiplier in self.config.strike_multipliers
        }

        return sorted(strikes)

    def contracts_for_market(
        self,
        market: MarketInputs,
    ) -> list[OptionContract]:
        """
        Generate the option contracts available for one market date.
        """
        expiries = self.expiries_for_date(
            valuation_date=market.valuation_date,
        )

        strikes = self.strikes_for_spot(
            spot=market.spot,
        )

        return generate_option_contracts(
            symbol=market.symbol,
            expiries=expiries,
            strikes=strikes,
            contract_types=list(self.config.contract_types),
            multiplier=self.config.multiplier,
        )

    def generate_chain(
        self,
        market: MarketInputs,
    ) -> pd.DataFrame:
        """
        Generate and price a full synthetic option chain for one market date.
        """
        contracts = self.contracts_for_market(market)

        return generate_option_chain(
            market=market,
            contracts=contracts,
            volatility_model=self.volatility_model,
            slippage_bps=self.config.slippage_bps,
        )


__all__ = [
    "OptionChainGeneratorConfig",
    "SyntheticOptionChainProvider",
]