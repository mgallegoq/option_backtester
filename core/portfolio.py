from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from option_pricing_module.contracts import OptionContract

from .fills import OptionFill
from .positions import OptionPosition


ContractKey = tuple[str, str, float, date, int]


def _validate_non_negative(value: float | int, name: str) -> None:
    if value < 0:
        raise ValueError(f"{name} cannot be negative")


def _validate_type(type_expected: type, value: Any, name: str) -> None:
    if not isinstance(value, type_expected):
        raise TypeError(
            f"{name} must be {type_expected.__name__}, "
            f"got {type(value).__name__}"
        )


def _validate_option_chain_columns(option_chain: pd.DataFrame) -> None:
    required_columns = {
        "symbol",
        "expiry_date",
        "strike",
        "contract_type",
        "mid",
    }

    missing_columns = required_columns - set(option_chain.columns)

    if missing_columns:
        raise ValueError(
            f"option_chain is missing required columns: {sorted(missing_columns)}"
        )


def option_contract_key(option_contract: OptionContract) -> ContractKey:
    """
    Unique key identifying an option contract in the portfolio.
    """
    return (
        option_contract.symbol,
        option_contract.contract_type,
        float(option_contract.strike),
        option_contract.exp_date,
        int(option_contract.multiplier),
    )


def intrinsic_value(
    option_contract: OptionContract,
    spot: float,
) -> float:
    """
    Intrinsic value per share at expiration.
    """
    _validate_type(OptionContract, option_contract, "option_contract")
    _validate_non_negative(spot, "spot")

    if option_contract.contract_type == "call":
        return max(spot - option_contract.strike, 0.0)

    if option_contract.contract_type == "put":
        return max(option_contract.strike - spot, 0.0)

    raise ValueError(f"Unknown contract_type {option_contract.contract_type!r}")


@dataclass
class OptionPortfolio:
    """
    Portfolio containing cash and option positions.

    The portfolio does not create orders and does not execute trades. It only
    consumes fills produced by the broker and marks positions to market using
    option-chain data.
    """

    initial_cash: float
    cash: float | None = None
    positions: dict[ContractKey, OptionPosition] = field(default_factory=dict)
    realized_pnl: float = 0.0

    def __post_init__(self) -> None:
        _validate_non_negative(self.initial_cash, "initial_cash")
        _validate_non_negative(self.realized_pnl, "realized_pnl")

        if self.cash is None:
            self.cash = float(self.initial_cash)
        else:
            _validate_non_negative(self.cash, "cash")

    def apply_fill(self, fill: OptionFill) -> None:
        """
        Apply an executed fill to the portfolio.

        This updates:

        1. The relevant option position.
        2. Portfolio cash.
        3. Portfolio realized PnL.
        """
        _validate_type(OptionFill, fill, "fill")

        key = option_contract_key(fill.contract)

        if key not in self.positions:
            self.positions[key] = OptionPosition(
                contract=fill.contract,
            )

        position = self.positions[key]

        realized_before = position.realized_pnl

        position.apply_fill(fill)

        realized_after = position.realized_pnl
        realized_delta = realized_after - realized_before

        self.realized_pnl += realized_delta
        self.cash += fill.net_cash

        if position.is_closed:
            del self.positions[key]

    def get_option_market(
        self,
        option_contract: OptionContract,
        option_chain: pd.DataFrame,
    ) -> pd.Series:
        """
        Return the option-chain row matching a portfolio contract.
        """
        _validate_type(OptionContract, option_contract, "option_contract")
        _validate_type(pd.DataFrame, option_chain, "option_chain")
        _validate_option_chain_columns(option_chain)

        mask = (
            (option_chain["symbol"] == option_contract.symbol)
            & (option_chain["expiry_date"] == option_contract.exp_date)
            & np.isclose(
                option_chain["strike"].astype(float),
                float(option_contract.strike),
            )
            & (option_chain["contract_type"] == option_contract.contract_type)
        )

        matching_options = option_chain[mask]

        if matching_options.empty:
            raise ValueError("Option contract not found in option chain")

        if len(matching_options) > 1:
            raise ValueError("Multiple matching option contracts found")

        return matching_options.iloc[0]

    def get_option_mid_price(
        self,
        option_contract: OptionContract,
        option_chain: pd.DataFrame,
    ) -> float:
        """
        Get the mid price used for mark-to-market valuation.
        """
        option_market = self.get_option_market(
            option_contract=option_contract,
            option_chain=option_chain,
        )

        return float(option_market["mid"])

    def position_market_values(
        self,
        option_chain: pd.DataFrame,
    ) -> dict[ContractKey, float]:
        """
        Market value of each open option position.

        Returns
        -------
        dict[ContractKey, float]
            Dictionary with the same keys as self.positions.
        """
        values: dict[ContractKey, float] = {}

        for key, position in self.positions.items():
            mid_price = self.get_option_mid_price(
                option_contract=position.contract,
                option_chain=option_chain,
            )

            values[key] = float(
                position.market_value(
                    mid_price=mid_price,
                )
            )

        return values

    def market_value(
        self,
        option_chain: pd.DataFrame,
    ) -> float:
        """
        Total market value of all open option positions.

        This does not include cash.
        """
        return float(
            sum(
                self.position_market_values(
                    option_chain=option_chain,
                ).values()
            )
        )

    def position_unrealized_pnls(
        self,
        option_chain: pd.DataFrame,
    ) -> dict[ContractKey, float]:
        """
        Unrealized PnL of each open option position.

        Returns
        -------
        dict[ContractKey, float]
            Dictionary with the same keys as self.positions.
        """
        pnls: dict[ContractKey, float] = {}

        for key, position in self.positions.items():
            mid_price = self.get_option_mid_price(
                option_contract=position.contract,
                option_chain=option_chain,
            )

            pnls[key] = float(
                position.unrealized_pnl(
                    mid_price=mid_price,
                )
            )

        return pnls

    def unrealized_pnl(
        self,
        option_chain: pd.DataFrame,
    ) -> float:
        """
        Total unrealized PnL across all open option positions.
        """
        return float(
            sum(
                self.position_unrealized_pnls(
                    option_chain=option_chain,
                ).values()
            )
        )

    def total_pnl(
        self,
        option_chain: pd.DataFrame,
    ) -> float:
        """
        Realized plus unrealized PnL.
        """
        return float(
            self.realized_pnl
            + self.unrealized_pnl(option_chain=option_chain)
        )

    def equity(
        self,
        option_chain: pd.DataFrame,
    ) -> float:
        """
        Total portfolio equity.

        equity = cash + market value of open positions
        """
        return float(
            self.cash
            + self.market_value(option_chain=option_chain)
        )

    def settle_expired_positions(
        self,
        current_date: date,
        spot: float,
    ) -> list[ContractKey]:
        """
        Cash-settle expired option positions.

        Expiration cash flow:

            quantity * intrinsic_value * multiplier

        This works for both long and short positions because quantity is
        signed.
        """
        _validate_type(date, current_date, "current_date")
        _validate_non_negative(spot, "spot")

        settled_keys: list[ContractKey] = []

        for key, position in list(self.positions.items()):
            contract = position.contract

            if current_date < contract.exp_date:
                continue

            payoff = intrinsic_value(
                option_contract=contract,
                spot=spot,
            )

            cash_flow = (
                position.quantity
                * payoff
                * contract.multiplier
            )

            expiration_pnl = (
                position.quantity
                * (payoff - position.average_price)
                * contract.multiplier
            )

            self.cash += cash_flow
            self.realized_pnl += expiration_pnl

            del self.positions[key]
            settled_keys.append(key)

        return settled_keys


__all__ = [
    "ContractKey",
    "OptionPortfolio",
    "option_contract_key",
    "intrinsic_value",
]