from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from option_pricing_module.contracts import OptionContract


FillSide = Literal["buy", "sell"]


def _validate_positive(value: float | int, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_non_negative(value: float | int, name: str) -> None:
    if value < 0:
        raise ValueError(f"{name} cannot be negative")


def _validate_side(side: str) -> None:
    if side not in {"buy", "sell"}:
        raise ValueError('side must be either "buy" or "sell"')


def _validate_type(type_expected: type, value: Any, name: str) -> None:
    if not isinstance(value, type_expected):
        raise TypeError(
            f"{name} must be {type_expected.__name__}, "
            f"got {type(value).__name__}"
        )


def _validate_fill_date(fill_date: date, exp_date: date) -> None:
    if fill_date > exp_date:
        raise ValueError("fill_date cannot be after the contract expiration date")


@dataclass(frozen=True)
class OptionFill:
    """
    Completed option trade.

    A fill is the result of executing an order. It knows the execution price,
    commission, cash impact, and signed position quantity.

    Quantity is always positive. Direction is determined by side.
    """

    contract: OptionContract
    side: FillSide
    quantity: int
    fill_price: float
    fill_date: date
    commission: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_type(OptionContract, self.contract, "contract")
        _validate_type(int, self.quantity, "quantity")
        _validate_type(date, self.fill_date, "fill_date")

        _validate_positive(self.quantity, "quantity")
        _validate_side(self.side)
        _validate_non_negative(self.fill_price, "fill_price")
        _validate_non_negative(self.commission, "commission")
        _validate_fill_date(self.fill_date, self.contract.exp_date)

    @property
    def symbol(self) -> str:
        return self.contract.symbol

    @property
    def contract_type(self) -> str:
        return self.contract.contract_type

    @property
    def strike(self) -> float:
        return self.contract.strike

    @property
    def exp_date(self) -> date:
        return self.contract.exp_date

    @property
    def multiplier(self) -> int:
        return self.contract.multiplier

    @property
    def contract_value(self) -> float:
        """
        Cash value of one option contract.

        Example:
            fill_price = 2.50
            multiplier = 100
            contract_value = 250.0
        """
        return self.fill_price * self.multiplier

    @property
    def gross_cash(self) -> float:
        """
        Cash amount before commission.

        This is always positive. Direction is handled by net_cash.
        """
        return self.quantity * self.contract_value

    @property
    def net_cash(self) -> float:
        """
        Cash impact of the fill.

        Buy:
            cash decreases by gross_cash plus commission.

        Sell:
            cash increases by gross_cash minus commission.
        """
        if self.side == "buy":
            return -self.gross_cash - self.commission

        return self.gross_cash - self.commission

    @property
    def signed_quantity(self) -> int:
        """
        Position quantity implied by the fill.

        Buy creates/increases a long position.
        Sell creates/increases a short position.
        """
        if self.side == "buy":
            return self.quantity

        return -self.quantity


def buy_fill(
    contract: OptionContract,
    quantity: int,
    fill_price: float,
    fill_date: date,
    commission: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> OptionFill:
    return OptionFill(
        contract=contract,
        side="buy",
        quantity=quantity,
        fill_price=fill_price,
        fill_date=fill_date,
        commission=commission,
        metadata={} if metadata is None else metadata,
    )


def sell_fill(
    contract: OptionContract,
    quantity: int,
    fill_price: float,
    fill_date: date,
    commission: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> OptionFill:
    return OptionFill(
        contract=contract,
        side="sell",
        quantity=quantity,
        fill_price=fill_price,
        fill_date=fill_date,
        commission=commission,
        metadata={} if metadata is None else metadata,
    )


__all__ = [
    "FillSide",
    "OptionFill",
    "buy_fill",
    "sell_fill",
]