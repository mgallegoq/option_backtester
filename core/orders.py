from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from option_pricing_module.contracts import OptionContract


OrderSide = Literal["buy", "sell"]


def _validate_positive(value: float | int, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_side(side: str) -> None:
    if side not in {"buy", "sell"}:
        raise ValueError('side must be either "buy" or "sell"')


def _validate_type(type_expected: type, value: Any, name: str) -> None:
    if not isinstance(value, type_expected):
        raise TypeError(
            f"{name} must be {type_expected.__name__}, got {type(value).__name__}"
        )


def _validate_order_date(order_date: date, exp_date: date) -> None:
    if order_date >= exp_date:
        raise ValueError("order_date must be before the contract expiration date")


@dataclass(frozen=True)
class OptionOrder:
    """
    Desired option trade created by a strategy.

    This object represents intent to trade. It does not know the execution
    price, bid/ask spread, commission, cash impact, or resulting position.
    Those are handled later by the broker, fills, and portfolio layers.
    """

    contract: OptionContract
    side: OrderSide
    quantity: int
    order_date: date
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_type(OptionContract, self.contract, "contract")
        _validate_type(int, self.quantity, "quantity")
        _validate_type(date, self.order_date, "order_date")

        _validate_positive(self.quantity, "quantity")
        _validate_side(self.side)
        _validate_order_date(self.order_date, self.contract.exp_date)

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


def buy_order(
    contract: OptionContract,
    quantity: int,
    order_date: date,
    metadata: dict[str, Any] | None = None,
) -> OptionOrder:
    return OptionOrder(
        contract=contract,
        side="buy",
        quantity=quantity,
        order_date=order_date,
        metadata={} if metadata is None else metadata,
    )


def sell_order(
    contract: OptionContract,
    quantity: int,
    order_date: date,
    metadata: dict[str, Any] | None = None,
) -> OptionOrder:
    return OptionOrder(
        contract=contract,
        side="sell",
        quantity=quantity,
        order_date=order_date,
        metadata={} if metadata is None else metadata,
    )


__all__ = [
    "OrderSide",
    "OptionOrder",
    "buy_order",
    "sell_order",
]