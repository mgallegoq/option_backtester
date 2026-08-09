from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from option_pricing_module.contracts import OptionContract

from .fills import OptionFill


def _validate_non_negative(value: float | int, name: str) -> None:
    if value < 0:
        raise ValueError(f"{name} cannot be negative")


def _validate_type(type_expected: type, value: Any, name: str) -> None:
    if not isinstance(value, type_expected):
        raise TypeError(
            f"{name} must be {type_expected.__name__}, "
            f"got {type(value).__name__}"
        )


def _validate_option_contract(option_contract: OptionContract) -> None:
    _validate_type(OptionContract, option_contract, "option_contract")

    if option_contract.strike <= 0:
        raise ValueError("contract strike must be positive")

    if option_contract.multiplier <= 0:
        raise ValueError("contract multiplier must be positive")


def _same_sign(a: int, b: int) -> bool:
    return (a > 0 and b > 0) or (a < 0 and b < 0)


@dataclass
class OptionPosition:
    """
    Open or closed position in one option contract.

    Quantity convention
    -------------------
    quantity > 0:
        Long position.

    quantity < 0:
        Short position.

    quantity == 0:
        Closed position.

    average_price is the average option premium per share.
    realized_pnl is expressed in cash units and includes the contract multiplier.
    """

    contract: OptionContract
    quantity: int = 0
    average_price: float = 0.0
    realized_pnl: float = 0.0

    def __post_init__(self) -> None:
        _validate_option_contract(self.contract)
        _validate_type(int, self.quantity, "quantity")
        _validate_non_negative(self.average_price, "average_price")

        if self.quantity == 0 and self.average_price != 0:
            raise ValueError("closed positions must have average_price equal to zero")

        if self.quantity != 0 and self.average_price <= 0:
            raise ValueError("open positions must have positive average_price")

    @property
    def multiplier(self) -> int:
        return self.contract.multiplier

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def is_short(self) -> bool:
        return self.quantity < 0

    @property
    def is_closed(self) -> bool:
        return self.quantity == 0

    def apply_fill(self, fill: OptionFill) -> None:
        """
        Update the position using an executed option fill.

        This handles:

        1. Opening a new long/short position.
        2. Adding to an existing long/short position.
        3. Reducing an existing position.
        4. Fully closing a position.
        5. Flipping from long to short or short to long.
        """
        _validate_type(OptionFill, fill, "fill")

        if fill.contract != self.contract:
            raise ValueError("fill contract does not match position contract")

        fill_quantity = fill.signed_quantity

        if self.quantity == 0:
            self.quantity = fill_quantity
            self.average_price = fill.fill_price
            return

        if _same_sign(self.quantity, fill_quantity):
            self._increase_position(fill)
            return

        self._reduce_or_flip_position(fill)

    def _increase_position(self, fill: OptionFill) -> None:
        """
        Increase an existing long or short position.

        The average price is recomputed using absolute contract quantities.
        """
        current_abs_quantity = abs(self.quantity)
        fill_abs_quantity = abs(fill.signed_quantity)

        new_abs_quantity = current_abs_quantity + fill_abs_quantity

        self.average_price = (
            self.average_price * current_abs_quantity
            + fill.fill_price * fill_abs_quantity
        ) / new_abs_quantity

        self.quantity += fill.signed_quantity

    def _reduce_or_flip_position(self, fill: OptionFill) -> None:
        """
        Reduce, close, or flip an existing position.
        """
        current_quantity = self.quantity
        fill_quantity = fill.signed_quantity

        closing_quantity = min(
            abs(current_quantity),
            abs(fill_quantity),
        )

        if current_quantity > 0:
            # Closing a long by selling.
            self.realized_pnl += (
                closing_quantity
                * (fill.fill_price - self.average_price)
                * self.multiplier
            )
        else:
            # Closing a short by buying.
            self.realized_pnl += (
                closing_quantity
                * (self.average_price - fill.fill_price)
                * self.multiplier
            )

        new_quantity = current_quantity + fill_quantity

        if new_quantity == 0:
            self.quantity = 0
            self.average_price = 0.0
            return

        if _same_sign(current_quantity, new_quantity):
            # Partial close. Keep the original average price.
            self.quantity = new_quantity
            return

        # Position flipped direction. The leftover contracts form a new
        # position at the fill price.
        self.quantity = new_quantity
        self.average_price = fill.fill_price

    def market_value(self, mid_price: float) -> float:
        """
        Mark the position to market using the current option mid price.
        """
        _validate_non_negative(mid_price, "mid_price")

        return self.quantity * mid_price * self.multiplier

    def unrealized_pnl(self, mid_price: float) -> float:
        """
        Compute unrealized PnL at the current option mid price.
        """
        _validate_non_negative(mid_price, "mid_price")

        if self.quantity == 0:
            return 0.0

        return self.quantity * (mid_price - self.average_price) * self.multiplier

    def total_pnl(self, mid_price: float) -> float:
        """
        Realized plus unrealized PnL.
        """
        return self.realized_pnl + self.unrealized_pnl(mid_price)


__all__ = [
    "OptionPosition",
]