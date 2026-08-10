from __future__ import annotations

from datetime import date

import pytest

from option_backtester.core.fills import buy_fill, sell_fill
from option_backtester.core.positions import OptionPosition
from option_pricing_module.contracts import OptionContract


@pytest.fixture
def call_contract() -> OptionContract:
    return OptionContract(
        symbol="SPY",
        contract_type="call",
        strike=100.0,
        exp_date=date(2026, 3, 20),
        multiplier=100,
    )


def test_closed_position_defaults_to_zero(call_contract: OptionContract) -> None:
    position = OptionPosition(contract=call_contract)

    assert position.quantity == 0
    assert position.average_price == 0.0
    assert position.realized_pnl == 0.0
    assert position.is_closed
    assert not position.is_long
    assert not position.is_short


def test_open_long_position_requires_positive_average_price(
    call_contract: OptionContract,
) -> None:
    with pytest.raises(ValueError, match="open positions must have positive"):
        OptionPosition(
            contract=call_contract,
            quantity=1,
            average_price=0.0,
        )


def test_open_short_position_requires_positive_average_price(
    call_contract: OptionContract,
) -> None:
    with pytest.raises(ValueError, match="open positions must have positive"):
        OptionPosition(
            contract=call_contract,
            quantity=-1,
            average_price=0.0,
        )


def test_closed_position_requires_zero_average_price(
    call_contract: OptionContract,
) -> None:
    with pytest.raises(ValueError, match="closed positions must have"):
        OptionPosition(
            contract=call_contract,
            quantity=0,
            average_price=2.0,
        )


def test_negative_average_price_is_rejected(
    call_contract: OptionContract,
) -> None:
    with pytest.raises(ValueError, match="average_price cannot be negative"):
        OptionPosition(
            contract=call_contract,
            quantity=0,
            average_price=-1.0,
        )


def test_apply_first_buy_fill_opens_long_position(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(contract=call_contract)

    fill = buy_fill(
        contract=call_contract,
        quantity=1,
        fill_price=2.0,
        fill_date=date(2026, 1, 1),
    )

    position.apply_fill(fill)

    assert position.quantity == 1
    assert position.average_price == 2.0
    assert position.realized_pnl == 0.0
    assert position.is_long
    assert not position.is_short
    assert not position.is_closed


def test_apply_first_sell_fill_opens_short_position(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(contract=call_contract)

    fill = sell_fill(
        contract=call_contract,
        quantity=1,
        fill_price=3.0,
        fill_date=date(2026, 1, 1),
    )

    position.apply_fill(fill)

    assert position.quantity == -1
    assert position.average_price == 3.0
    assert position.realized_pnl == 0.0
    assert position.is_short
    assert not position.is_long
    assert not position.is_closed


def test_increasing_long_position_updates_weighted_average_price(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(contract=call_contract)

    position.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    position.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=4.0,
            fill_date=date(2026, 1, 2),
        )
    )

    assert position.quantity == 2
    assert position.average_price == pytest.approx(3.0)
    assert position.realized_pnl == 0.0


def test_increasing_short_position_updates_weighted_average_price(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(contract=call_contract)

    position.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=2,
            fill_price=3.0,
            fill_date=date(2026, 1, 1),
        )
    )

    position.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=1,
            fill_price=6.0,
            fill_date=date(2026, 1, 2),
        )
    )

    assert position.quantity == -3
    assert position.average_price == pytest.approx(4.0)
    assert position.realized_pnl == 0.0


def test_partially_closing_long_position_realizes_pnl(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(contract=call_contract)

    position.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=2,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    position.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=1,
            fill_price=5.0,
            fill_date=date(2026, 1, 2),
        )
    )

    assert position.quantity == 1
    assert position.average_price == 2.0
    assert position.realized_pnl == pytest.approx(300.0)


def test_fully_closing_long_position_resets_average_price(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(contract=call_contract)

    position.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    position.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=1,
            fill_price=5.0,
            fill_date=date(2026, 1, 2),
        )
    )

    assert position.quantity == 0
    assert position.average_price == 0.0
    assert position.realized_pnl == pytest.approx(300.0)
    assert position.is_closed


def test_flipping_long_position_to_short_realizes_closed_part(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(contract=call_contract)

    position.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    position.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=3,
            fill_price=5.0,
            fill_date=date(2026, 1, 2),
        )
    )

    assert position.quantity == -2
    assert position.average_price == 5.0
    assert position.realized_pnl == pytest.approx(300.0)
    assert position.is_short


def test_partially_closing_short_position_realizes_pnl(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(contract=call_contract)

    position.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=2,
            fill_price=3.0,
            fill_date=date(2026, 1, 1),
        )
    )

    position.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=1.0,
            fill_date=date(2026, 1, 2),
        )
    )

    assert position.quantity == -1
    assert position.average_price == 3.0
    assert position.realized_pnl == pytest.approx(200.0)


def test_fully_closing_short_position_resets_average_price(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(contract=call_contract)

    position.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=1,
            fill_price=3.0,
            fill_date=date(2026, 1, 1),
        )
    )

    position.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=1.0,
            fill_date=date(2026, 1, 2),
        )
    )

    assert position.quantity == 0
    assert position.average_price == 0.0
    assert position.realized_pnl == pytest.approx(200.0)
    assert position.is_closed


def test_flipping_short_position_to_long_realizes_closed_part(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(contract=call_contract)

    position.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=1,
            fill_price=3.0,
            fill_date=date(2026, 1, 1),
        )
    )

    position.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=3,
            fill_price=1.0,
            fill_date=date(2026, 1, 2),
        )
    )

    assert position.quantity == 2
    assert position.average_price == 1.0
    assert position.realized_pnl == pytest.approx(200.0)
    assert position.is_long


def test_market_value_for_long_position(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(
        contract=call_contract,
        quantity=2,
        average_price=2.0,
    )

    assert position.market_value(mid_price=3.0) == pytest.approx(600.0)


def test_market_value_for_short_position(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(
        contract=call_contract,
        quantity=-2,
        average_price=3.0,
    )

    assert position.market_value(mid_price=2.0) == pytest.approx(-400.0)


def test_unrealized_pnl_for_long_position(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(
        contract=call_contract,
        quantity=2,
        average_price=2.0,
    )

    assert position.unrealized_pnl(mid_price=3.0) == pytest.approx(200.0)


def test_unrealized_pnl_for_short_position(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(
        contract=call_contract,
        quantity=-2,
        average_price=3.0,
    )

    assert position.unrealized_pnl(mid_price=2.0) == pytest.approx(200.0)


def test_unrealized_pnl_for_closed_position_is_zero(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(contract=call_contract)

    assert position.unrealized_pnl(mid_price=5.0) == 0.0


def test_total_pnl_is_realized_plus_unrealized(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(contract=call_contract)

    position.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=2,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    position.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=1,
            fill_price=5.0,
            fill_date=date(2026, 1, 2),
        )
    )

    assert position.realized_pnl == pytest.approx(300.0)
    assert position.unrealized_pnl(mid_price=4.0) == pytest.approx(200.0)
    assert position.total_pnl(mid_price=4.0) == pytest.approx(500.0)


def test_rejects_fill_for_different_contract(
    call_contract: OptionContract,
) -> None:
    other_contract = OptionContract(
        symbol="SPY",
        contract_type="call",
        strike=105.0,
        exp_date=date(2026, 3, 20),
        multiplier=100,
    )

    position = OptionPosition(contract=call_contract)

    fill = buy_fill(
        contract=other_contract,
        quantity=1,
        fill_price=2.0,
        fill_date=date(2026, 1, 1),
    )

    with pytest.raises(ValueError, match="fill contract does not match"):
        position.apply_fill(fill)


def test_rejects_negative_mid_price_for_market_value(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(
        contract=call_contract,
        quantity=1,
        average_price=2.0,
    )

    with pytest.raises(ValueError, match="mid_price cannot be negative"):
        position.market_value(mid_price=-1.0)


def test_rejects_negative_mid_price_for_unrealized_pnl(
    call_contract: OptionContract,
) -> None:
    position = OptionPosition(
        contract=call_contract,
        quantity=1,
        average_price=2.0,
    )

    with pytest.raises(ValueError, match="mid_price cannot be negative"):
        position.unrealized_pnl(mid_price=-1.0)