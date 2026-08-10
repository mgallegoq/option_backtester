from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from option_backtester.core.fills import buy_fill, sell_fill
from option_backtester.core.portfolio import (
    OptionPortfolio,
    intrinsic_value,
    option_contract_key,
)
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


@pytest.fixture
def put_contract() -> OptionContract:
    return OptionContract(
        symbol="SPY",
        contract_type="put",
        strike=95.0,
        exp_date=date(2026, 3, 20),
        multiplier=100,
    )


@pytest.fixture
def option_chain(
    call_contract: OptionContract,
    put_contract: OptionContract,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": call_contract.symbol,
                "expiry_date": call_contract.exp_date,
                "strike": call_contract.strike,
                "contract_type": call_contract.contract_type,
                "mid": 3.0,
                "bid": 2.95,
                "ask": 3.05,
            },
            {
                "symbol": put_contract.symbol,
                "expiry_date": put_contract.exp_date,
                "strike": put_contract.strike,
                "contract_type": put_contract.contract_type,
                "mid": 1.5,
                "bid": 1.45,
                "ask": 1.55,
            },
        ]
    )


def test_portfolio_initializes_cash_from_initial_cash() -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    assert portfolio.initial_cash == 10_000.0
    assert portfolio.cash == 10_000.0
    assert portfolio.positions == {}
    assert portfolio.realized_pnl == 0.0


def test_portfolio_accepts_custom_cash() -> None:
    portfolio = OptionPortfolio(
        initial_cash=10_000.0,
        cash=9_500.0,
    )

    assert portfolio.initial_cash == 10_000.0
    assert portfolio.cash == 9_500.0


def test_portfolio_rejects_negative_initial_cash() -> None:
    with pytest.raises(ValueError, match="initial_cash cannot be negative"):
        OptionPortfolio(initial_cash=-1.0)


def test_portfolio_rejects_negative_cash() -> None:
    with pytest.raises(ValueError, match="cash cannot be negative"):
        OptionPortfolio(
            initial_cash=10_000.0,
            cash=-1.0,
        )


def test_portfolio_rejects_negative_initial_realized_pnl() -> None:
    with pytest.raises(ValueError, match="realized_pnl cannot be negative"):
        OptionPortfolio(
            initial_cash=10_000.0,
            realized_pnl=-1.0,
        )


def test_option_contract_key(call_contract: OptionContract) -> None:
    key = option_contract_key(call_contract)

    assert key == (
        "SPY",
        "call",
        100.0,
        date(2026, 3, 20),
        100,
    )


def test_intrinsic_value_for_call(call_contract: OptionContract) -> None:
    assert intrinsic_value(call_contract, spot=110.0) == 10.0
    assert intrinsic_value(call_contract, spot=90.0) == 0.0


def test_intrinsic_value_for_put(put_contract: OptionContract) -> None:
    assert intrinsic_value(put_contract, spot=90.0) == 5.0
    assert intrinsic_value(put_contract, spot=100.0) == 0.0


def test_intrinsic_value_rejects_negative_spot(
    call_contract: OptionContract,
) -> None:
    with pytest.raises(ValueError, match="spot cannot be negative"):
        intrinsic_value(call_contract, spot=-1.0)


def test_apply_buy_fill_creates_long_position_and_reduces_cash(
    call_contract: OptionContract,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    fill = buy_fill(
        contract=call_contract,
        quantity=2,
        fill_price=2.0,
        fill_date=date(2026, 1, 1),
        commission=1.0,
    )

    portfolio.apply_fill(fill)

    key = option_contract_key(call_contract)

    assert key in portfolio.positions
    assert portfolio.positions[key].quantity == 2
    assert portfolio.positions[key].average_price == 2.0
    assert portfolio.cash == pytest.approx(9_599.0)
    assert portfolio.realized_pnl == 0.0


def test_apply_sell_fill_creates_short_position_and_increases_cash(
    call_contract: OptionContract,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    fill = sell_fill(
        contract=call_contract,
        quantity=1,
        fill_price=3.0,
        fill_date=date(2026, 1, 1),
        commission=1.0,
    )

    portfolio.apply_fill(fill)

    key = option_contract_key(call_contract)

    assert key in portfolio.positions
    assert portfolio.positions[key].quantity == -1
    assert portfolio.positions[key].average_price == 3.0
    assert portfolio.cash == pytest.approx(10_299.0)
    assert portfolio.realized_pnl == 0.0


def test_apply_fill_removes_fully_closed_long_position_and_keeps_realized_pnl(
    call_contract: OptionContract,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    portfolio.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=1,
            fill_price=5.0,
            fill_date=date(2026, 1, 2),
        )
    )

    key = option_contract_key(call_contract)

    assert key not in portfolio.positions
    assert portfolio.realized_pnl == pytest.approx(300.0)
    assert portfolio.cash == pytest.approx(10_300.0)


def test_apply_fill_removes_fully_closed_short_position_and_keeps_realized_pnl(
    call_contract: OptionContract,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=1,
            fill_price=3.0,
            fill_date=date(2026, 1, 1),
        )
    )

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=1.0,
            fill_date=date(2026, 1, 2),
        )
    )

    key = option_contract_key(call_contract)

    assert key not in portfolio.positions
    assert portfolio.realized_pnl == pytest.approx(200.0)
    assert portfolio.cash == pytest.approx(10_200.0)


def test_apply_fill_preserves_partially_closed_position(
    call_contract: OptionContract,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=2,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    portfolio.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=1,
            fill_price=5.0,
            fill_date=date(2026, 1, 2),
        )
    )

    key = option_contract_key(call_contract)

    assert key in portfolio.positions
    assert portfolio.positions[key].quantity == 1
    assert portfolio.positions[key].average_price == 2.0
    assert portfolio.realized_pnl == pytest.approx(300.0)
    assert portfolio.cash == pytest.approx(10_100.0)


def test_get_option_market_returns_matching_row(
    call_contract: OptionContract,
    option_chain: pd.DataFrame,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    row = portfolio.get_option_market(
        option_contract=call_contract,
        option_chain=option_chain,
    )

    assert row["symbol"] == "SPY"
    assert row["contract_type"] == "call"
    assert row["strike"] == 100.0
    assert row["mid"] == 3.0


def test_get_option_market_uses_isclose_for_strike(
    call_contract: OptionContract,
    option_chain: pd.DataFrame,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    modified_contract = OptionContract(
        symbol=call_contract.symbol,
        contract_type=call_contract.contract_type,
        strike=100.0000000001,
        exp_date=call_contract.exp_date,
        multiplier=call_contract.multiplier,
    )

    row = portfolio.get_option_market(
        option_contract=modified_contract,
        option_chain=option_chain,
    )

    assert row["mid"] == 3.0


def test_get_option_market_rejects_missing_contract(
    call_contract: OptionContract,
    option_chain: pd.DataFrame,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    missing_contract = OptionContract(
        symbol="SPY",
        contract_type="call",
        strike=120.0,
        exp_date=call_contract.exp_date,
        multiplier=100,
    )

    with pytest.raises(ValueError, match="Option contract not found"):
        portfolio.get_option_market(
            option_contract=missing_contract,
            option_chain=option_chain,
        )


def test_get_option_market_rejects_duplicate_contract(
    call_contract: OptionContract,
    option_chain: pd.DataFrame,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    duplicated_chain = pd.concat(
        [option_chain, option_chain.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Multiple matching option contracts"):
        portfolio.get_option_market(
            option_contract=call_contract,
            option_chain=duplicated_chain,
        )


def test_get_option_market_rejects_missing_required_columns(
    call_contract: OptionContract,
    option_chain: pd.DataFrame,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    invalid_chain = option_chain.drop(columns=["mid"])

    with pytest.raises(ValueError, match="option_chain is missing required columns"):
        portfolio.get_option_market(
            option_contract=call_contract,
            option_chain=invalid_chain,
        )


def test_get_option_mid_price(
    call_contract: OptionContract,
    option_chain: pd.DataFrame,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    mid_price = portfolio.get_option_mid_price(
        option_contract=call_contract,
        option_chain=option_chain,
    )

    assert mid_price == 3.0


def test_position_market_values_returns_dict_with_position_keys(
    call_contract: OptionContract,
    put_contract: OptionContract,
    option_chain: pd.DataFrame,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=2,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    portfolio.apply_fill(
        sell_fill(
            contract=put_contract,
            quantity=1,
            fill_price=1.0,
            fill_date=date(2026, 1, 1),
        )
    )

    values = portfolio.position_market_values(option_chain)

    call_key = option_contract_key(call_contract)
    put_key = option_contract_key(put_contract)

    assert set(values) == set(portfolio.positions)
    assert values[call_key] == pytest.approx(600.0)
    assert values[put_key] == pytest.approx(-150.0)


def test_market_value_sums_position_market_values(
    call_contract: OptionContract,
    put_contract: OptionContract,
    option_chain: pd.DataFrame,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=2,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    portfolio.apply_fill(
        sell_fill(
            contract=put_contract,
            quantity=1,
            fill_price=1.0,
            fill_date=date(2026, 1, 1),
        )
    )

    assert portfolio.market_value(option_chain) == pytest.approx(450.0)


def test_position_unrealized_pnls_returns_dict_with_position_keys(
    call_contract: OptionContract,
    put_contract: OptionContract,
    option_chain: pd.DataFrame,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=2,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    portfolio.apply_fill(
        sell_fill(
            contract=put_contract,
            quantity=1,
            fill_price=1.0,
            fill_date=date(2026, 1, 1),
        )
    )

    pnls = portfolio.position_unrealized_pnls(option_chain)

    call_key = option_contract_key(call_contract)
    put_key = option_contract_key(put_contract)

    assert set(pnls) == set(portfolio.positions)
    assert pnls[call_key] == pytest.approx(200.0)
    assert pnls[put_key] == pytest.approx(-50.0)


def test_unrealized_pnl_sums_position_unrealized_pnls(
    call_contract: OptionContract,
    put_contract: OptionContract,
    option_chain: pd.DataFrame,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=2,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    portfolio.apply_fill(
        sell_fill(
            contract=put_contract,
            quantity=1,
            fill_price=1.0,
            fill_date=date(2026, 1, 1),
        )
    )

    assert portfolio.unrealized_pnl(option_chain) == pytest.approx(150.0)


def test_equity_is_cash_plus_market_value(
    call_contract: OptionContract,
    option_chain: pd.DataFrame,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    assert portfolio.cash == pytest.approx(9_800.0)
    assert portfolio.market_value(option_chain) == pytest.approx(300.0)
    assert portfolio.equity(option_chain) == pytest.approx(10_100.0)


def test_total_pnl_is_realized_plus_unrealized(
    call_contract: OptionContract,
    option_chain: pd.DataFrame,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=2,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    portfolio.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=1,
            fill_price=5.0,
            fill_date=date(2026, 1, 2),
        )
    )

    assert portfolio.realized_pnl == pytest.approx(300.0)
    assert portfolio.unrealized_pnl(option_chain) == pytest.approx(100.0)
    assert portfolio.total_pnl(option_chain) == pytest.approx(400.0)


def test_settle_expired_positions_does_not_settle_before_expiry(
    call_contract: OptionContract,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    settled_keys = portfolio.settle_expired_positions(
        current_date=date(2026, 3, 19),
        spot=120.0,
    )

    assert settled_keys == []
    assert option_contract_key(call_contract) in portfolio.positions


def test_settle_expired_long_call_itm(
    call_contract: OptionContract,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    settled_keys = portfolio.settle_expired_positions(
        current_date=call_contract.exp_date,
        spot=120.0,
    )

    key = option_contract_key(call_contract)

    assert settled_keys == [key]
    assert key not in portfolio.positions
    assert portfolio.cash == pytest.approx(11_800.0)
    assert portfolio.realized_pnl == pytest.approx(1_800.0)


def test_settle_expired_short_call_itm(
    call_contract: OptionContract,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        sell_fill(
            contract=call_contract,
            quantity=1,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    settled_keys = portfolio.settle_expired_positions(
        current_date=call_contract.exp_date,
        spot=120.0,
    )

    key = option_contract_key(call_contract)

    assert settled_keys == [key]
    assert key not in portfolio.positions
    assert portfolio.cash == pytest.approx(8_200.0)
    assert portfolio.realized_pnl == pytest.approx(-1_800.0)


def test_settle_expired_long_put_itm(
    put_contract: OptionContract,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=put_contract,
            quantity=1,
            fill_price=1.0,
            fill_date=date(2026, 1, 1),
        )
    )

    settled_keys = portfolio.settle_expired_positions(
        current_date=put_contract.exp_date,
        spot=90.0,
    )

    key = option_contract_key(put_contract)

    assert settled_keys == [key]
    assert key not in portfolio.positions
    assert portfolio.cash == pytest.approx(10_400.0)
    assert portfolio.realized_pnl == pytest.approx(400.0)


def test_settle_expired_otm_option_removes_position(
    call_contract: OptionContract,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    settled_keys = portfolio.settle_expired_positions(
        current_date=call_contract.exp_date,
        spot=90.0,
    )

    key = option_contract_key(call_contract)

    assert settled_keys == [key]
    assert key not in portfolio.positions
    assert portfolio.cash == pytest.approx(9_800.0)
    assert portfolio.realized_pnl == pytest.approx(-200.0)


def test_settle_expired_positions_rejects_negative_spot(
    call_contract: OptionContract,
) -> None:
    portfolio = OptionPortfolio(initial_cash=10_000.0)

    portfolio.apply_fill(
        buy_fill(
            contract=call_contract,
            quantity=1,
            fill_price=2.0,
            fill_date=date(2026, 1, 1),
        )
    )

    with pytest.raises(ValueError, match="spot cannot be negative"):
        portfolio.settle_expired_positions(
            current_date=call_contract.exp_date,
            spot=-1.0,
        )