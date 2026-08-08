from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Sequence

import numpy as np

from option_pricing_module.market import MarketInputs


def _validate_non_empty_string(value: str, name: str) -> None:
    if not value.strip():
        raise ValueError(f"{name} cannot be empty")


def _validate_positive(value: float | int, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_non_negative(value: float | int, name: str) -> None:
    if value < 0:
        raise ValueError(f"{name} cannot be negative")


@dataclass(frozen=True)
class MarketState:
    """
    Backtester-level market snapshot at one time step.

    This object belongs to the backtester. It may later contain extra
    simulation state such as path_id, regime_id, realized volatility,
    drawdown, trend features, or volatility-surface parameters.

    It can be converted into option_pricing_module.market.MarketInputs when
    the pricing module needs to price options.
    """

    symbol: str
    date: date
    step: int
    spot: float
    rate: float
    dividend_yield: float
    volatility: float
    path_id: int = 0

    def __post_init__(self) -> None:
        _validate_non_empty_string(self.symbol, "symbol")
        _validate_non_negative(self.step, "step")
        _validate_positive(self.spot, "spot")
        _validate_non_negative(self.rate, "rate")
        _validate_non_negative(self.dividend_yield, "dividend_yield")
        _validate_non_negative(self.volatility, "volatility")
        _validate_non_negative(self.path_id, "path_id")

    def to_market_inputs(self) -> MarketInputs:
        """
        Convert this backtester market state into pricing-module inputs.
        """
        return MarketInputs(
            symbol=self.symbol,
            valuation_date=self.date,
            spot=self.spot,
            volatility=self.volatility,
            rate=self.rate,
            dividend_yield=self.dividend_yield,
        )


def generate_market_dates(
    start_date: date,
    n_steps: int,
    step_days: int = 1,
) -> list[date]:
    """
    Generate a simple calendar-date grid.

    Parameters
    ----------
    start_date:
        First date in the market simulation.

    n_steps:
        Number of transitions in the path.

    step_days:
        Number of calendar days between observations.

    Returns
    -------
    list[date]
        Dates with length ``n_steps + 1``.
    """
    _validate_non_negative(n_steps, "n_steps")
    _validate_positive(step_days, "step_days")

    return [
        start_date + timedelta(days=step * step_days)
        for step in range(n_steps + 1)
    ]


def build_market_states_from_spot_path(
    symbol: str,
    start_date: date,
    spot_path: Sequence[float],
    rate: float,
    dividend_yield: float,
    volatility: float,
    path_id: int = 0,
    step_days: int = 1,
) -> list[MarketState]:
    """
    Convert one spot-price path into a list of MarketState objects.

    Parameters
    ----------
    spot_path:
        One simulated spot path with shape ``(n_steps + 1,)``.

    Returns
    -------
    list[MarketState]
        One MarketState per date/spot observation.
    """
    _validate_non_empty_string(symbol, "symbol")
    _validate_non_negative(rate, "rate")
    _validate_non_negative(dividend_yield, "dividend_yield")
    _validate_non_negative(volatility, "volatility")
    _validate_non_negative(path_id, "path_id")
    _validate_positive(step_days, "step_days")

    spots = np.asarray(spot_path, dtype=float)

    if spots.ndim != 1:
        raise ValueError("spot_path must have shape (n_steps + 1,)")

    if len(spots) == 0:
        raise ValueError("spot_path cannot be empty")

    if np.any(spots <= 0):
        raise ValueError("all spot prices must be positive")

    n_steps = len(spots) - 1

    dates = generate_market_dates(
        start_date=start_date,
        n_steps=n_steps,
        step_days=step_days,
    )

    return [
        MarketState(
            symbol=symbol,
            date=dates[step],
            step=step,
            spot=float(spots[step]),
            rate=rate,
            dividend_yield=dividend_yield,
            volatility=volatility,
            path_id=path_id,
        )
        for step in range(len(spots))
    ]


def build_market_states_from_spot_paths(
    symbol: str,
    start_date: date,
    spot_paths: Sequence[Sequence[float]],
    rate: float,
    dividend_yield: float,
    volatility: float,
    step_days: int = 1,
) -> list[list[MarketState]]:
    """
    Convert multiple spot-price paths into nested MarketState lists.

    Parameters
    ----------
    spot_paths:
        Simulated spot paths with shape ``(n_paths, n_steps + 1)``.

    Returns
    -------
    list[list[MarketState]]
        Outer list indexes paths. Inner list indexes time steps.
    """
    paths = np.asarray(spot_paths, dtype=float)

    if paths.ndim != 2:
        raise ValueError("spot_paths must have shape (n_paths, n_steps + 1)")

    if paths.shape[0] == 0:
        raise ValueError("spot_paths must contain at least one path")

    return [
        build_market_states_from_spot_path(
            symbol=symbol,
            start_date=start_date,
            spot_path=paths[path_id],
            rate=rate,
            dividend_yield=dividend_yield,
            volatility=volatility,
            path_id=path_id,
            step_days=step_days,
        )
        for path_id in range(paths.shape[0])
    ]


__all__ = [
    "MarketState",
    "generate_market_dates",
    "build_market_states_from_spot_path",
    "build_market_states_from_spot_paths",
]