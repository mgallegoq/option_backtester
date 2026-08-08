# option_backtester/synthetic/spot.py

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp


Array = jax.Array
Shape = tuple[int, ...]
ReturnSampler = Callable[[Array, Shape], Array]


def _validate_positive(value: float | int, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_sampler(sampler: ReturnSampler) -> None:
    if not callable(sampler):
        raise TypeError("sampler must be callable")


def make_jax_log_return_sampler(
    random_fn: Callable[..., Array],
    *,
    loc: float = 0.0,
    scale: float = 1.0,
    **random_kwargs: Any,
) -> ReturnSampler:
    """
    Create a log-return sampler from a JAX random function.

    The returned sampler has the interface:

        sampler(key, shape) -> log_returns

    Examples
    --------
    Normal log returns:

        sampler = make_jax_log_return_sampler(
            jax.random.normal,
            loc=0.0,
            scale=0.01,
        )

    Student-t log returns:

        sampler = make_jax_log_return_sampler(
            jax.random.t,
            df=5.0,
            loc=0.0,
            scale=0.01,
        )

    Laplace log returns:

        sampler = make_jax_log_return_sampler(
            jax.random.laplace,
            loc=0.0,
            scale=0.01,
        )
    """
    if scale < 0:
        raise ValueError("scale cannot be negative")

    def sampler(key: Array, shape: Shape) -> Array:
        draws = random_fn(
            key,
            shape=shape,
            **random_kwargs,
        )

        return loc + scale * draws

    return sampler

def simulate_log_returns(
    key: Array,
    n_steps: int,
    n_paths: int,
    sampler: ReturnSampler,
) -> Array:
    """
    Simulate log returns.

    Returns
    -------
    jax.Array
        Array with shape ``(n_paths, n_steps)``.
    """
    _validate_positive(n_steps, "n_steps")
    _validate_positive(n_paths, "n_paths")
    _validate_sampler(sampler)

    return sampler(
        key,
        (n_paths, n_steps),
    )


def spot_paths_from_log_returns(
    initial_spot_price: float,
    log_returns: Array,
) -> Array:
    """
    Convert log returns into spot-price paths.

    The returned paths include the initial spot price as the first column.

    Parameters
    ----------
    initial_spot_price:
        Initial underlying price.

    log_returns:
        Array with shape ``(n_paths, n_steps)``.

    Returns
    -------
    jax.Array
        Array with shape ``(n_paths, n_steps + 1)``.
    """
    _validate_positive(initial_spot_price, "initial_spot_price")

    if log_returns.ndim != 2:
        raise ValueError("log_returns must have shape (n_paths, n_steps)")

    cumulative_log_returns = jnp.cumsum(
        log_returns,
        axis=1,
    )

    simulated_prices = initial_spot_price * jnp.exp(cumulative_log_returns)

    initial_column = jnp.full(
        shape=(log_returns.shape[0], 1),
        fill_value=initial_spot_price,
    )

    return jnp.concatenate(
        [initial_column, simulated_prices],
        axis=1,
    )


def simulate_spot_paths(
    key: Array,
    initial_spot_price: float,
    n_steps: int,
    n_paths: int,
    sampler: ReturnSampler,
) -> Array:
    """
    Simulate multiple spot-price paths using generic JAX log-return sampling.

    Returns
    -------
    jax.Array
        Array with shape ``(n_paths, n_steps + 1)``.
    """
    log_returns = simulate_log_returns(
        key=key,
        n_steps=n_steps,
        n_paths=n_paths,
        sampler=sampler,
    )

    return spot_paths_from_log_returns(
        initial_spot_price=initial_spot_price,
        log_returns=log_returns,
    )


def simulate_spot_path(
    key: Array,
    initial_spot_price: float,
    n_steps: int,
    sampler: ReturnSampler,
) -> Array:
    """
    Simulate one spot-price path.

    Returns
    -------
    jax.Array
        Array with shape ``(n_steps + 1,)``.
    """
    paths = simulate_spot_paths(
        key=key,
        initial_spot_price=initial_spot_price,
        n_steps=n_steps,
        n_paths=1,
        sampler=sampler,
    )

    return paths[0]


__all__ = [
    "Array",
    "Shape",
    "ReturnSampler",
    "make_jax_log_return_sampler",
    "simulate_log_returns",
    "spot_paths_from_log_returns",
    "simulate_spot_paths",
    "simulate_spot_path",
]