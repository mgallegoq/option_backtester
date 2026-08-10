from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from option_backtester.synthetic.spot import (
    make_jax_log_return_sampler,
    simulate_log_returns,
    simulate_spot_path,
    simulate_spot_paths,
    spot_paths_from_log_returns,
)


def test_make_jax_log_return_sampler_applies_loc_and_scale() -> None:
    def deterministic_random_fn(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
        return jnp.ones(shape)

    sampler = make_jax_log_return_sampler(
        deterministic_random_fn,
        loc=0.01,
        scale=0.02,
    )

    key = jax.random.PRNGKey(0)

    returns = sampler(
        key,
        (2, 3),
    )

    expected = jnp.full(
        shape=(2, 3),
        fill_value=0.03,
    )

    assert returns.shape == (2, 3)
    assert jnp.allclose(returns, expected)


def test_make_jax_log_return_sampler_allows_zero_scale() -> None:
    sampler = make_jax_log_return_sampler(
        jax.random.normal,
        loc=0.01,
        scale=0.0,
    )

    key = jax.random.PRNGKey(0)

    returns = sampler(
        key,
        (2, 3),
    )

    expected = jnp.full(
        shape=(2, 3),
        fill_value=0.01,
    )

    assert jnp.allclose(returns, expected)


def test_make_jax_log_return_sampler_rejects_negative_scale() -> None:
    with pytest.raises(ValueError, match="scale cannot be negative"):
        make_jax_log_return_sampler(
            jax.random.normal,
            loc=0.0,
            scale=-0.01,
        )


def test_simulate_log_returns_has_expected_shape() -> None:
    key = jax.random.PRNGKey(42)

    sampler = make_jax_log_return_sampler(
        jax.random.normal,
        loc=0.0,
        scale=0.01,
    )

    returns = simulate_log_returns(
        key=key,
        n_steps=5,
        n_paths=3,
        sampler=sampler,
    )

    assert returns.shape == (3, 5)


def test_simulate_log_returns_is_reproducible_for_same_key() -> None:
    key = jax.random.PRNGKey(42)

    sampler = make_jax_log_return_sampler(
        jax.random.normal,
        loc=0.0,
        scale=0.01,
    )

    returns_1 = simulate_log_returns(
        key=key,
        n_steps=5,
        n_paths=3,
        sampler=sampler,
    )

    returns_2 = simulate_log_returns(
        key=key,
        n_steps=5,
        n_paths=3,
        sampler=sampler,
    )

    assert jnp.allclose(returns_1, returns_2)


def test_simulate_log_returns_changes_for_different_keys() -> None:
    key_1 = jax.random.PRNGKey(1)
    key_2 = jax.random.PRNGKey(2)

    sampler = make_jax_log_return_sampler(
        jax.random.normal,
        loc=0.0,
        scale=0.01,
    )

    returns_1 = simulate_log_returns(
        key=key_1,
        n_steps=5,
        n_paths=3,
        sampler=sampler,
    )

    returns_2 = simulate_log_returns(
        key=key_2,
        n_steps=5,
        n_paths=3,
        sampler=sampler,
    )

    assert not jnp.allclose(returns_1, returns_2)


def test_simulate_log_returns_rejects_non_positive_n_steps() -> None:
    key = jax.random.PRNGKey(42)

    sampler = make_jax_log_return_sampler(
        jax.random.normal,
        loc=0.0,
        scale=0.01,
    )

    with pytest.raises(ValueError, match="n_steps must be positive"):
        simulate_log_returns(
            key=key,
            n_steps=0,
            n_paths=3,
            sampler=sampler,
        )


def test_simulate_log_returns_rejects_non_positive_n_paths() -> None:
    key = jax.random.PRNGKey(42)

    sampler = make_jax_log_return_sampler(
        jax.random.normal,
        loc=0.0,
        scale=0.01,
    )

    with pytest.raises(ValueError, match="n_paths must be positive"):
        simulate_log_returns(
            key=key,
            n_steps=5,
            n_paths=0,
            sampler=sampler,
        )


def test_simulate_log_returns_rejects_non_callable_sampler() -> None:
    key = jax.random.PRNGKey(42)

    with pytest.raises(TypeError, match="sampler must be callable"):
        simulate_log_returns(
            key=key,
            n_steps=5,
            n_paths=3,
            sampler="not_a_sampler",  # type: ignore[arg-type]
        )


def test_spot_paths_from_log_returns_compounds_returns() -> None:
    log_returns = jnp.array(
        [
            [jnp.log(1.10), jnp.log(0.90)],
            [jnp.log(1.20), jnp.log(1.10)],
        ]
    )

    paths = spot_paths_from_log_returns(
        initial_spot_price=100.0,
        log_returns=log_returns,
    )

    expected = jnp.array(
        [
            [100.0, 110.0, 99.0],
            [100.0, 120.0, 132.0],
        ]
    )

    assert paths.shape == (2, 3)
    assert jnp.allclose(paths, expected)


def test_spot_paths_from_log_returns_includes_initial_spot() -> None:
    log_returns = jnp.zeros((4, 10))

    paths = spot_paths_from_log_returns(
        initial_spot_price=100.0,
        log_returns=log_returns,
    )

    assert paths.shape == (4, 11)
    assert jnp.allclose(paths[:, 0], 100.0)


def test_spot_paths_from_log_returns_with_zero_returns_is_constant() -> None:
    log_returns = jnp.zeros((2, 5))

    paths = spot_paths_from_log_returns(
        initial_spot_price=100.0,
        log_returns=log_returns,
    )

    expected = jnp.full(
        shape=(2, 6),
        fill_value=100.0,
    )

    assert jnp.allclose(paths, expected)


def test_spot_paths_from_log_returns_rejects_non_positive_initial_spot() -> None:
    log_returns = jnp.zeros((2, 5))

    with pytest.raises(ValueError, match="initial_spot_price must be positive"):
        spot_paths_from_log_returns(
            initial_spot_price=0.0,
            log_returns=log_returns,
        )


def test_spot_paths_from_log_returns_rejects_wrong_return_shape() -> None:
    log_returns = jnp.zeros((5,))

    with pytest.raises(ValueError, match="log_returns must have shape"):
        spot_paths_from_log_returns(
            initial_spot_price=100.0,
            log_returns=log_returns,
        )


def test_simulate_spot_paths_has_expected_shape() -> None:
    key = jax.random.PRNGKey(42)

    sampler = make_jax_log_return_sampler(
        jax.random.normal,
        loc=0.0,
        scale=0.01,
    )

    paths = simulate_spot_paths(
        key=key,
        initial_spot_price=100.0,
        n_steps=5,
        n_paths=3,
        sampler=sampler,
    )

    assert paths.shape == (3, 6)


def test_simulate_spot_paths_first_column_is_initial_spot() -> None:
    key = jax.random.PRNGKey(42)

    sampler = make_jax_log_return_sampler(
        jax.random.normal,
        loc=0.0,
        scale=0.01,
    )

    paths = simulate_spot_paths(
        key=key,
        initial_spot_price=100.0,
        n_steps=5,
        n_paths=3,
        sampler=sampler,
    )

    assert jnp.allclose(paths[:, 0], 100.0)


def test_simulate_spot_path_has_expected_shape() -> None:
    key = jax.random.PRNGKey(42)

    sampler = make_jax_log_return_sampler(
        jax.random.normal,
        loc=0.0,
        scale=0.01,
    )

    path = simulate_spot_path(
        key=key,
        initial_spot_price=100.0,
        n_steps=5,
        sampler=sampler,
    )

    assert path.shape == (6,)


def test_simulate_spot_path_matches_first_path_of_multi_path_with_one_path() -> None:
    key = jax.random.PRNGKey(42)

    sampler = make_jax_log_return_sampler(
        jax.random.normal,
        loc=0.0,
        scale=0.01,
    )

    single_path = simulate_spot_path(
        key=key,
        initial_spot_price=100.0,
        n_steps=5,
        sampler=sampler,
    )

    multi_path = simulate_spot_paths(
        key=key,
        initial_spot_price=100.0,
        n_steps=5,
        n_paths=1,
        sampler=sampler,
    )

    assert jnp.allclose(single_path, multi_path[0])


def test_student_t_sampler_works() -> None:
    key = jax.random.PRNGKey(42)

    sampler = make_jax_log_return_sampler(
        jax.random.t,
        df=5.0,
        loc=0.0,
        scale=0.01,
    )

    paths = simulate_spot_paths(
        key=key,
        initial_spot_price=100.0,
        n_steps=5,
        n_paths=3,
        sampler=sampler,
    )

    assert paths.shape == (3, 6)
    assert jnp.all(jnp.isfinite(paths))
    assert jnp.all(paths > 0)


def test_laplace_sampler_works() -> None:
    key = jax.random.PRNGKey(42)

    sampler = make_jax_log_return_sampler(
        jax.random.laplace,
        loc=0.0,
        scale=0.01,
    )

    paths = simulate_spot_paths(
        key=key,
        initial_spot_price=100.0,
        n_steps=5,
        n_paths=3,
        sampler=sampler,
    )

    assert paths.shape == (3, 6)
    assert jnp.all(jnp.isfinite(paths))
    assert jnp.all(paths > 0)