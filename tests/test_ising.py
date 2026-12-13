"""Correctness tests: the Monte Carlo must reproduce exact results.

Run with:  python -m pytest -q
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ising import (T_C, autocorrelation, enumerate_small_lattice, initial_state,  # noqa: E402
                   integrated_autocorr_time, jackknife, measure, onsager_energy,
                   onsager_magnetisation, onsager_specific_heat, simulate)
from ising.core import acceptance_table, total_energy  # noqa: E402


# ---------------------------------------------------------------- energy bookkeeping
def test_ground_state_energy():
    s = initial_state(8, "cold")
    assert total_energy(s, 0.0) == -2 * 64          # 2 bonds per spin
    assert total_energy(s, 0.5) == -2 * 64 - 0.5 * 64


def test_checkerboard_energy():
    L = 6
    s = np.fromfunction(lambda i, j: 1 - 2 * ((i + j) % 2), (L, L)).astype(np.int8)
    assert total_energy(s, 0.0) == 2 * L * L         # antiferromagnetic = maximal energy


@pytest.mark.parametrize("h", [0.0, 0.3])
def test_incremental_energy_matches_recomputed(h):
    c = simulate(10, 2.5, n_sweeps=200, n_equil=0, h=h, start="hot", seed=4)
    assert np.isclose(c.energy[-1] * c.N, total_energy(c.state, h))
    assert np.isclose(c.magnetisation[-1] * c.N, c.state.sum())


def test_acceptance_table_detailed_balance():
    beta, h = 0.7, 0.2
    tab = acceptance_table(beta, h)
    for a in range(2):
        s = 2 * a - 1
        for b in range(5):
            nn = 2 * b - 4
            dE = 2 * s * (nn + h)
            # P(s -> -s) / P(-s -> s) must equal exp(-beta dE)
            back = tab[1 - a, b]
            assert np.isclose(tab[a, b] / back, np.exp(-beta * dE))


# ---------------------------------------------------------------- exact solutions
def test_tc_value():
    assert np.isclose(T_C, 2.269185314213022)


def test_onsager_limits():
    assert np.isclose(onsager_energy(0.2), -2.0, atol=1e-6)        # ground state
    assert np.isclose(onsager_energy(T_C), -np.sqrt(2), atol=1e-4)  # exact value at T_c
    assert onsager_energy(1e4) > -1e-3                             # T -> infinity
    assert np.isclose(onsager_magnetisation(0.5), 1.0, atol=1e-6)
    assert onsager_magnetisation(T_C + 0.01) == 0.0


def test_specific_heat_is_derivative_of_energy():
    T = np.array([1.5, 2.0, 2.5, 3.5])
    d = 1e-5
    numeric = (onsager_energy(T + d) - onsager_energy(T - d)) / (2 * d)
    assert np.allclose(onsager_specific_heat(T), numeric, rtol=1e-5)


# ---------------------------------------------------------------- Monte Carlo vs exact
@pytest.mark.parametrize("algorithm", ["metropolis", "wolff"])
@pytest.mark.parametrize("T", [1.8, T_C, 3.2])
def test_mc_matches_exact_enumeration_4x4(algorithm, T):
    c = simulate(4, T, n_sweeps=60_000, n_equil=2_000, algorithm=algorithm, seed=21)
    obs = measure(c.energy, c.magnetisation, T, c.N)
    ex = enumerate_small_lattice(4, T)
    for key in ["e", "m_abs", "cv", "chi"]:
        # within 5 standard errors (plus a tiny absolute floor)
        assert abs(obs[key] - ex[key]) < 5 * obs[key + "_err"] + 1e-3, (key, obs[key], ex[key])


def test_mc_with_field_matches_enumeration():
    T, h = 2.5, 0.3
    c = simulate(4, T, n_sweeps=60_000, n_equil=2_000, h=h, seed=8)
    ex = enumerate_small_lattice(4, T, h)
    obs = measure(c.energy, c.magnetisation, T, c.N)
    assert abs(obs["e"] - ex["e"]) < 5 * obs["e_err"] + 1e-3


def test_large_lattice_matches_onsager_low_T():
    T = 1.8
    c = simulate(48, T, n_sweeps=6_000, n_equil=1_000, seed=2)
    assert abs(c.energy.mean() - onsager_energy(T)) < 3e-3
    assert abs(np.abs(c.magnetisation).mean() - onsager_magnetisation(T)) < 3e-3


def test_hot_and_cold_starts_agree():
    T = 2.8
    a = simulate(24, T, n_sweeps=8_000, n_equil=1_000, start="hot", seed=1)
    b = simulate(24, T, n_sweeps=8_000, n_equil=1_000, start="cold", seed=2)
    oa = measure(a.energy, a.magnetisation, T, a.N)
    ob = measure(b.energy, b.magnetisation, T, b.N)
    assert abs(oa["e"] - ob["e"]) < 5 * np.hypot(oa["e_err"], ob["e_err"])


def test_reproducible_with_seed():
    a = simulate(16, 2.3, n_sweeps=100, seed=99)
    b = simulate(16, 2.3, n_sweeps=100, seed=99)
    assert np.array_equal(a.energy, b.energy)


# ---------------------------------------------------------------- statistics
def test_autocorrelation_of_white_noise():
    x = np.random.default_rng(0).normal(size=20_000)
    rho = autocorrelation(x)
    assert rho[0] == pytest.approx(1.0)
    assert abs(rho[1:50]).max() < 0.05
    assert integrated_autocorr_time(x) == pytest.approx(0.5, abs=0.1)


def test_autocorrelation_time_of_ar1():
    # AR(1) with coefficient a has tau_int = (1 + a) / (2 (1 - a))
    a, n = 0.9, 200_000
    rng = np.random.default_rng(1)
    x = np.empty(n)
    x[0] = 0
    eps = rng.normal(size=n)
    for i in range(1, n):
        x[i] = a * x[i - 1] + eps[i]
    assert integrated_autocorr_time(x) == pytest.approx((1 + a) / (2 * (1 - a)), rel=0.1)


def test_jackknife_mean_error():
    x = np.random.default_rng(2).normal(size=10_000)
    m, err = jackknife(np.mean, x)
    assert m == pytest.approx(x[: len(x) // 20 * 20].mean())
    assert err == pytest.approx(1 / np.sqrt(len(x)), rel=0.4)


def test_bad_arguments():
    with pytest.raises(ValueError):
        simulate(8, -1.0)
    with pytest.raises(ValueError):
        simulate(8, 2.0, algorithm="wolff", h=0.1)
    with pytest.raises(ValueError):
        initial_state(8, "lukewarm")
