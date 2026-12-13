"""Exact results used to validate the simulation.

* Onsager (1944) / Yang (1952) solution of the infinite 2D Ising model.
* Brute-force enumeration of all 2^(L*L) states for tiny lattices.
"""

from __future__ import annotations

import numpy as np

#: Critical temperature T_c = 2 / ln(1 + sqrt 2) ~ 2.269185
T_C = 2.0 / np.log(1.0 + np.sqrt(2.0))

#: Exact critical exponents of the 2D Ising universality class.
EXPONENTS = {"alpha": 0.0, "beta": 1 / 8, "gamma": 7 / 4, "nu": 1.0, "delta": 15.0, "eta": 1 / 4}


def _ellip_ke(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Complete elliptic integrals K(k), E(k) (modulus k) by the AGM."""
    k = np.asarray(k, dtype=float)
    a = np.ones_like(k)
    b = np.sqrt(np.clip(1.0 - k * k, 0.0, None))
    c = k.copy()
    s = 0.5 * c * c
    pow2 = 0.5
    for _ in range(40):
        a, b, c = 0.5 * (a + b), np.sqrt(a * b), 0.5 * (a - b)
        pow2 *= 2.0
        s = s + pow2 * c * c
    with np.errstate(divide="ignore"):
        K = np.pi / (2.0 * a)
    E = K * (1.0 - s)
    return K, E


def onsager_energy(T) -> np.ndarray:
    """Exact internal energy per spin u(T) of the infinite lattice."""
    T = np.asarray(T, dtype=float)
    b2 = 2.0 / T
    k = 2.0 * np.sinh(b2) / np.cosh(b2) ** 2
    k = np.minimum(k, 1.0 - 1e-15)
    K, _ = _ellip_ke(k)
    return -1.0 / np.tanh(b2) * (1.0 + 2.0 / np.pi * (2.0 * np.tanh(b2) ** 2 - 1.0) * K)


def onsager_specific_heat(T) -> np.ndarray:
    """Exact specific heat per spin c(T) of the infinite lattice (log divergence at T_c)."""
    T = np.asarray(T, dtype=float)
    beta = 1.0 / T
    b2 = 2.0 * beta
    k = 2.0 * np.sinh(b2) / np.cosh(b2) ** 2
    k = np.minimum(k, 1.0 - 1e-15)
    K, E = _ellip_ke(k)
    t2 = np.tanh(b2) ** 2
    return (4.0 / np.pi) * (beta / np.tanh(b2)) ** 2 * (
        K - E - (1.0 - t2) * (np.pi / 2.0 + (2.0 * t2 - 1.0) * K))


def onsager_magnetisation(T) -> np.ndarray:
    """Exact spontaneous magnetisation per spin (Yang): (1 - sinh(2/T)^-4)^(1/8) below T_c."""
    T = np.asarray(T, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = 1.0 - np.sinh(2.0 / T) ** -4
    return np.where(T < T_C, np.clip(x, 0.0, None) ** 0.125, 0.0)


def enumerate_small_lattice(L: int, T: float, h: float = 0.0) -> dict[str, float]:
    """Exact thermal averages for an L x L periodic lattice by summing all 2^(L^2) states.

    Feasible for L <= 4 (65 536 states). Returns per-spin e, m_abs, m2, m4,
    cv, chi (same conventions as :func:`ising.analysis.measure`).
    """
    N = L * L
    if N > 20:
        raise ValueError("enumeration limited to L*L <= 20 ... use L <= 4")
    idx = np.arange(2 ** N, dtype=np.int64)
    bits = (idx[:, None] >> np.arange(N)) & 1
    s = (2 * bits - 1).reshape(-1, L, L)
    bond = (s * np.roll(s, 1, axis=1)).sum(axis=(1, 2)) + (s * np.roll(s, 1, axis=2)).sum(axis=(1, 2))
    M = s.sum(axis=(1, 2)).astype(float)
    E = -bond.astype(float) - h * M
    beta = 1.0 / T
    w = np.exp(-beta * (E - E.min()))
    Z = w.sum()

    def avg(x):
        return float((w * x).sum() / Z)

    e, e2 = avg(E / N), avg((E / N) ** 2)
    am, m2, m4 = avg(np.abs(M) / N), avg((M / N) ** 2), avg((M / N) ** 4)
    return {
        "e": e,
        "m_abs": am,
        "m2": m2,
        "m4": m4,
        "cv": N * beta ** 2 * (e2 - e * e),
        "chi": N * beta * (m2 - am * am),
        "binder": 1.0 - m4 / (3.0 * m2 * m2),
    }
