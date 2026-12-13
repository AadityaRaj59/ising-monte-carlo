"""High-level, NumPy-friendly interface to the compiled kernels."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import core

ALGORITHMS = {"metropolis": core.METROPOLIS, "wolff": core.WOLFF}


def initial_state(L: int, start: str = "cold", rng: np.random.Generator | None = None) -> np.ndarray:
    """Create an L x L spin lattice.

    ``start='cold'`` -> all spins up (T = 0 ground state),
    ``start='hot'``  -> independent random spins (T = infinity).
    """
    if start == "cold":
        return np.ones((L, L), dtype=np.int8)
    if start == "hot":
        rng = rng or np.random.default_rng()
        return rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L))
    raise ValueError(f"unknown start {start!r}; use 'cold' or 'hot'")


@dataclass
class Chain:
    """Result of one Markov chain at fixed (L, T, h)."""

    L: int
    T: float
    h: float
    algorithm: str
    energy: np.ndarray          # energy per spin, one entry per sweep
    magnetisation: np.ndarray   # signed magnetisation per spin, per sweep
    acceptance: float           # Metropolis acceptance ratio, or <cluster>/N for Wolff
    state: np.ndarray = field(repr=False)  # final configuration

    @property
    def N(self) -> int:
        return self.L * self.L


def simulate(
    L: int,
    T: float,
    n_sweeps: int = 10_000,
    n_equil: int = 2_000,
    h: float = 0.0,
    algorithm: str = "metropolis",
    start: str | np.ndarray = "cold",
    seed: int | None = None,
) -> Chain:
    """Equilibrate then sample the 2D Ising model on an L x L torus.

    Parameters
    ----------
    L : linear lattice size
    T : temperature in units of J / k_B
    n_sweeps : number of measured sweeps (one sample per sweep)
    n_equil : number of discarded equilibration sweeps
    h : external magnetic field (Metropolis only)
    algorithm : 'metropolis' or 'wolff'
    start : 'cold', 'hot', or an explicit int8 array (copied)
    seed : RNG seed for reproducibility
    """
    if T <= 0:
        raise ValueError("temperature must be positive")
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {list(ALGORITHMS)}")
    if algorithm == "wolff" and h != 0.0:
        raise ValueError("the Wolff algorithm here is implemented for h = 0 only")

    rng = np.random.default_rng(seed)
    if isinstance(start, np.ndarray):
        s = np.ascontiguousarray(start, dtype=np.int8).copy()
        L = s.shape[0]
    else:
        s = initial_state(L, start, rng)
    numba_seed = int(rng.integers(0, 2**31 - 1))

    e, m, stat = core.run_chain(s, 1.0 / T, float(h), int(n_equil), int(n_sweeps),
                                ALGORITHMS[algorithm], numba_seed)
    return Chain(L=L, T=T, h=h, algorithm=algorithm, energy=e, magnetisation=m,
                 acceptance=float(stat), state=s)
