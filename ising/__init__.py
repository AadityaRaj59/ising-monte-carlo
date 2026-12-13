"""Monte Carlo simulation of the 2D Ising model.

Quick start::

    from ising import simulate, measure
    chain = simulate(L=32, T=2.0, n_sweeps=20_000, seed=1)
    obs = measure(chain.energy, chain.magnetisation, chain.T, chain.N)
    print(obs["e"], obs["m_abs"], obs["cv"], obs["chi"])
"""

from .analysis import autocorrelation, integrated_autocorr_time, jackknife, measure
from .exact import (
    EXPONENTS,
    T_C,
    enumerate_small_lattice,
    onsager_energy,
    onsager_magnetisation,
    onsager_specific_heat,
)
from .simulation import Chain, initial_state, simulate

__all__ = [
    "Chain", "simulate", "initial_state",
    "measure", "jackknife", "autocorrelation", "integrated_autocorr_time",
    "T_C", "EXPONENTS", "onsager_energy", "onsager_magnetisation",
    "onsager_specific_heat", "enumerate_small_lattice",
]

__version__ = "1.0.0"
