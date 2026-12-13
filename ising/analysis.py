"""Statistical analysis of Monte Carlo time series.

Successive Markov-chain samples are correlated, so naive standard errors
are too small. We use

* the integrated autocorrelation time tau_int (Sokal's automatic window),
* blocked jackknife resampling for every observable, including non-linear
  ones such as the specific heat, susceptibility and Binder cumulant.
"""

from __future__ import annotations

import numpy as np


def autocorrelation(x: np.ndarray) -> np.ndarray:
    """Normalised autocorrelation function rho(t) via FFT (rho(0) = 1)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    x = x - x.mean()
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, n=nfft)
    acf = np.fft.irfft(f * np.conj(f), n=nfft)[:n]
    if acf[0] <= 0:
        out = np.zeros(n)
        out[0] = 1.0
        return out
    return acf / acf[0]


def integrated_autocorr_time(x: np.ndarray, c: float = 6.0) -> float:
    """tau_int = 1/2 + sum_{t>=1} rho(t), summed up to Sokal's window W >= c * tau(W).

    With this convention the error of the mean is sqrt(2 tau_int var / n),
    and tau_int = 1/2 for uncorrelated data.
    """
    rho = autocorrelation(x)
    tau = 0.5 + np.cumsum(rho[1:])
    windows = np.arange(1, len(rho))
    ok = windows >= c * tau
    if not ok.any():
        return float(tau[-1])
    return float(max(tau[np.argmax(ok)], 0.5))


def jackknife(func, *series: np.ndarray, n_blocks: int = 20) -> tuple[float, float]:
    """Blocked jackknife estimate and error of ``func(*series)``.

    Blocks should be longer than ~2 tau_int for honest errors; with
    n_blocks = 20 and >= 10^4 sweeps that holds except very close to T_c
    on the largest lattices with Metropolis (critical slowing down).
    """
    n = len(series[0])
    b = n // n_blocks
    if b < 1:
        raise ValueError("series too short for the requested number of blocks")
    trimmed = [np.asarray(s[: b * n_blocks], dtype=float) for s in series]
    full = func(*trimmed)
    estimates = np.empty(n_blocks)
    for k in range(n_blocks):
        mask = np.ones(b * n_blocks, dtype=bool)
        mask[k * b:(k + 1) * b] = False
        estimates[k] = func(*[s[mask] for s in trimmed])
    err = np.sqrt((n_blocks - 1) / n_blocks * np.sum((estimates - estimates.mean()) ** 2))
    return float(full), float(err)


def measure(energy: np.ndarray, magnetisation: np.ndarray, T: float, N: int,
            n_blocks: int = 20) -> dict[str, float]:
    """All thermodynamic observables (per spin) with jackknife errors.

    energy, magnetisation : per-spin time series
    Returns a dict with keys ``<name>`` and ``<name>_err`` for
    e, m_abs, m2, cv, chi, binder, plus tau_e and tau_m.

    Definitions (k_B = J = 1, beta = 1/T):
        c_v  = N beta^2 ( <e^2> - <e>^2 )
        chi  = N beta   ( <m^2> - <|m|>^2 )      (finite-lattice convention)
        U_4  = 1 - <m^4> / (3 <m^2>^2)           (Binder cumulant)
    """
    beta = 1.0 / T
    e = np.asarray(energy, dtype=float)
    am = np.abs(np.asarray(magnetisation, dtype=float))

    estimators = {
        "e": lambda e, m: e.mean(),
        "m_abs": lambda e, m: m.mean(),
        "m2": lambda e, m: (m ** 2).mean(),
        "cv": lambda e, m: N * beta ** 2 * e.var(),
        "chi": lambda e, m: N * beta * ((m ** 2).mean() - m.mean() ** 2),
        "binder": lambda e, m: 1.0 - (m ** 4).mean() / (3.0 * (m ** 2).mean() ** 2),
    }
    out: dict[str, float] = {}
    for name, f in estimators.items():
        val, err = jackknife(f, e, am, n_blocks=n_blocks)
        out[name] = val
        out[name + "_err"] = err
    out["tau_e"] = integrated_autocorr_time(e)
    out["tau_m"] = integrated_autocorr_time(am)
    return out
