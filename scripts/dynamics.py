"""Critical slowing down: Metropolis vs Wolff autocorrelation times at T_c.

    python scripts/dynamics.py            # run (~5 min) and plot
    python scripts/dynamics.py --replot   # re-plot from results/dynamics_raw.npz

figures/autocorrelation.png   rho(t) at T_c and tau_int(L) ~ L^z for both algorithms
results/dynamics.json         fitted dynamic exponents
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from ising import T_C, autocorrelation, integrated_autocorr_time, simulate  # noqa: E402
from ising.plotting import CATEGORICAL, TEXT_2, apply_style, plt  # noqa: E402

ROOT = os.path.join(HERE, "..")
SIZES = [8, 16, 32, 64, 128]
SWEEPS = {"metropolis": 200_000, "wolff": 20_000}


def job(args):
    L, algorithm, seed = args
    c = simulate(L, T_C, n_sweeps=SWEEPS[algorithm], n_equil=5000 if algorithm == "metropolis" else 500,
                 algorithm=algorithm, seed=seed)
    m = np.abs(c.magnetisation)
    # use m^2 as well: |m| tau is the slowest mode of interest at T_c
    tau_m = integrated_autocorr_time(m)
    tau_e = integrated_autocorr_time(c.energy)
    rho = autocorrelation(m)[:2000]
    return L, algorithm, tau_m, tau_e, rho


def main():
    apply_style()
    jobs = [(L, a, 100 + 10 * i + j) for i, L in enumerate(SIZES[::-1]) for j, a in enumerate(SWEEPS)]
    raw = os.path.join(ROOT, "results", "dynamics_raw.npz")
    res = {}
    if "--replot" in sys.argv and os.path.exists(raw):
        z = np.load(raw)
        for L in SIZES:
            for a in SWEEPS:
                res[(L, a)] = (float(z[f"tm_{a}_{L}"]), float(z[f"te_{a}_{L}"]), z[f"rho_{a}_{L}"])
    else:
        with ProcessPoolExecutor() as pool:
            for L, a, tm, te, rho in pool.map(job, jobs):
                res[(L, a)] = (tm, te, rho)
                print(f"L={L:4d} {a:10s} tau_|m| = {tm:9.2f}  tau_e = {te:8.2f}", flush=True)
        os.makedirs(os.path.dirname(raw), exist_ok=True)
        np.savez(raw, **{f"{k}_{a}_{L}": v for (L, a), (tm, te, rho) in res.items()
                         for k, v in (("tm", tm), ("te", te), ("rho", rho))})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    Lshow = SIZES[-2]
    for a, color in zip(SWEEPS, CATEGORICAL):
        rho = res[(Lshow, a)][2]
        axes[0].plot(np.arange(len(rho)), rho, color=color, lw=1.8, label=a.capitalize())
    axes[0].set_xlabel("lag t  [sweeps]")
    axes[0].set_ylabel(r"$\rho_{|m|}(t)$")
    axes[0].set_xlim(0, 2000)
    axes[0].axhline(0, color=TEXT_2, lw=0.6)
    axes[0].set_title(f"Autocorrelation of |m| at $T_c$, L = {Lshow}", loc="left")
    axes[0].legend()

    out = {}
    Ls = np.array(SIZES, float)
    Lf = np.geomspace(Ls.min() * 0.8, Ls.max() * 1.25, 50)
    for a, color, mk in zip(SWEEPS, CATEGORICAL, ["o", "s"]):  # noqa: B007
        tau = np.array([res[(L, a)][0] for L in SIZES])
        z, c0 = np.polyfit(np.log(Ls), np.log(tau), 1)
        out[a] = {"z": float(z), "tau_abs_m": dict(zip(map(str, SIZES), tau.tolist())),
                  "tau_e": {str(L): res[(L, a)][1] for L in SIZES}}
        axes[1].loglog(Ls, tau, mk, color=color, ms=7)
        axes[1].loglog(Lf, np.exp(c0) * Lf ** z, color=color, lw=1.5, label=f"{a.capitalize()}: z ≈ {z:.2f}")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel(r"$\tau_{int}$ of |m|  [sweeps]")
    axes[1].set_title(r"Critical slowing down  $\tau \sim L^{z}$", loc="left")
    axes[1].legend()
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "autocorrelation.png"))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "dynamics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({a: out[a]["z"] for a in out}, indent=2))


if __name__ == "__main__":
    main()
