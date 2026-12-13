"""Temperature sweep for several lattice sizes -> data/sweep_<algorithm>.npz

Example:
    python scripts/run_sweep.py --sizes 8 16 32 64 --sweeps 20000
    python scripts/run_sweep.py --quick          # ~1 minute smoke run
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ising import T_C, measure, simulate  # noqa: E402

KEYS = ["e", "m_abs", "m2", "cv", "chi", "binder"]


def temperature_grid(tmin: float, tmax: float, n: int, n_dense: int) -> np.ndarray:
    """Uniform grid plus extra points concentrated around T_c."""
    coarse = np.linspace(tmin, tmax, n)
    dense = np.linspace(T_C - 0.25, T_C + 0.25, n_dense)
    return np.unique(np.round(np.concatenate([coarse, dense]), 4))


def run_one(args):
    L, T, n_sweeps, n_equil, algorithm, seed = args
    chain = simulate(L, T, n_sweeps=n_sweeps, n_equil=n_equil, algorithm=algorithm,
                     start="cold" if T < T_C else "hot", seed=seed)
    obs = measure(chain.energy, chain.magnetisation, T, chain.N)
    obs["acceptance"] = chain.acceptance
    return L, T, obs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--tmin", type=float, default=1.5)
    p.add_argument("--tmax", type=float, default=3.5)
    p.add_argument("--n-temps", type=int, default=21, help="coarse grid points")
    p.add_argument("--n-dense", type=int, default=26, help="extra points within T_c +- 0.25")
    p.add_argument("--sweeps", type=int, default=20_000)
    p.add_argument("--equil", type=int, default=5_000)
    p.add_argument("--algorithm", choices=["metropolis", "wolff"], default="metropolis")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default=None)
    p.add_argument("--quick", action="store_true", help="small, fast run for testing")
    a = p.parse_args()

    if a.quick:
        a.sizes, a.sweeps, a.equil, a.n_temps, a.n_dense = [8, 16], 3000, 1000, 11, 6

    temps = temperature_grid(a.tmin, a.tmax, a.n_temps, a.n_dense)
    out = a.out or os.path.join(os.path.dirname(__file__), "..", "data", f"sweep_{a.algorithm}.npz")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    ss = np.random.SeedSequence(a.seed)
    seeds = ss.generate_state(len(a.sizes) * len(temps))
    # Largest lattices first so the pool stays busy until the end.
    jobs = [(L, float(T), a.sweeps, a.equil, a.algorithm, int(seeds[k]))
            for k, (L, T) in enumerate((L, T) for L in sorted(a.sizes, reverse=True) for T in temps)]

    print(f"{a.algorithm}: L={a.sizes}, {len(temps)} temperatures, {a.sweeps} sweeps "
          f"(+{a.equil} equil), {len(jobs)} chains on {a.workers} workers")
    results = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, (L, T, obs) in enumerate(pool.map(run_one, jobs), 1):
            results[(L, T)] = obs
            if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
                print(f"  {i:4d}/{len(jobs)} done  ({time.time() - t0:6.1f} s)", flush=True)

    sizes = np.array(sorted(a.sizes))
    data = {"sizes": sizes, "temps": temps, "sweeps": a.sweeps, "equil": a.equil,
            "algorithm": a.algorithm}
    for key in KEYS + [k + "_err" for k in KEYS] + ["tau_e", "tau_m", "acceptance"]:
        data[key] = np.array([[results[(L, float(T))][key] for T in temps] for L in sizes])
    np.savez(out, **data)
    print(f"saved {os.path.abspath(out)}  [{time.time() - t0:.1f} s]")


if __name__ == "__main__":
    main()
