"""Qualitative exploration figures.

    python scripts/explore.py            # all figures + GIF
    python scripts/explore.py --no-gif

figures/snapshots.png      spin configurations from ordered to disordered
figures/equilibration.png  hot vs cold starts converge to the same equilibrium
figures/m_histogram.png    P(m): two peaks (broken symmetry) -> one peak
figures/hysteresis.png     m(h) loops below T_c, none above
figures/quench.gif         domain coarsening after a quench from T = infinity
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from ising import T_C, initial_state, onsager_energy, onsager_magnetisation, simulate  # noqa: E402
from ising.plotting import (CATEGORICAL, SPIN_CMAP, SPINE, TEXT_2, apply_style, plt,  # noqa: E402
                            size_style, tc_line)

OUT = os.path.join(HERE, "..", "figures")


def fig_snapshots(L=128, seed=7):
    temps = [1.5, 2.0, T_C, 2.5, 3.5]
    labels = ["T = 1.5", "T = 2.0", r"T = T$_c$ ≈ 2.269", "T = 2.5", "T = 3.5"]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    for k, (ax, T, lab) in enumerate(zip(axes, temps, labels)):
        c = simulate(L, T, n_sweeps=1, n_equil=4000, start="hot" if T > T_C else "cold", seed=seed + k)
        ax.imshow(c.state, cmap=SPIN_CMAP, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(f"{lab}\n|m| = {abs(c.magnetisation[-1]):.2f}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(SPINE)
    fig.suptitle(f"Equilibrium spin configurations, L = {L}  (green = up, black = down)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(OUT, "snapshots.png"))
    plt.close(fig)


def fig_equilibration(L=64, n=3000, seed=11):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for T, ls in [(2.0, "-"), (3.0, "-")]:
        for start, color in [("cold", CATEGORICAL[0]), ("hot", CATEGORICAL[1])]:
            c = simulate(L, T, n_sweeps=n, n_equil=0, start=start, seed=seed)
            t = np.arange(1, n + 1)
            axes[0].plot(t, c.energy, color=color, lw=1.2, ls=ls)
            axes[1].plot(t, np.abs(c.magnetisation), color=color, lw=1.2, ls=ls)
        axes[0].hlines(onsager_energy(T), 0.8, n, color=TEXT_2, ls="--", lw=1)
        axes[1].hlines(onsager_magnetisation(T), 0.8, n, color=TEXT_2, ls="--", lw=1)
        axes[0].text(n * 1.25, onsager_energy(T), f"T = {T}", va="center", fontsize=9, color=TEXT_2)
        axes[1].text(n * 1.25, onsager_magnetisation(T), f"T = {T}", va="center", fontsize=9, color=TEXT_2)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(0.8, n * 2.6)
        ax.set_xlabel("Monte Carlo sweeps")
    axes[0].set_title(r"Energy per spin $e(t)$", loc="left")
    axes[1].set_title(r"Magnetisation $|m(t)|$", loc="left")
    axes[0].plot([], [], color=CATEGORICAL[0], label="cold start (all up)")
    axes[0].plot([], [], color=CATEGORICAL[1], label="hot start (random)")
    axes[0].plot([], [], color=TEXT_2, ls="--", lw=1, label="exact equilibrium")
    axes[0].legend(loc="center left")
    fig.suptitle(f"Equilibration from opposite initial conditions (L = {L})", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "equilibration.png"))
    plt.close(fig)


def fig_histogram(L=32, seed=3):
    temps = [2.0, 2.2, T_C, 2.4, 2.8]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, T in enumerate(temps):
        # Wolff samples both +m and -m sectors efficiently, so P(m) is symmetric.
        c = simulate(L, T, n_sweeps=40_000, n_equil=2000, algorithm="wolff", seed=seed + i)
        st = size_style(i, len(temps))
        hist, edges = np.histogram(c.magnetisation, bins=np.linspace(-1, 1, 81), density=True)
        lab = r"$T_c$" if T == T_C else f"{T}"
        ax.plot(0.5 * (edges[1:] + edges[:-1]), hist, color=st["color"], lw=2, label=f"T = {lab}")
    ax.set_xlabel("magnetisation per spin  m")
    ax.set_ylabel("P(m)")
    ax.set_title(f"Order-parameter distribution, L = {L}: spontaneous symmetry breaking", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "m_histogram.png"))
    plt.close(fig)


def fig_hysteresis(L=64, sweeps_per_step=30, seed=5):
    hs = np.concatenate([np.linspace(-1, 1, 81), np.linspace(1, -1, 81)])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    temps = [1.5, 2.0, 2.5, 3.5]
    for i, T in enumerate(temps):
        s = initial_state(L, "cold") * np.int8(-1)
        ms = []
        for k, h in enumerate(hs):
            c = simulate(L, T, n_sweeps=sweeps_per_step, n_equil=0, h=float(h), start=s, seed=seed + 1000 * i + k)
            s = c.state
            ms.append(c.magnetisation[-sweeps_per_step // 2:].mean())
        st = size_style(len(temps) - 1 - i, len(temps))
        ax.plot(hs, ms, color=st["color"], lw=1.8, label=f"T = {T}")
    ax.axhline(0, color=TEXT_2, lw=0.6)
    ax.axvline(0, color=TEXT_2, lw=0.6)
    ax.set_xlabel("external field  h")
    ax.set_ylabel("magnetisation  m")
    ax.set_title(f"Hysteresis (L = {L}, {sweeps_per_step} sweeps per field step)", loc="left")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "hysteresis.png"))
    plt.close(fig)


def gif_quench(L=128, frames=60, seed=1):
    from matplotlib.animation import FuncAnimation, PillowWriter

    temps = [1.5, T_C, 3.5]
    titles = ["T = 1.5 (ordered phase)", r"T = T$_c$ (critical)", "T = 3.5 (disordered)"]
    rng = np.random.default_rng(seed)
    start = initial_state(L, "hot", rng)
    states = [start.copy() for _ in temps]
    # roughly logarithmic time axis so early fast and late slow coarsening both show
    times = np.unique(np.round(np.geomspace(1, 3000, frames)).astype(int))
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
    ims = []
    for ax, st, title in zip(axes, states, titles):
        ims.append(ax.imshow(st, cmap=SPIN_CMAP, vmin=-1, vmax=1, interpolation="nearest"))
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    label = fig.suptitle("", fontsize=11)
    done = [0]

    def update(f):
        target = times[f]
        steps = target - done[0]
        for i, T in enumerate(temps):
            if steps > 0:
                c = simulate(L, T, n_sweeps=steps, n_equil=0, start=states[i], seed=seed + 7 * f + i)
                states[i] = c.state
            ims[i].set_data(states[i])
        done[0] = target
        label.set_text(f"Quench from random spins, L = {L}:  t = {target} sweeps")
        return ims

    anim = FuncAnimation(fig, update, frames=len(times), blit=False)
    anim.save(os.path.join(OUT, "quench.gif"), writer=PillowWriter(fps=8), dpi=80)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-gif", action="store_true")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    apply_style()
    for name, f in [("snapshots", fig_snapshots), ("equilibration", fig_equilibration),
                    ("histogram", fig_histogram), ("hysteresis", fig_hysteresis)]:
        print("making", name, flush=True)
        f()
    if not a.no_gif:
        print("making quench.gif", flush=True)
        gif_quench()
    print("done ->", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
