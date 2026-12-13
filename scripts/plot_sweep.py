"""Figures + critical-point analysis from a temperature sweep.

    python scripts/plot_sweep.py                    # uses data/sweep_metropolis.npz

Produces in figures/:
    observables.png        e, |m|, c_v, chi vs T for every L (+ Onsager)
    binder.png             Binder cumulant crossing -> T_c
    fss_collapse.png       finite-size-scaling data collapse with exact exponents
    fss_peaks.png          chi_max ~ L^(gamma/nu), |m|(T_c) ~ L^(-beta/nu),
                           c_max ~ ln L, T*(L) -> T_c extrapolation
and results/summary.json with the fitted numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from ising import EXPONENTS, T_C, onsager_energy, onsager_magnetisation, onsager_specific_heat  # noqa: E402
from ising.plotting import EXACT, TEXT_2, apply_style, plt, size_style, tc_line  # noqa: E402

ROOT = os.path.join(HERE, "..")


def load(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def peak(T, y, half_width=2):
    """Parabolic refinement of the maximum of y(T) using points around the argmax."""
    i = int(np.argmax(y))
    lo, hi = max(0, i - half_width), min(len(T), i + half_width + 1)
    if hi - lo < 3:
        return float(T[i]), float(y[i])
    c = np.polyfit(T[lo:hi], y[lo:hi], 2)
    if c[0] >= 0:
        return float(T[i]), float(y[i])
    t = -c[1] / (2 * c[0])
    t = float(np.clip(t, T[lo], T[hi - 1]))
    return t, float(np.polyval(c, t))


def crossing(T, u1, u2):
    """Temperature where u1(T) and u2(T) cross (linear interpolation, near T_c)."""
    d = u1 - u2
    mask = (T > T_C - 0.3) & (T < T_C + 0.3)
    Tm, dm = T[mask], d[mask]
    idx = np.where(np.sign(dm[:-1]) != np.sign(dm[1:]))[0]
    if len(idx) == 0:
        return np.nan
    k = idx[np.argmin(np.abs(Tm[idx] - T_C))]
    return float(Tm[k] - dm[k] * (Tm[k + 1] - Tm[k]) / (dm[k + 1] - dm[k]))


def fig_observables(d, outdir):
    T, sizes = d["temps"], d["sizes"]
    Tf = np.linspace(T.min(), T.max(), 600)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True)
    panels = [
        ("e", r"Energy per spin  $\langle e\rangle$", onsager_energy),
        ("m_abs", r"Magnetisation  $\langle|m|\rangle$", onsager_magnetisation),
        ("cv", r"Specific heat  $c_v$", onsager_specific_heat),
        ("chi", r"Susceptibility  $\chi$", None),
    ]
    for ax, (key, title, exact) in zip(axes.flat, panels):
        for i, L in enumerate(sizes):
            st = size_style(i, len(sizes))
            ax.errorbar(T, d[key][i], yerr=d[key + "_err"][i], color=st["color"], marker=st["marker"],
                        ms=3.5, lw=1.2, elinewidth=1, label=f"L = {L}")
        if exact is not None:
            y = exact(Tf)
            if key == "cv":
                y = np.where(np.abs(Tf - T_C) < 0.004, np.nan, y)
            ax.plot(Tf, y, color=EXACT, ls="--", lw=1.4, label=r"exact, $L=\infty$", zorder=5)
        tc_line(ax, T_C, label=(key == "e"))
        ax.set_title(title, loc="left")
        if key == "chi":
            ax.set_yscale("log")
    for ax in axes[1]:
        ax.set_xlabel(r"Temperature  $T\;[J/k_B]$")
    axes[0, 0].legend(loc="upper left", ncol=1)
    fig.suptitle("2D Ising model, Metropolis Monte Carlo: thermodynamics across the phase transition",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "observables.png"))
    plt.close(fig)


def fig_binder(d, outdir):
    T, sizes = d["temps"], d["sizes"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, zoom in zip(axes, [False, True]):
        for i, L in enumerate(sizes):
            st = size_style(i, len(sizes))
            ax.errorbar(T, d["binder"][i], yerr=d["binder_err"][i], color=st["color"], marker=st["marker"],
                        ms=3.5, lw=1.2, label=f"L = {L}")
        tc_line(ax, T_C, label=not zoom)
        ax.axhline(2 / 3, color=TEXT_2, lw=0.8, ls="--")
        ax.set_xlabel(r"$T$")
        if zoom:
            ax.set_xlim(T_C - 0.12, T_C + 0.12)
            ax.set_ylim(0.45, 0.66)
            ax.set_title("Zoom: curves cross at the critical point", loc="left")
        else:
            ax.text(T.min() + 0.02, 2 / 3 + 0.01, "ordered: 2/3", color=TEXT_2, fontsize=8)
            ax.set_title(r"Binder cumulant  $U_4 = 1-\langle m^4\rangle/3\langle m^2\rangle^2$", loc="left")
            ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "binder.png"))
    plt.close(fig)


def fig_collapse(d, outdir):
    T, sizes = d["temps"], d["sizes"]
    nu, beta, gamma = EXPONENTS["nu"], EXPONENTS["beta"], EXPONENTS["gamma"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for i, L in enumerate(sizes):
        st = size_style(i, len(sizes))
        x = (T - T_C) / T_C * L ** (1 / nu)
        kw = dict(color=st["color"], marker=st["marker"], ms=3.5, lw=0, label=f"L = {L}")
        axes[0].plot(x, d["m_abs"][i] * L ** (beta / nu), **kw)
        axes[1].plot(x, d["chi"][i] * L ** (-gamma / nu), **kw)
        axes[2].plot(x, d["binder"][i], **kw)
    axes[0].set_ylabel(r"$\langle|m|\rangle\,L^{\beta/\nu}$")
    axes[1].set_ylabel(r"$\chi\,L^{-\gamma/\nu}$")
    axes[2].set_ylabel(r"$U_4$")
    for ax in axes:
        ax.set_xlim(-8, 8)
        ax.set_xlabel(r"$t\,L^{1/\nu}$,   $t=(T-T_c)/T_c$")
    axes[0].set_title("Magnetisation", loc="left")
    axes[1].set_title("Susceptibility", loc="left")
    axes[2].set_title("Binder cumulant", loc="left")
    axes[0].legend(loc="lower left")
    fig.suptitle(r"Finite-size scaling collapse with exact exponents  ($\nu=1,\ \beta=1/8,\ \gamma=7/4$)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fss_collapse.png"))
    plt.close(fig)


def fit_power(L, y, yerr=None):
    """Fit log y = a + p log L; returns (p, p_err, a)."""
    x, ly = np.log(L), np.log(y)
    w = None if yerr is None else y / np.maximum(yerr, 1e-12)
    (p, a), cov = np.polyfit(x, ly, 1, w=w, cov="unscaled" if w is not None else True)
    return float(p), float(np.sqrt(cov[0, 0])), float(a)


def analyse_and_plot_peaks(d, outdir, save=True):
    T, sizes = d["temps"], d["sizes"].astype(float)
    chi_peaks = np.array([peak(T, d["chi"][i]) for i in range(len(sizes))])
    cv_peaks = np.array([peak(T, d["cv"][i]) for i in range(len(sizes))])
    m_at_tc = np.array([np.interp(T_C, T, d["m_abs"][i]) for i in range(len(sizes))])

    g_nu, g_nu_err, g_a = fit_power(sizes, chi_peaks[:, 1])
    b_nu, b_nu_err, b_a = fit_power(sizes, m_at_tc)
    b_nu = -b_nu
    cv_slope, cv_int = np.polyfit(np.log(sizes), cv_peaks[:, 1], 1)
    # T*(L) = T_c + a L^(-1/nu) with nu = 1  -> linear in 1/L
    (a_shift, tc_chi), cov = np.polyfit(1 / sizes, chi_peaks[:, 0], 1, cov=True)
    tc_chi_err = float(np.sqrt(cov[1, 1]))

    crossings = []
    for i in range(len(sizes) - 1):
        crossings.append({"L1": int(sizes[i]), "L2": int(sizes[i + 1]),
                          "T": crossing(T, d["binder"][i], d["binder"][i + 1])})
    big = [c["T"] for c in crossings[-2:] if np.isfinite(c["T"])]
    tc_binder = float(np.mean(big)) if big else float("nan")

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    Ls = np.geomspace(sizes.min() * 0.8, sizes.max() * 1.25, 50)
    st = size_style(len(sizes) - 2, len(sizes))
    ax = axes[0]
    ax.loglog(sizes, chi_peaks[:, 1], "o", color=st["color"], ms=7, label="data")
    ax.loglog(Ls, np.exp(g_a) * Ls ** g_nu, color=st["color"], lw=1.5,
              label=rf"fit: $\gamma/\nu = {g_nu:.3f}$")
    ax.loglog(Ls, np.exp(g_a) * sizes[-1] ** g_nu * (Ls / sizes[-1]) ** 1.75, color=EXACT, ls="--", lw=1.2,
              label=r"exact: $7/4$")
    ax.set_title(r"Peak susceptibility $\chi_{max}(L)$", loc="left")
    ax.set_xlabel("L")
    ax.legend()

    ax = axes[1]
    ax.loglog(sizes, m_at_tc, "s", color=st["color"], ms=7, label="data")
    ax.loglog(Ls, np.exp(b_a) * Ls ** (-b_nu), color=st["color"], lw=1.5, label=rf"fit: $\beta/\nu = {b_nu:.3f}$")
    ax.loglog(Ls, m_at_tc[-1] * (Ls / sizes[-1]) ** (-0.125), color=EXACT, ls="--", lw=1.2, label=r"exact: $1/8$")
    ax.set_title(r"$\langle|m|\rangle$ at $T_c$", loc="left")
    ax.set_xlabel("L")
    ax.legend()

    ax = axes[2]
    ax.semilogx(sizes, cv_peaks[:, 1], "D", color=st["color"], ms=7, label="data")
    ax.semilogx(Ls, cv_int + cv_slope * np.log(Ls), color=st["color"], lw=1.5,
                label=rf"fit: {cv_slope:.3f} ln L + {cv_int:.2f}")
    ax.semilogx(Ls, cv_int + 2 / np.pi * np.log(1 + np.sqrt(2)) ** 2 * (np.log(Ls) - np.log(sizes[-1]))
                + cv_peaks[-1, 1] - cv_int, color=EXACT, ls="--", lw=1.2,
                label=r"exact slope $\frac{2}{\pi}\ln^2(1+\sqrt{2})=0.495$")
    ax.set_title(r"Peak specific heat: $\alpha = 0$ (log)", loc="left")
    ax.set_xlabel("L")
    ax.legend(fontsize=8)

    ax = axes[3]
    x = 1 / sizes
    ax.plot(x, chi_peaks[:, 0], "o", color=st["color"], ms=7, label=r"$T^*(L)$ of $\chi_{max}$")
    xf = np.linspace(0, x.max() * 1.1, 50)
    ax.plot(xf, tc_chi + a_shift * xf, color=st["color"], lw=1.5,
            label=rf"extrapolated $T_c = {tc_chi:.4f}$")
    ax.axhline(T_C, color=EXACT, ls="--", lw=1.2, label=rf"exact $T_c = {T_C:.4f}$")
    ax.set_xlabel("1 / L")
    ax.set_title(r"Pseudo-critical temperature $T^*(L)$", loc="left")
    ax.legend(fontsize=8)
    fig.suptitle(f"Finite-size scaling at the critical point ({str(d['algorithm']).capitalize()} data)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    if save:
        fig.savefig(os.path.join(outdir, "fss_peaks.png"))
    plt.close(fig)

    return {
        "T_c_exact": T_C,
        "T_c_from_chi_peaks": tc_chi, "T_c_from_chi_peaks_err": tc_chi_err,
        "T_c_from_binder_crossing": tc_binder,
        "binder_crossings": crossings,
        "gamma_over_nu": g_nu, "gamma_over_nu_err": g_nu_err, "gamma_over_nu_exact": 1.75,
        "beta_over_nu": b_nu, "beta_over_nu_err": b_nu_err, "beta_over_nu_exact": 0.125,
        "cv_log_slope": float(cv_slope),
        "cv_log_slope_exact": float(2 / np.pi * np.log(1 + np.sqrt(2)) ** 2),
        "chi_peaks": [{"L": int(L), "T_star": float(t), "chi_max": float(c)}
                      for L, (t, c) in zip(sizes, chi_peaks)],
        "cv_peaks": [{"L": int(L), "T_star": float(t), "cv_max": float(c)} for L, (t, c) in zip(sizes, cv_peaks)],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", nargs="?", default=os.path.join(ROOT, "data", "sweep_metropolis.npz"),
                   help="broad temperature sweep (Metropolis) for the observables figure")
    p.add_argument("--fss", default=os.path.join(ROOT, "data", "sweep_wolff.npz"),
                   help="dense sweep near T_c for Binder / finite-size scaling (falls back to DATA)")
    p.add_argument("--outdir", default=os.path.join(ROOT, "figures"))
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    apply_style()
    d = load(a.data)
    f = load(a.fss) if os.path.exists(a.fss) else d
    fig_observables(d, a.outdir)
    fig_binder(f, a.outdir)
    fig_collapse(f, a.outdir)
    summary = analyse_and_plot_peaks(f, a.outdir)
    summary.update({"fss_algorithm": str(f["algorithm"]), "fss_sweeps": int(f["sweeps"]),
                    "sizes": f["sizes"].tolist()})
    if f is not d:
        # same analysis on the broad Metropolis sweep, to quantify critical slowing down's cost
        m = analyse_and_plot_peaks(d, a.outdir, save=False)
        summary["metropolis_sweep_fits"] = {k: v for k, v in m.items() if not isinstance(v, list)}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}, indent=2))


if __name__ == "__main__":
    main()
