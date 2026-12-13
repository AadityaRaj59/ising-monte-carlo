"""Numba-compiled kernels for the 2D Ising model.

Hamiltonian (J = 1, k_B = 1, periodic boundaries):

    H = - sum_<ij> s_i s_j  -  h sum_i s_i

Two update algorithms are provided:

* Metropolis single-spin flips (the main algorithm of this project).
  One *sweep* = N = L*L attempted flips at randomly chosen sites.
* Wolff cluster flips (zero field only), used as a reference to show
  how cluster algorithms beat critical slowing down. One "sweep" is a
  fixed number ~N/<c> of cluster flips, so that on average N spins flip.
"""

import numpy as np
from numba import njit

METROPOLIS = 0
WOLFF = 1


@njit(cache=True)
def total_energy(s, h=0.0):
    """Total energy E of configuration ``s`` (each bond counted once)."""
    L = s.shape[0]
    bond = 0
    mag = 0
    for i in range(L):
        ip = (i + 1) % L
        for j in range(L):
            jp = (j + 1) % L
            sij = np.int64(s[i, j])
            bond += sij * (s[ip, j] + s[i, jp])
            mag += sij
    return -float(bond) - h * float(mag)


@njit(cache=True)
def total_magnetisation(s):
    """Total magnetisation M = sum_i s_i."""
    L = s.shape[0]
    mag = 0
    for i in range(L):
        for j in range(L):
            mag += np.int64(s[i, j])
    return float(mag)


@njit(cache=True)
def acceptance_table(beta, h):
    """Pre-computed Metropolis acceptance probabilities min(1, exp(-beta dE)).

    Indexed as ``table[(s + 1) // 2, (nn + 4) // 2]`` where ``s`` is the
    current spin and ``nn`` the sum of its 4 neighbours (-4, -2, 0, 2, 4).
    Flipping spin s changes the energy by dE = 2 s (nn + h).
    """
    table = np.empty((2, 5))
    for a in range(2):
        s = 2 * a - 1
        for b in range(5):
            nn = 2 * b - 4
            dE = 2.0 * s * (nn + h)
            table[a, b] = np.exp(-beta * dE) if dE > 0.0 else 1.0
    return table


@njit(cache=True)
def metropolis_sweep(s, table, h, E, M):
    """One Metropolis sweep (N random single-spin flip attempts).

    ``E`` and ``M`` are updated incrementally and returned, so measuring
    observables after every sweep costs nothing extra.
    Returns (E, M, accepted).
    """
    L = s.shape[0]
    N = L * L
    accepted = 0
    for _ in range(N):
        i = np.random.randint(L)
        j = np.random.randint(L)
        si = np.int64(s[i, j])
        nn = (np.int64(s[(i + 1) % L, j]) + s[(i - 1 + L) % L, j]
              + s[i, (j + 1) % L] + s[i, (j - 1 + L) % L])
        p = table[(si + 1) // 2, (nn + 4) // 2]
        if p >= 1.0 or np.random.random() < p:
            s[i, j] = -si
            E += 2.0 * si * (nn + h)
            M -= 2.0 * si
            accepted += 1
    return E, M, accepted


@njit(cache=True)
def wolff_step(s, p_add, stack):
    """Grow and flip one Wolff cluster. Returns the cluster size."""
    L = s.shape[0]
    i = np.random.randint(L)
    j = np.random.randint(L)
    seed = s[i, j]
    s[i, j] = -seed
    stack[0] = i * L + j
    top = 1
    size = 1
    while top > 0:
        top -= 1
        k = stack[top]
        x = k // L
        y = k % L
        for d in range(4):
            if d == 0:
                nx, ny = (x + 1) % L, y
            elif d == 1:
                nx, ny = (x - 1 + L) % L, y
            elif d == 2:
                nx, ny = x, (y + 1) % L
            else:
                nx, ny = x, (y - 1 + L) % L
            if s[nx, ny] == seed and np.random.random() < p_add:
                s[nx, ny] = -seed
                stack[top] = nx * L + ny
                top += 1
                size += 1
    return size


@njit(cache=True)
def run_chain(s, beta, h, n_equil, n_meas, algorithm, seed):
    """Run a Markov chain in place on ``s``.

    Performs ``n_equil`` un-measured sweeps followed by ``n_meas`` measured
    sweeps. Returns per-spin energy and magnetisation time series and the
    Metropolis acceptance ratio (or mean Wolff cluster size / N).
    """
    np.random.seed(seed)
    L = s.shape[0]
    N = L * L
    table = acceptance_table(beta, h)
    p_add = 1.0 - np.exp(-2.0 * beta)
    stack = np.empty(N, np.int64)
    E = total_energy(s, h)
    M = total_magnetisation(s)
    e_series = np.empty(n_meas)
    m_series = np.empty(n_meas)
    stat_num = 0.0
    stat_den = 0.0
    clusters_per_sweep = 1
    if algorithm == WOLFF:
        # Estimate the mean cluster size <c>, then use a FIXED number of
        # clusters per sweep, ~N/<c>. (Stopping once >= N spins have been
        # flipped would make the measurement time depend on the cluster
        # sizes and bias the averages.)
        warm = 200 + n_equil
        tot = 0.0
        for _ in range(warm):
            tot += wolff_step(s, p_add, stack)
        clusters_per_sweep = max(1, int(round(N / (tot / warm))))
        E = total_energy(s, h)
        M = total_magnetisation(s)
    for t in range(n_equil + n_meas):
        if algorithm == METROPOLIS:
            E, M, acc = metropolis_sweep(s, table, h, E, M)
            stat_num += acc
            stat_den += N
        else:
            for _ in range(clusters_per_sweep):
                stat_num += wolff_step(s, p_add, stack)
                stat_den += 1.0
            E = total_energy(s, h)
            M = total_magnetisation(s)
        if t >= n_equil:
            e_series[t - n_equil] = E / N
            m_series[t - n_equil] = M / N
    stat = stat_num / stat_den
    if algorithm == WOLFF:
        stat /= N
    return e_series, m_series, stat
