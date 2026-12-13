# Monte Carlo Simulation of the 2D Ising Model

A fast and validated study of the 2D Ising ferromagnet using the **Metropolis algorithm**. It measures
energy, magnetisation, specific heat, susceptibility and the Binder cumulant across the phase
transition, and extracts the **critical temperature and critical exponents** by finite-size scaling.
Every result is checked against exact solutions: Onsager's infinite-lattice solution and brute-force
enumeration of small lattices.

**Live site: [ising-monte-carlo.vercel.app](https://ising-monte-carlo.vercel.app)** · theory page, simulation video and interactive lab

<p align="center"><img src="figures/quench.gif" width="720" alt="Quench from random spins at three temperatures"></p>

| Task | Where |
|---|---|
| Implement the Metropolis algorithm | [`ising/core.py`](ising/core.py): Numba-compiled, ~20 M spin flips/s |
| Simulate the 2D Ising model | [`ising/simulation.py`](ising/simulation.py), [`scripts/run_sweep.py`](scripts/run_sweep.py) |
| Investigate magnetisation and energy | [`ising/analysis.py`](ising/analysis.py): ⟨e⟩, ⟨\|m\|⟩, c<sub>v</sub>, χ, U<sub>4</sub> with honest error bars |
| Study how behaviour changes with temperature | [`scripts/plot_sweep.py`](scripts/plot_sweep.py), [`scripts/explore.py`](scripts/explore.py), [`scripts/dynamics.py`](scripts/dynamics.py) |
| Explain it and play with it | [`index.html`](index.html): plain-language theory page with a simulation video, plus the interactive lab |

---

## 1. The model

Spins $s_i = \pm 1$ sit on an $L\times L$ square lattice with periodic boundaries:

$$
H = -J\sum_{\langle ij\rangle} s_i s_j \;-\; h\sum_i s_i , \qquad J = k_B = 1 .
$$

In zero field the model has a continuous phase transition at Onsager's exact critical temperature

$$
T_c = \frac{2}{\ln(1+\sqrt 2)} \approx 2.269185 .
$$

Below $T_c$ the up/down symmetry is spontaneously broken and $|m| > 0$. Above it the spins are
disordered.

## 2. The Metropolis algorithm

We want configurations distributed as $P(s) \propto e^{-H(s)/T}$. The Metropolis Markov chain does
this:

1. Pick a random site $i$.
2. Compute the energy change of flipping it: $\Delta E = 2 s_i\left(\sum_{j\in nn(i)} s_j + h\right)$.
3. Accept the flip with probability $\min(1, e^{-\Delta E/T})$.

The acceptance rule satisfies **detailed balance**, $P(s)\,W(s\to s') = P(s')\,W(s'\to s)$. Together
with ergodicity, this means the chain converges to the Boltzmann distribution. One **sweep** is
$N = L^2$ attempted flips.

Implementation details that matter:

* **Lookup table.** $\Delta E$ takes only 10 possible values, so the acceptance probabilities
  $e^{-\Delta E/T}$ are pre-computed once per temperature. This is tested directly for detailed
  balance (`test_acceptance_table_detailed_balance`).
* **Incremental bookkeeping.** $E$ and $M$ are updated with each accepted flip, so measuring after
  every sweep is free. A test checks this against a full recomputation.
* **Numba JIT.** About 20 million spin-flip attempts per second per core. Temperatures run in
  parallel across all cores.
* **Wolff cluster algorithm** ([`core.py`](ising/core.py)) is included only as a reference, to show
  critical slowing down (section 6). A Wolff "sweep" is a *fixed* number $\approx N/\langle c\rangle$
  of cluster flips. Stopping once $\ge N$ spins have flipped would make the measurement times
  depend on the cluster sizes and bias the averages. I found this bug by testing against exact
  enumeration.

## 3. Measurements and error analysis

Per spin, with $\beta = 1/T$:

| Observable | Estimator |
|---|---|
| energy | $\langle e\rangle$ |
| magnetisation | $\langle \lvert m\rvert\rangle$ (on a finite lattice $\langle m\rangle = 0$ by symmetry) |
| specific heat | $c_v = N\beta^2\left(\langle e^2\rangle - \langle e\rangle^2\right)$ |
| susceptibility | $\chi = N\beta\left(\langle m^2\rangle - \langle \lvert m\rvert\rangle^2\right)$ |
| Binder cumulant | $U_4 = 1 - \dfrac{\langle m^4\rangle}{3\langle m^2\rangle^2}$ |

Successive sweeps are **correlated**, so naive error bars are too small. The analysis in
[`ising/analysis.py`](ising/analysis.py) uses two tools:

* **Integrated autocorrelation time** $\tau_{int}$, computed from an FFT autocorrelation with Sokal's
  automatic windowing. It is validated on an AR(1) process with known $\tau$.
* **Blocked jackknife** errors for every observable, including the non-linear ones
  ($c_v$, $\chi$, $U_4$).

Each temperature is equilibrated from a cold start (all spins up) below $T_c$ and from a hot start
(random spins) above it.

## 4. Validation against exact results

`python -m pytest -q` runs 22 tests. The key ones:

* **Exact enumeration** of all $2^{16}$ states of a $4\times4$ lattice gives exact $\langle e\rangle$,
  $\langle|m|\rangle$, $c_v$ and $\chi$. Both algorithms match within 5σ at $T = 1.8$, $T_c$ and
  $3.2$, and also in a field $h = 0.3$.
* **Onsager.** On a 48×48 lattice at $T = 1.8$, $e$ and $|m|$ agree with the exact infinite-lattice
  values to better than $3\times10^{-3}$.
* The exact $c_v(T)$ formula is checked against a numerical derivative of the exact $u(T)$.

## 5. Results: how behaviour changes with temperature

### 5.1 Headline numbers

| Quantity | Monte Carlo | Exact | Method |
|---|---|---|---|
| Critical temperature $T_c$ | **2.2694** | 2.26919 | Binder-cumulant crossing (L = 32, 64, 128) |
| $T_c$ (independent estimate) | 2.2710 ± 0.0007 | 2.26919 | extrapolate $T^*(L)$ of $\chi_{max}$, $L\to\infty$ |
| $\gamma/\nu$ | **1.752 ± 0.008** | 7/4 = 1.75 | $\chi_{max} \sim L^{\gamma/\nu}$ |
| $\beta/\nu$ | **0.123** | 1/8 = 0.125 | $\langle\lvert m\rvert\rangle_{T_c} \sim L^{-\beta/\nu}$ |
| $c_{max}$ vs $\ln L$ slope | **0.489** | $\tfrac{2}{\pi}\ln^2(1+\sqrt2)=0.495$ | $\alpha = 0$: logarithmic divergence |
| dynamic exponent $z$ (Metropolis) | **2.03** | ≈ 2.17 (literature) | $\tau_{int} \sim L^z$ at $T_c$ |
| dynamic exponent $z$ (Wolff) | **0.27** | ≈ 0.25 (literature) | same |

Accuracy away from $T_c$, using Metropolis with L = 128 and 50 000 sweeps:

| T | ⟨e⟩ MC | ⟨e⟩ Onsager | ⟨\|m\|⟩ MC | ⟨\|m\|⟩ Yang | acceptance |
|---|---|---|---|---|---|
| 1.5 | −1.95113 ± 0.00004 | −1.95112 | 0.98651 ± 0.00001 | 0.98650 | 1.3 % |
| 2.0 | −1.74562 ± 0.00015 | −1.74556 | 0.91122 ± 0.00012 | 0.91132 | 7.9 % |
| 3.0 | −0.81741 ± 0.00013 | −0.81731 | 0.021 (finite-size, → 0) | 0 | 46 % |

All values agree with the exact infinite-lattice results within about 1σ. Full numbers are in
[`results/summary.json`](results/summary.json) and [`results/dynamics.json`](results/dynamics.json).

### 5.2 Energy, magnetisation, specific heat and susceptibility vs temperature

![observables](figures/observables.png)

* **Energy.** $\langle e\rangle$ rises smoothly from the ground state $-2$ towards $0$. The
  inflection is steepest at $T_c$, where the exact value is $-\sqrt2$. Data for L ≥ 32 sits on
  Onsager's curve.
* **Magnetisation.** Below $T_c$, $\langle|m|\rangle$ follows Yang's exact
  $(1-\sinh^{-4}(2/T))^{1/8}$. Above $T_c$ it should vanish. On a finite lattice it doesn't, and the
  tail shrinks as $L^{-1}$ with system size. This is the finite-size rounding of a true
  singularity.
* **Specific heat and susceptibility** peak near $T_c$. The peaks grow with L and shift towards
  $T_c$: the fingerprint of a continuous phase transition. $c_v$ follows the exact curve away from
  the peak.

### 5.3 What the spins are doing

![snapshots](figures/snapshots.png)

Below $T_c$, one domain fills the lattice with small thermal islands. At $T_c$, clusters appear
**on every length scale** (scale invariance, a diverging correlation length). Above $T_c$, the
correlated patches shrink until the lattice looks like noise.

![P(m)](figures/m_histogram.png)

The distribution of the order parameter shows **spontaneous symmetry breaking** directly. It has
two sharp peaks at $\pm m_0$ below $T_c$, broad flat shoulders at $T_c$, and a single Gaussian
centred on 0 above it. This P(m) is sampled with Wolff, because Metropolis almost never tunnels
between the $+m$ and $-m$ states on a 32×32 lattice below $T_c$.

![equilibration](figures/equilibration.png)

Hot and cold starts converge to the same equilibrium, which is the dashed exact value. At T = 2.0
the hot start first forms competing domains, and it takes about 10³ sweeps for one to win. This is
why the first 10⁴ sweeps of every run are discarded.

![hysteresis](figures/hysteresis.png)

Sweeping a field $h$ back and forth gives hysteresis loops below $T_c$: a metastable magnetised
state survives until nucleation flips it. The loops close as $T$ rises. Above $T_c$, $m(h)$ is a
smooth single-valued paramagnetic curve. (The small loop at T = 2.5 is *dynamic* hysteresis from
the finite sweep rate, not equilibrium physics.)

### 5.4 Locating the critical point: finite-size scaling

A finite lattice cannot have a true singularity. The trick is to use how observables change with
L. Near $T_c$ they obey scaling forms such as
$\chi = L^{\gamma/\nu}\,\tilde\chi\!\left(tL^{1/\nu}\right)$ with $t = (T-T_c)/T_c$.

![binder](figures/binder.png)

The **Binder cumulant** $U_4$ is dimensionless, so at $T_c$ it is independent of L and all the
curves cross at one point. The pairwise crossings are at 2.2645 (8/16), 2.2693 (16/32),
2.2699 (32/64) and 2.2689 (64/128). They converge to the exact 2.26919 to 4 significant figures.

![fss peaks](figures/fss_peaks.png)

![collapse](figures/fss_collapse.png)

With the exact exponents, data from five lattice sizes (a factor of 256 in N) **collapse onto
single universal curves**. This is direct visual evidence that the 2D Ising transition is in the
universality class Onsager solved.

> **Why the finite-size-scaling data uses Wolff.** The same analysis on the 50 000-sweep
> Metropolis sweep gives $\gamma/\nu = 1.66 \pm 0.07$ and a Binder crossing of 2.260. This is
> correct in spirit but noisy, because of the problem in 5.5. All finite-size-scaling figures
> therefore use a dense sweep near $T_c$ (61 temperatures, spacing 0.01, 20 000 sweeps) made with
> the Wolff algorithm. It runs in the same code and is validated against the same exact
> enumeration. Metropolis remains the method for everything else.

### 5.5 Critical slowing down

![autocorrelation](figures/autocorrelation.png)

At $T_c$ the Metropolis autocorrelation time grows as $\tau \sim L^{z}$ with $z \approx 2$. On a
128×128 lattice it needs about **3 000 sweeps per independent measurement**. Single-spin flips
cannot efficiently rearrange the huge critical clusters. The Wolff algorithm flips those clusters
whole and needs about **2 sweeps**. This is why error bars near $T_c$ need an autocorrelation
analysis, and why cluster algorithms exist.

## 6. The website: theory page and interactive lab

[`index.html`](index.html) is the project's front page, a minimal green-on-black site in plain HTML,
CSS and JavaScript with no build step and no libraries. It has two views:

**Theory**, written for someone with no physics background:

* The question the project answers, in everyday language ("how does a magnet decide which way to
  point?").
* **A 56-second film** ([`figures/ising_film.mp4`](figures/ising_film.mp4)): a 3D view of the lattice,
  from one spin to 65 536, through cooling, the tipping point, the Binder crossing and the live lab.
  The lattices are simulated with the Metropolis and Wolff rules; the five close-up spins at the
  start are staged, and the title forms under an applied field shaped like the letters.
  A one-click **Film / Real simulation** switch under the video swaps in
  [`figures/ising_simulation.mp4`](figures/ising_simulation.mp4). Every frame of that one is this
  project's own Metropolis run on 10 000 spins, rendered by [`scripts/make_video.py`](scripts/make_video.py).
* **Three live mini-lattices** running side by side at cold, critical and hot temperatures.
* What we built, why it matters (magnetic storage, phase transitions, the AI models behind the
  2024 Nobel Prize in Physics, optimisation and annealing, Monte Carlo methods in general, models of
  crowds and neurons), and how we know the simulation is right.
* Jargon words have dotted underlines; hover over them for a one-line definition.

**Lab**: the live simulator, temperature scan, results gallery, method and commands.

* **Live simulator.** Metropolis or Wolff runs in the browser. You set temperature and field with
  sliders, pick a lattice from 32² to 256², and read running averages of $e$, $|m|$, $c_v$ and $\chi$
  next to Onsager's exact values, with live energy and magnetisation traces.
  Keyboard: `Space` pauses or plays, `R` randomises.
* **Temperature scan.** One click heats the lattice from T = 1.5 to 3.5. At each temperature it
  equilibrates, measures, and plots the point on the exact $|m|(T)$, $e(T)$ and $c_v(T)$ curves.
* **Results** with every figure; click one to enlarge it. **Method** and **Run it**, with a Copy
  button.

Moving between the views plays a **spin-flip wave**. A grid of spins flips outward from wherever
you clicked, covers the screen, and the new view comes into focus underneath as the wave clears.
It falls back to an instant switch under `prefers-reduced-motion`. **Every tab and control has a
short description** that appears on hover or keyboard focus. The lab pauses itself while you're on
the theory page, and the video plays only while it's on screen.

It is deployed at **https://ising-monte-carlo.vercel.app** (redeploy with `npx vercel deploy --prod`; `vercel.json` marks it as a static site and `.vercelignore` uploads only the website files). You can also open it straight from the repository. Files:
`index.html`, `css/app.css`, `js/lab.js` (simulator), `js/app.js` (routing, transition,
descriptions, theory animations).

## 7. Run it yourself

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

python -m pytest -q                                   # 22 tests, ~10 s
python scripts/run_sweep.py --quick                   # smoke run, ~10 s
python scripts/run_sweep.py --sizes 8 16 32 64 128 --sweeps 50000 --equil 10000   # Metropolis, ~13 min on 8 cores
python scripts/run_sweep.py --algorithm wolff --sizes 8 16 32 64 128 --tmin 2.1 --tmax 2.7 --n-temps 61 --n-dense 0 --sweeps 20000 --equil 2000   # dense FSS data, ~16 min
python scripts/plot_sweep.py                          # observables, Binder, FSS figures + results/summary.json
python scripts/explore.py                             # snapshots, P(m), hysteresis, equilibration, GIF
python scripts/dynamics.py                            # Metropolis vs Wolff autocorrelation (--replot: restyle only)
python scripts/make_video.py                          # 42 s real-simulation video (needs ffmpeg)
```

Open `index.html` in any browser for the interactive lab.

Library use:

```python
from ising import simulate, measure, onsager_energy
chain = simulate(L=64, T=2.0, n_sweeps=20_000, n_equil=5_000, seed=1)
obs = measure(chain.energy, chain.magnetisation, chain.T, chain.N)
print(f"e = {obs['e']:.5f} ± {obs['e_err']:.5f}   exact {onsager_energy(2.0):.5f}")
```

## Project layout

```
ising/          core.py (Numba kernels) · simulation.py · analysis.py · exact.py · plotting.py
scripts/        run_sweep.py · plot_sweep.py · explore.py · dynamics.py · make_video.py
tests/          test_ising.py
index.html      website: theory page + interactive lab (no dependencies)
css/, js/       site styles; lab.js (simulator), app.js (routing, transition, descriptions)
data/           sweep_metropolis.npz, sweep_wolff.npz (raw sweep results)
figures/        all figures in this README
results/        summary.json, dynamics.json (fitted numbers), dynamics_raw.npz
```

## References

* L. Onsager, *Phys. Rev.* **65**, 117 (1944). C. N. Yang, *Phys. Rev.* **85**, 808 (1952).
* N. Metropolis, A. Rosenbluth, M. Rosenbluth, A. Teller, E. Teller, *J. Chem. Phys.* **21**, 1087 (1953).
* U. Wolff, *Phys. Rev. Lett.* **62**, 361 (1989).
* K. Binder, *Z. Phys. B* **43**, 119 (1981).
* A. E. Ferdinand and M. E. Fisher, *Phys. Rev.* **185**, 832 (1969).
* M. E. J. Newman and G. T. Barkema, *Monte Carlo Methods in Statistical Physics* (OUP, 1999).
* A. D. Sokal, *Monte Carlo Methods in Statistical Mechanics: Foundations and New Algorithms* (1996).
