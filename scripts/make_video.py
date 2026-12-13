"""Render the explainer video: a real Metropolis simulation, cooled and re-heated, with captions.

    python scripts/make_video.py            # -> figures/ising_simulation.mp4 + figures/ising_simulation_poster.jpg

Every frame is the actual simulation (no tricks or fields): the lattice is cooled from a hot,
random state through the critical point to the ordered phase, then heated again.
Needs ffmpeg on PATH (or the imageio-ffmpeg package).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from ising import T_C, initial_state, simulate  # noqa: E402
from ising.plotting import BG, GREEN, SPIN_CMAP, TEXT, TEXT_2, apply_style, plt  # noqa: E402

OUT = os.path.join(HERE, "..", "figures")
W, H, FPS, L = 1280, 720, 30, 100

# (start s, end s, T at start, T at end, sweeps per frame, caption, sub-caption)
SCENES = [
    (0, 5, 4.0, 4.0, 1, "Every pixel is\na tiny magnet", "Green points up, black points down. Right now it's hot, so they flip at random."),
    (5, 17, 4.0, T_C, 3, "Cool it down…\n", "Neighbours prefer to point the same way, so patches of agreement start to grow."),
    (17, 25, T_C, T_C, 4, "The tipping\npoint", "At Tc ≈ 2.27, clusters of every size appear, from a few pixels to the whole screen."),
    (25, 32, T_C, 1.5, 15, "Below the tipping point,\norder wins", "Domains swallow each other and one direction takes over: the material is a magnet."),
    (32, 38, 1.5, 3.6, 3, "Heat it again and\nthe order melts", "Thermal jiggling beats the neighbours' agreement. The magnetism is gone."),
    (38, 42, 3.6, 3.6, 1, "The 2D\nIsing model", "Simulated live with the Metropolis Monte Carlo algorithm. Try it yourself in the lab."),
]


def ease(x):
    return x * x * (3 - 2 * x)


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found: install it or `pip install imageio-ffmpeg`")


def main():
    os.makedirs(OUT, exist_ok=True)
    apply_style()
    plt.rcParams["axes.grid"] = False
    total = SCENES[-1][1]
    n_frames = total * FPS

    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([60 / W, 60 / H, 600 / W, 600 / H])
    rng = np.random.default_rng(3)
    state = initial_state(L, "hot", rng)
    im = ax.imshow(state, cmap=SPIN_CMAP, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#1d4a2c")
        sp.set_linewidth(1.5)

    x0 = 720 / W
    cap = fig.text(x0, 640 / H, "", fontsize=28, linespacing=1.15, fontweight="bold", color=TEXT, va="top")
    sub = fig.text(x0, 520 / H, "", fontsize=15, linespacing=1.4, color=TEXT_2, va="top", wrap=True)
    sub._get_wrap_line_width = lambda: 500  # wrap inside the right-hand column (pixels)

    # thermometer
    tax = fig.add_axes([x0, 330 / H, 500 / W, 26 / H])
    tax.set_xlim(1.0, 4.5)
    tax.set_ylim(0, 1)
    tax.axis("off")
    tax.add_patch(plt.Rectangle((1.0, 0.25), 3.5, 0.5, color="#0f2216", lw=0))
    tax.axvline(T_C, color=TEXT_2, lw=1, ls=":")
    tax.text(T_C, 1.25, "Tc", color=TEXT_2, ha="center", fontsize=11)
    tax.text(1.0, -0.9, "cold", color=TEXT_2, fontsize=11)
    tax.text(4.5, -0.9, "hot", color=TEXT_2, fontsize=11, ha="right")
    fill = plt.Rectangle((1.0, 0.25), 0.0, 0.5, color=GREEN, lw=0)
    tax.add_patch(fill)
    tlabel = fig.text(x0, 380 / H, "", fontsize=14, color=TEXT)

    # order-level trace
    max_ = fig.add_axes([x0, 70 / H, 500 / W, 170 / H])
    max_.set_xlim(0, n_frames)
    max_.set_ylim(0, 1.05)
    max_.set_facecolor(BG)
    for s in ("top", "right"):
        max_.spines[s].set_visible(False)
    max_.spines["left"].set_color("#1d4a2c")
    max_.spines["bottom"].set_color("#1d4a2c")
    max_.set_xticks([])
    max_.set_yticks([0, 1])
    max_.set_yticklabels(["none", "full"])
    fig.text(x0, 258 / H, "Order level  |m|", fontsize=14, color=TEXT)
    (trace,) = max_.plot([], [], color=GREEN, lw=2)

    proc = subprocess.Popen(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "slow",
         "-movflags", "+faststart", os.path.join(OUT, "ising_simulation.mp4")],
        stdin=subprocess.PIPE)

    xs, ms = [], []
    poster_frame = int(21 * FPS)
    for f in range(n_frames):
        t = f / FPS
        sc = next(s for s in SCENES if s[0] <= t < s[1]) if t < total else SCENES[-1]
        a0, a1, T0, T1, spf, c, d = sc
        u = (t - a0) / (a1 - a0)
        T = T0 + (T1 - T0) * ease(u)
        chain = simulate(L, T, n_sweeps=spf, n_equil=0, start=state, seed=10_000 + f)
        state = chain.state
        m = abs(chain.magnetisation[-1])
        xs.append(f)
        ms.append(m)

        im.set_data(state)
        # captions fade in/out over 0.4 s at scene boundaries
        alpha = min(1.0, (t - a0) / 0.4, (a1 - t) / 0.4 if sc is not SCENES[-1] else 1.0)
        cap.set_text(c)
        sub.set_text(d)
        cap.set_alpha(max(0.0, alpha))
        sub.set_alpha(max(0.0, alpha))
        fill.set_width(min(T, 4.5) - 1.0)
        tlabel.set_text(f"Temperature  T = {T:.2f}")
        trace.set_data(xs, ms)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        proc.stdin.write(buf.tobytes())
        if f == poster_frame:
            from PIL import Image
            Image.fromarray(buf[..., :3]).save(os.path.join(OUT, "ising_simulation_poster.jpg"), quality=88)
        if f % (5 * FPS) == 0:
            print(f"  {t:4.0f} s / {total} s", flush=True)

    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    size = os.path.getsize(os.path.join(OUT, "ising_simulation.mp4")) / 1e6
    print(f"saved figures/ising_simulation.mp4 ({size:.1f} MB, {total} s) and figures/ising_simulation_poster.jpg")


if __name__ == "__main__":
    main()
