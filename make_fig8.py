# make_fig8.py -- Fig. 8: three views of the conjectured capacity (formulas only; no training is run)
# Run: python3 make_fig8.py   (reads fbpc_results.csv if present; writes figs/fig8_capacity_map.pdf and .png)
import csv, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

N_TOKENS = 1e5                        # training tokens n in panels (a) and (b)
EPS = (1e-2, 1e-3, 1e-4)              # target excess rates in panel (a), nats per token
EPS_B = 1e-2                          # target used in panels (b) and (c)
N_C = (1e4, 1e5, 1e6)                 # training sizes in panel (c)
W_MAX = 1e6
W_C = 3e6                             # right edge of panel (c)
# Trained networks of Table 2 (final checkpoint, d = 48): parameters N and median knee b* at
# n = 1e4, 1e5, 1e6.  Their stored bits are taken as N x b*; the 16-bit scales, biases and
# normalization parameters are left out, which does not show at this scale.  The markers show
# the bits each network needs to keep its own FP32 rate (about 6e-3 to 1e-2 at n = 1e4, 1e-3 at
# n = 1e5, 1e-4 at n = 1e6); they are not points of the eps = 1e-2 curves.
NETS = {32: (26756, (6, 7, 8)), 64: (102660, (5, 7, 8))}
D_NETS = 48
# Style of Figs. 1-7 (make_figs.py): STIX serif at 8 pt, IEEE two-column width, same palette.
DCOL = 7.16                                         # IEEE two-column width (in)
INK, INK2, GRID, SHADE = "#0b0b0b", "#52514e", "#dedcd6", "#efeeea"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"        # categorical slots 1-3
SHADES = ("#0d366b", "#256abf", "#86b6ef")          # ordinal blue ramp, dark to light
STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4, "axes.axisbelow": True,
    "lines.linewidth": 1.1, "lines.markersize": 3.8, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType fonts (no Type 3)
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 150,
}

def threshold(d, n=N_TOKENS):
    # storage threshold of Section 3: (d/2) log2(n/d)
    return 0.5 * d * np.log2(n / d)

def capacity(d, eps, n=N_TOKENS):
    # smallest W with (d/n + 2^(-2W/d)) / 2 <= eps.  The constants are fixed by the measurements:
    # the sampling floor is d/(2n), and the risk is twice the floor at W = threshold(d).
    gap = 2 * eps - d / n
    ok = gap > 0
    return np.where(ok, np.maximum(0.5 * d * np.log2(1 / np.where(ok, gap, 1.0)), 0.0), np.inf)

def dim(V, k):
    return V ** k * (V - 1)

def v_at(d, k):
    # alphabet size (as a real number) at which an order-k source has dimension d
    lo, hi = 1.0, d + 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if dim(mid, k) < d else (lo, mid)
    return 0.5 * (lo + hi)

def crossovers(path="fbpc_results.csv", n=100000):
    # measured crossover of the lattice scheme (as in Fig. 2): smallest W at which the
    # best quantized risk falls to twice the sampling floor, log-interpolated
    if not os.path.exists(path):
        print("note: %s not found; the measured points are left out" % path)
        return {}
    groups = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["n"] in ("", "None") or int(float(r["n"])) != n:
                continue
            groups.setdefault((int(r["V"]), int(r["k"])), []).append(
                (r["M"], float(r["W_bits"]), float(r["risk_nats"])))
    out = {}
    for (V, k), pts in groups.items():
        floor = [R for M, W, R in pts if M in ("", "None")][0]
        best, prev = float("inf"), None
        for W, R in sorted((W, R) for M, W, R in pts if M not in ("", "None")):
            best = min(best, R)
            if best <= 2 * floor:
                out[dim(V, k)] = W if prev is None else prev[0] + (W - prev[0]) * (
                    math.log(prev[1] / (2 * floor)) / math.log(prev[1] / best))
                break
            prev = (W, best)
    return out

def approach(lo, wall, m=600):
    # grid from lo to just below the wall: log-spaced points for the low end, merged with points
    # that close in on the wall geometrically; the curve is then drawn along the wall
    return np.unique(np.concatenate([np.logspace(math.log10(lo), math.log10(wall), m, endpoint=False),
                                     wall - (wall - lo) * np.logspace(0, -9, m)]))

def make(path="fbpc_results.csv", outdir="figs"):
    n = N_TOKENS
    with plt.rc_context(STYLE):
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(DCOL, 2.45), layout="constrained")
        b.sharey(a)
        b.tick_params(labelleft=False)

        # (a) stored bits against the source dimension d
        d = np.logspace(0, math.log10(n / 10), 600)
        a.fill_between(d, threshold(d), W_MAX, color=SHADE, lw=0)
        for eps, col in zip(EPS, SHADES):
            wall = 2 * n * eps
            g = approach(1.0, wall)
            a.plot(np.append(g, wall), np.append(capacity(g, eps), W_MAX), color=col, lw=1.1)
            a.text(wall * 1.16, 6e5, r"$\varepsilon=10^{%d}$" % round(math.log10(eps)),
                   rotation=90, va="top", ha="left", color=col, fontsize=7)
        a.plot(d, threshold(d), color=INK, lw=1.3)
        meas = crossovers(path)
        handles = [Line2D([], [], color=INK, lw=1.3, label="threshold"),
                   Line2D([], [], color=SHADES[1], lw=1.1, label=r"capacity $C_\varepsilon$"),
                   Patch(color=SHADE, label="bits do not help")]
        if meas:
            ds = sorted(meas)
            a.plot(ds, [meas[x] for x in ds], "o", ms=3.8, mfc="white", mec=INK, mew=0.9, zorder=5,
                   clip_on=False)                # the d = 1 point sits on the left axis
            handles.insert(1, Line2D([], [], ls="", marker="o", ms=3.8, mfc="white", mec=INK, mew=0.9,
                                     label="measured"))
        a.legend(handles=handles, loc="lower right", handlelength=1.4, labelspacing=0.25, borderaxespad=0.2)
        a.set(xscale="log", yscale="log", xlim=(1, n / 10), ylim=(1, W_MAX),
              xlabel=r"source dimension $d$", ylabel=r"stored bits $W$")
        a.set_title(r"(a) $n=10^{5}$", loc="left", pad=3)

        # (b) the same curves against the alphabet size V, for orders k = 0, 1, 2
        for k, col in zip((0, 1, 2), (C1, C2, C3)):
            v_wall = v_at(2 * n * EPS_B, k)
            V = approach(2.0, v_wall)
            b.plot(np.append(V, v_wall), np.append(capacity(dim(V, k), EPS_B), W_MAX), color=col, lw=1.1)
            b.text(v_wall * 1.16, 6e5, r"$k=%d$" % k, rotation=90, va="top", ha="left", color=col, fontsize=7)
            V = np.logspace(math.log10(2), math.log10(v_at(n / 10, k)), 400)
            b.plot(V, threshold(dim(V, k)), color=col, lw=0.9, ls="--")
        b.legend(handles=[Line2D([], [], color=INK, lw=1.1, label=r"capacity $C_\varepsilon$"),
                          Line2D([], [], color=INK, lw=0.9, ls="--", label="threshold")],
                 loc="lower right", handlelength=1.8, labelspacing=0.25, borderaxespad=0.2)
        b.set(xscale="log", xlim=(2, 5000), xlabel=r"alphabet size $V$")
        b.set_title(r"(b) $n=10^{5}$, $\varepsilon=10^{-2}$", loc="left", pad=3)

        # (c) the largest source a W-bit model can learn, for three training sizes
        for nn, col in zip(N_C, SHADES[::-1]):
            top = 2 * nn * EPS_B
            g = approach(1.0, top)
            c.plot(np.append(capacity(g, EPS_B, nn), W_C), np.append(g, top), color=col, lw=1.1)
            c.text(2e6, top * 1.25, r"$n=10^{%d}$" % round(math.log10(nn)), ha="right", va="bottom",
                   color=col, fontsize=7)
        first = min(N * bs[0] for N, bs in NETS.values())
        c.plot([float(capacity(np.array([float(D_NETS)]), EPS_B, N_C[0])[0]), first], [D_NETS, D_NETS],
               color=INK2, lw=0.7, ls=":")
        for (width, (N, bs)), mk in zip(sorted(NETS.items()), ("o", "s")):
            c.plot([N * bstar for bstar in bs], [D_NETS] * len(bs), mk, ms=3.8, mfc="none", mec=INK, mew=0.7,
                   zorder=5)                     # one marker per training size; they nearly coincide
        c.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.8, mfc="none", mec=INK, mew=0.7, label="width 32"),
                          Line2D([], [], ls="", marker="s", ms=3.8, mfc="none", mec=INK, mew=0.7, label="width 64")],
                 title=r"trained networks, $d=48$", title_fontsize=7, loc="lower right",
                 handlelength=1.0, labelspacing=0.25, borderaxespad=0.2)
        c.set(xscale="log", yscale="log", xlim=(1, W_C), ylim=(1, 1e5),
              xlabel=r"stored bits $W$", ylabel=r"largest source dimension $d$")
        c.set_title(r"(c) $\varepsilon=10^{-2}$", loc="left", pad=3)

        os.makedirs(outdir, exist_ok=True)
        fig.savefig(os.path.join(outdir, "fig8_capacity_map.pdf"))
        fig.savefig(os.path.join(outdir, "fig8_capacity_map.png"), dpi=300)
        return fig, (a, b, c), meas

if __name__ == "__main__":
    make()
