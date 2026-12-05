# make_figs.py -- journal figures for Appendix A (Stages 1-4)
# Run: venv/bin/python make_figs.py [stage4_prefix]   (default prefix fbpc_stage4_v3)
# Writes figs/*.pdf (vector, TrueType fonts embedded) and figs/*.png (300 dpi previews)
import csv, math, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PREFIX = sys.argv[1] if len(sys.argv) > 1 else 'fbpc_stage4_v4'
OUT = 'figs'
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- style
COL, DCOL = 3.5, 7.16                      # IEEE column / two-column widths (in)
INK, INK2, GRID = '#0b0b0b', '#52514e', '#dedcd6'
C1, C2, C3 = '#2a78d6', '#eb6834', '#1baf7a'          # categorical slots 1-3
RAMP = ['#86b6ef', '#3987e5', '#256abf', '#184f95', '#0d366b']   # ordinal blue 250..700
MARK = ['o', 's', '^', 'D', 'v', 'P', 'X']
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'text.color': INK, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.4, 'axes.axisbelow': True,
    'lines.linewidth': 1.1, 'lines.markersize': 3.8, 'legend.frameon': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02, 'figure.dpi': 150,
})

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=300)
    plt.close(fig)
    print('wrote', name)

def ntex(n):
    return r'$\infty$' if n is None else r'$10^{%d}$' % round(math.log10(n))

def panel(ax, s):
    ax.set_title(s, loc='left', fontsize=8, pad=3)

# ---------------------------------------------------------------- Stage 1-3 data
def fnum(s):
    return None if s == '' else float(s)

R = defaultdict(lambda: defaultdict(list))      # (stage,V,k) -> n -> [(M, W, risk, se)]
with open('fbpc_results.csv') as f:
    for r in csv.DictReader(f):
        n = None if r['n'] == '' else int(r['n'])
        M = None if r['M'] == '' else int(r['M'])
        R[(int(r['stage']), int(r['V']), int(r['k']))][n].append(
            (M, float(r['W_bits']), float(r['risk_nats']), float(r['std_err'])))

def dim(V, k):
    return V ** k * (V - 1)

def crossover(rows, floor):
    # smallest W at which the running-best risk reaches 2 x floor (log-interpolated)
    best, prev = float('inf'), None
    for W, L in sorted((W, L) for M, W, L, _ in rows if M is not None):
        best = min(best, L)
        if best <= 2 * floor:
            if prev is None:
                return W
            return prev[0] + (W - prev[0]) * math.log(prev[1] / (2 * floor)) / math.log(prev[1] / best)
        prev = (W, best)
    return float('nan')

def floor_of(rows):
    return [L for M, W, L, _ in rows if M is None][0]

# Fig. 1: Stage 1 storage-sampling curves for V = 2, 4, 8
def fig_stage1():
    fig, axs = plt.subplots(1, 3, figsize=(DCOL, 2.25))
    for ax, V, tag in zip(axs, (2, 4, 8), 'abc'):
        d = dim(V, 0)
        byn = R[(1, V, 0)]
        ns = [100, 1000, 10000, 100000]
        for i, n in enumerate(ns):
            pts = sorted((W, L) for M, W, L, _ in byn[n] if M not in (None,))
            ax.plot(*zip(*pts), color=RAMP[i + 1], marker=MARK[i], ms=2.6, lw=0.9,
                    label=r'$n=$' + ntex(n))
            ax.axhline(d / (2.0 * n), color=RAMP[i + 1], lw=0.6, ls=(0, (4, 2)))
        pts = sorted((W, L) for M, W, L, _ in byn[None] if M not in (None,) and L > 0)
        ax.plot(*zip(*pts), color=INK, lw=1.1, label=r'$n=\infty$')
        # reference slope -2/d through the n = inf tail
        tail = [(W, L) for M, W, L, _ in byn[None] if M is not None and M >= 8 * V]
        W0, L0 = tail[len(tail) // 2]
        ref = lambda w: L0 * 2.0 ** (-2.0 * (w - W0) / d) * 2.2
        xmax = {2: 14, 4: 34, 8: 70}[V]
        Ws = np.array([0.35 * xmax, xmax])
        ax.plot(Ws, ref(Ws), color=INK2, lw=0.8, ls=':')
        ax.set_yscale('log')
        ax.set_xlim(0, xmax)
        if V == 2:
            ax.set_xticks(range(0, 15, 2))
        ax.set_ylim(1e-7 if V == 2 else 1e-6, 1.0)
        ax.set_xlabel(r'stored bits $W$')
        panel(ax, r'(%s) $V=%d$, $d=%d$' % (tag, V, d))
    axs[0].set_ylabel(r'excess rate $L$ (nats/symbol)')
    h, l = axs[0].get_legend_handles_labels()
    h.append(Line2D([], [], color=INK2, lw=0.6, ls=(0, (4, 2)))); l.append(r'floor $d/2n$')
    h.append(Line2D([], [], color=INK2, lw=0.8, ls=':')); l.append(r'slope $-2/d$')
    fig.legend(h, l, loc='upper center', ncol=7, bbox_to_anchor=(0.5, 1.07),
               handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(w_pad=1.0)
    save(fig, 'fig1_stage1_storage_sampling')

# Fig. 2: crossover W_x against (d/2) log2(n/d), all stages
def fig_threshold():
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    keys = [(1, 2, 0), (1, 4, 0), (1, 8, 0), (3, 2, 1), (3, 2, 2), (3, 4, 1), (3, 4, 2)]
    for j, key in enumerate(keys):
        st, V, k = key
        d = dim(V, k)
        xs, ys = [], []
        for n in sorted(x for x in R[key] if x is not None):
            fl = floor_of(R[key][n])
            xs.append(d / 2.0 * math.log2(n / d)); ys.append(crossover(R[key][n], fl))
        ax.plot(xs, ys, ls='none', marker=MARK[j], color=C1 if st == 1 else C2,
                mfc='white' if st == 1 else (C2), mew=0.9, ms=4.2,
                label=r'$d=%d$ (%s)' % (d, 'IID' if st == 1 else 'order-%d' % k))
    lim = np.array([1.5, 400])
    ax.plot(lim, lim, color=INK2, lw=0.8, ls='--', zorder=0)
    ax.text(60, 38, r'$W_\times=\frac{d}{2}\log_2\frac{n}{d}$', color=INK2, fontsize=7,
            rotation=38, rotation_mode='anchor', ha='left', va='top')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel(r'predicted threshold $\frac{d}{2}\log_2(n/d)$ (bits)')
    ax.set_ylabel(r'measured crossover $W_\times$ (bits)')
    ax.legend(loc='upper left', ncol=1, handletextpad=0.3, borderaxespad=0.2, fontsize=6.5)
    save(fig, 'fig2_threshold')

# Fig. 3: dimension check -- storage exponent and sampling floor vs d
def fig_dimension():
    fig, axs = plt.subplots(1, 2, figsize=(DCOL * 0.62, 2.1))
    keys = [(1, 2, 0), (3, 2, 1), (1, 4, 0), (3, 2, 2), (1, 8, 0), (3, 4, 1), (3, 4, 2)]
    for key in keys:
        st, V, k = key
        d = dim(V, k)
        tail = [(W, L) for M, W, L, _ in R[key][None] if M is not None and M >= 8 * V]
        slope = np.polyfit([w for w, l in tail], np.log2([l for w, l in tail]), 1)[0]
        c, mf = (C1, 'white') if st == 1 else (C2, C2)
        axs[0].plot(d, -slope * d / 2.0, marker='o', color=c, mfc=mf, mew=0.9, ls='none')
        for i, n in enumerate(sorted(x for x in R[key] if x is not None)):
            if n / d < 100:
                continue
            fl = floor_of(R[key][n])
            se = [s for M, W, L, s in R[key][n] if M is None][0]
            axs[1].errorbar(d * (1 + 0.06 * (i - 1.5)), fl * 2 * n / d, yerr=se * 2 * n / d,
                            marker='o', color=c, mfc=mf, mew=0.9, ms=3.4, lw=0.7, ls='none',
                            capsize=1.2)
    for ax in axs:
        ax.axhline(1.0, color=INK2, lw=0.8, ls='--', zorder=0)
        ax.set_xscale('log'); ax.set_xlabel(r'dimension $d=V^k(V-1)$')
        ax.set_xticks([1, 2, 3, 4, 7, 12, 48]); ax.set_xticklabels(['1', '2', '3', '4', '7', '12', '48'])
        ax.minorticks_off()
    axs[0].set_ylim(0.9, 1.1); axs[1].set_ylim(0.8, 1.2)
    axs[0].set_ylabel(r'storage slope $/\,(-2/d)$')
    axs[1].set_ylabel(r'sampling floor $/\,(d/2n)$')
    panel(axs[0], r'(a) storage exponent, $n=\infty$')
    panel(axs[1], r'(b) floor, all $n$ with $n/d\geq 100$')
    h = [Line2D([], [], marker='o', color=C1, mfc='white', mew=0.9, ls='none', label='IID (Stage 1)'),
         Line2D([], [], marker='o', color=C2, mfc=C2, ls='none', label='Markov (Stage 3)')]
    axs[0].legend(handles=h, loc='lower left', borderaxespad=0.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, 'fig3_dimension')

# Fig. 4: Stage 2 two-sided check, V = 2
def fig_sandwich():
    S = defaultdict(list)
    with open('fbpc_sandwich.csv') as f:
        for r in csv.DictReader(f):
            S[int(r['n'])].append((int(r['W_bits']), float(r['lower']), float(r['upper']),
                                   float(r['ratio'])))
    fig, axs = plt.subplots(1, 2, figsize=(DCOL * 0.62, 2.15))
    for c, m, n in zip((C1, C2, C3), MARK, sorted(S)):
        W, lo, up, ra = map(np.array, zip(*sorted(S[n])))
        axs[0].plot(W, up, color=c, marker=m, ms=3, lw=1.0, label=r'$n=%d$' % n)
        axs[0].plot(W, lo, color=c, marker=m, ms=3, lw=1.0, ls=(0, (3, 1.5)), mfc='white')
        axs[0].axhline(1.0 / (2 * n), color=c, lw=0.5, ls=':')
        axs[1].plot(W, ra, color=c, marker=m, ms=3, lw=1.0, label=r'$n=%d$' % n)
    axs[0].set_yscale('log'); axs[0].set_ylabel(r'excess rate (nats/symbol)')
    axs[1].set_ylabel('upper / lower'); axs[1].set_ylim(0.9, 3.8)
    axs[1].axhline(1.0, color=INK2, lw=0.8, ls='--', zorder=0)
    for ax in axs:
        ax.set_xlabel(r'stored bits $W$'); ax.set_xticks(range(0, 11, 2))
    h = axs[0].get_legend_handles_labels()[0][:3]
    h += [Line2D([], [], color=INK2, lw=1.0, label='upper (worst case)'),
          Line2D([], [], color=INK2, lw=1.0, ls=(0, (3, 1.5)), label='lower (Bayes)')]
    axs[0].legend(handles=h, loc='upper right', borderaxespad=0.2, fontsize=6.5)
    panel(axs[0], r'(a) bounds on $R^*_{n,0}(W)$, $V=2$')
    panel(axs[1], '(b) ratio')
    fig.tight_layout(w_pad=1.2)
    save(fig, 'fig4_two_sided')

# ---------------------------------------------------------------- Stage 4 data
def load4(prefix):
    full, summ = [], []
    with open(prefix + '.csv') as f:
        for r in csv.DictReader(f):
            full.append({k: float(v) for k, v in r.items()})
    with open(prefix + '_summary.csv') as f:
        for r in csv.DictReader(f):
            summ.append({k: float(v) for k, v in r.items()})
    return full, summ

WIDTH_STYLE = {32: (C1, 'o', r'width 32 ($N\approx2.7\times10^4$)'),
               64: (C2, 's', r'width 64 ($N\approx1.0\times10^5$)')}

# Fig. 5: rate vs total stored bits: network quantization curves vs lattice scheme
def fig_bits_vs_rate(full, summ):
    import fbpc_stage4 as s4                                 # lattice on the same samples
    rs = np.random.RandomState(s4.SEED)
    sources = [s4.make_source(rs) for _ in range(4)]
    fig, axs = plt.subplots(1, 3, figsize=(DCOL, 2.35), sharey=False)
    src = 0
    for ax, n, tag in zip(axs, s4.NS, 'abc'):
        P, pi, x, *_ = s4.data_for(sources, src, n)
        curve, lat_floor = s4.lattice_curve(P, pi, x)
        W, L = zip(*[(w, l) for w, l in curve if w > 0])
        ax.plot(W, L, color=INK, lw=1.1, label='lattice scheme (Stage 3)')
        ax.axhline(s4.D / (2.0 * n), color=INK2, lw=0.7, ls='--')
        ax.text(2.5e6, s4.D / (2.0 * n) * 1.25, r'$d/2n$', color=INK2, fontsize=7, ha='right')
        # gap at the width-32 knee: lattice bits vs network bits for the same rate
        g = [r for r in summ if r['source'] == src and r['n'] == n and r['width'] == 32]
        Wl, Wn = np.median([r['W_lattice'] for r in g]), np.median([r['W_net_knee'] for r in g])
        Lk = np.median([[x['rate_nats'] for x in full if x['source'] == src and x['n'] == n
                         and x['width'] == 32 and x['seed'] == r['seed']
                         and x['b'] == r['knee_b']][0] for r in g])
        ax.annotate('', xy=(Wn, Lk), xytext=(Wl, Lk),
                    arrowprops=dict(arrowstyle='<|-|>', color=INK2, lw=0.7, shrinkA=0,
                                    shrinkB=0, mutation_scale=6))
        e = int(math.floor(math.log10(Wn / Wl)))
        ax.text(math.sqrt(Wl * Wn), Lk * 1.35, r'$\times%.1f\cdot10^{%d}$' % (Wn / Wl / 10 ** e, e),
                color=INK, fontsize=7, ha='center', va='bottom')
        for width in (32, 64):
            c, m, lab = WIDTH_STYLE[width]
            rows = [r for r in full if r['source'] == src and r['n'] == n and r['width'] == width
                    and r['b'] < 32]
            bs = sorted(set(r['b'] for r in rows), reverse=True)
            Wb = [np.median([r['W_net_bits'] for r in rows if r['b'] == b]) for b in bs]
            Lb = [np.median([r['rate_nats'] for r in rows if r['b'] == b]) for b in bs]
            ax.plot(Wb, Lb, color=c, marker=m, ms=3.2, lw=0.9, label=lab)
            for b, w_, l_ in zip(bs, Wb, Lb):
                if b in (2, 4, 8) or (b == 16 and width == 64):
                    ax.annotate(r'%d' % b, (w_, l_), textcoords='offset points',
                                xytext=(3, 3) if width == 64 else (-3, -8),
                                fontsize=6, color=INK2, ha='left' if width == 64 else 'right')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlim(10, 3e6)
        ax.set_ylim(s4.D / (2.0 * n) * 0.4, 1.0)
        ax.set_xlabel(r'stored bits $W$')
        panel(ax, r'(%s) $n=$%s' % (tag, ntex(n)))
    axs[0].set_ylabel(r'excess rate $L(P,Q)$ (nats/symbol)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.07),
               handlelength=1.8, columnspacing=1.6)
    fig.tight_layout(w_pad=0.8)
    save(fig, 'fig5_network_vs_lattice')

def agg(summ, key, n, width):
    v = np.array([r[key] for r in summ if r['n'] == n and r['width'] == width])
    v = v[np.isfinite(v)]
    return np.median(v), v.min(), v.max()

# Fig. 6: Stage 4 summary vs n: efficiency, knee, overhead
def fig_stage4_summary(summ):
    fig, axs = plt.subplots(1, 3, figsize=(DCOL, 2.1))
    ns = sorted(set(r['n'] for r in summ))
    for width in (32, 64):
        c, m, lab = WIDTH_STYLE[width]
        off = 0.94 if width == 32 else 1.06
        for ax, key in zip(axs, ('eff_fp32', 'knee_b', 'overhead')):
            st = [agg(summ, key, n, width) for n in ns]
            med = np.array([s[0] for s in st])
            err = np.array([[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]])
            ax.errorbar(np.array(ns) * off, med, yerr=err, color=c, marker=m, ms=3.6, lw=1.0,
                        capsize=1.5, elinewidth=0.7, label=lab)
    for ax in axs:
        ax.set_xscale('log'); ax.set_xlabel(r'training tokens $n$')
        ax.set_xticks(ns); ax.minorticks_off()
    axs[0].set_yscale('log'); axs[0].axhline(1.0, color=INK2, lw=0.8, ls='--', zorder=0)
    axs[0].set_ylim(0.8, 20)
    axs[0].set_ylabel(r'$L_{\rm FP32}\,/\,(d/2n)$')
    axs[1].set_ylabel(r'knee $b^*$ (bits/weight)')
    axs[1].set_yticks([4, 6, 8, 10]); axs[1].set_ylim(3.5, 11.5)
    axs[2].set_yscale('log'); axs[2].set_ylabel(r'$W_{\rm net}(b^*)\,/\,W_{\rm lattice}$')
    axs[2].set_ylim(3e2, 1e4)
    panel(axs[0], '(a) FP32 efficiency'); panel(axs[1], r'(b) precision knee')
    panel(axs[2], '(c) storage overhead')
    axs[1].legend(loc='upper left', borderaxespad=0.2, fontsize=6.3)
    fig.tight_layout(w_pad=1.0)
    save(fig, 'fig6_stage4_summary')

# Fig. 7: rate inflation vs bits per weight (knee illustration)
def fig_knee(full):
    fig, axs = plt.subplots(1, 2, figsize=(DCOL * 0.62, 2.15), sharey=True)
    ns = sorted(set(r['n'] for r in full))
    for ax, width, tag in zip(axs, (32, 64), 'ab'):
        for i, n in enumerate(ns):
            rows = [r for r in full if r['n'] == n and r['width'] == width and r['b'] < 32]
            bs = sorted(set(r['b'] for r in rows))
            med = [np.median([r['rate_nats'] / r['rate_fp32'] for r in rows if r['b'] == b])
                   for b in bs]
            ax.plot(bs, med, color=RAMP[2 * i if i < 2 else 4], marker=MARK[i], ms=3.2, lw=1.0,
                    label=r'$n=$' + ntex(n))
        ax.axhspan(0.9, 1.1, color=GRID, lw=0, zorder=0)
        ax.axhline(1.0, color=INK2, lw=0.7, ls='--', zorder=0)
        ax.set_yscale('log'); ax.set_ylim(0.6, 300)
        ax.set_xlabel(r'bits per weight $b$'); ax.set_xticks([2, 4, 6, 8, 10, 12, 16])
        panel(ax, '(%s) width %d' % (tag, width))
    axs[0].set_ylabel(r'$L(b)\,/\,L_{\rm FP32}$ (median)')
    axs[0].legend(loc='upper right', borderaxespad=0.2)
    fig.tight_layout(w_pad=0.8)
    save(fig, 'fig7_precision_knee')

if __name__ == '__main__':
    fig_stage1(); fig_threshold(); fig_dimension(); fig_sandwich()
    if os.path.exists(PREFIX + '.csv'):
        full, summ = load4(PREFIX)
        fig_bits_vs_rate(full, summ); fig_stage4_summary(summ); fig_knee(full)
    else:
        print('no Stage 4 results at', PREFIX + '.csv')
