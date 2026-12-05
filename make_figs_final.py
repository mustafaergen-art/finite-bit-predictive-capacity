# make_figs_final.py -- Figs. 5-7 from the final-checkpoint Stage 4 data
# Run: venv/bin/python make_figs_final.py [--w64-1e6-lr 2.5e-4|1e-4]
# Reads fbpc_stage4_final.csv / _summary.csv, keeps checkpoint == 'final', and writes
# figs/fig5_final_network_vs_lattice, fig6_final_stage4_summary, fig7_final_precision_knee
# (.pdf and 300-dpi .png). Figs 1-4 and the original fig5-7 files are not touched.
import argparse, csv, sys
sys.argv = sys.argv[:1] + ['--'] + sys.argv[1:]   # keep make_figs' PREFIX parsing harmless
import make_figs as mf

ap = argparse.ArgumentParser()
ap.add_argument('--w64-1e6-lr', type=float, default=2.5e-4)
args = ap.parse_args(sys.argv[2:])

def keep(r):
    if r['checkpoint'] != 'final':
        return False
    w, n, lr = int(r['width']), int(float(r['n'])), float(r['lr'])
    if w == 64 and n == 10 ** 6:
        return lr == args.w64_1e6_lr
    return lr == {32: 5e-4, 64: 1e-4}[w]

def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if keep(r):
                rows.append({k: (float(v) if v not in ('', 'None') else float('nan'))
                             for k, v in r.items() if k != 'checkpoint'})
    return rows

full, summ = load('fbpc_stage4_final.csv'), load('fbpc_stage4_final_summary.csv')
_save = mf.save
mf.save = lambda fig, name: _save(fig, name.replace('fig5_', 'fig5_final_')
                                  .replace('fig6_', 'fig6_final_').replace('fig7_', 'fig7_final_'))
mf.fig_bits_vs_rate(full, summ)
mf.fig_stage4_summary(summ)
mf.fig_knee(full)
