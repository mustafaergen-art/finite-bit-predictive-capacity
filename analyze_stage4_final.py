# analyze_stage4_final.py -- merge the Stage 4 both-checkpoint runs and summarize them
# Run: venv/bin/python analyze_stage4_final.py   (after run_stage4_final.sh; reads stage4_final_parts/)
# Writes fbpc_stage4_final.csv, fbpc_stage4_final_summary.csv, stage4_final_run.log,
# and prints the tables used in HANDOFF_stage4_v4.md (also saved to stage4_final_tables.md).
import csv, math, os, sys
import numpy as np

D = 48
NS = [10 ** 4, 10 ** 5, 10 ** 6]
ND = {32: 557.4, 64: 2138.75}
MAIN_LR = {32: 5e-4, 64: 1e-4}

def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def num(r):
    out = {}
    for k, v in r.items():
        try:
            out[k] = float(v) if v not in ('', 'None') else float('nan')
        except ValueError:
            out[k] = v
    return out

# ---------------------------------------------------------------- merge
def merge():
    hdr, full, summ, logs, tags = None, [], [], [], []
    for tag in ('main', 'lr25'):
        for n in NS:
            for si in range(3):
                p = 'stage4_final_parts/%s_src%d_n%d.csv' % (tag, si, n)
                if not os.path.exists(p.replace('.csv', '.done')):
                    continue
                with open(p) as f:
                    rd = csv.reader(f); h = next(rd); full += [r for r in rd]
                with open(p.replace('.csv', '_summary.csv')) as f:
                    rd = csv.reader(f); hs = next(rd); summ += [r for r in rd]
                logs.append(open(p.replace('.csv', '.log')).read())
                tags.append('%s src %d n=%d' % (tag, si, n))
                hdr = (h, hs)
    with open('fbpc_stage4_final.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(hdr[0])
        ck = hdr[0].index('checkpoint')
        w.writerows(sorted(full, key=lambda r: (float(r[-1]) != MAIN_LR[int(r[2])], int(r[0]),
                                                int(r[1]), -int(r[2]), int(r[3]), r[ck],
                                                -int(float(r[5])))))
    with open('fbpc_stage4_final_summary.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(hdr[1])
        ck = hdr[1].index('checkpoint')
        w.writerows(sorted(summ, key=lambda r: (float(r[-1]) != MAIN_LR[int(r[2])], int(r[0]),
                                                int(r[1]), -int(r[2]), int(r[3]), r[ck])))
    with open('stage4_final_run.log', 'w') as f:
        for tag, lg in zip(tags, logs):
            f.write('===== %s =====\n%s\n' % (tag, lg))

# ---------------------------------------------------------------- analysis
def mmm(v, fmt='{:.2f}'):
    v = [x for x in v if np.isfinite(x)]
    if not v:
        return '-'
    return (fmt + ' (' + fmt + '–' + fmt + ')').format(np.median(v), min(v), max(v))

def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.polyfit(x, y, 1)[0] if len(set(x)) > 1 else float('nan')

def main():
    merge()
    S = [num(r) for r in read('fbpc_stage4_final_summary.csv')]
    out = []
    p = out.append
    groups = [('main', lambda r: r['lr'] == MAIN_LR[int(r['width'])]),
              ('lr25', lambda r: r['lr'] == 2.5e-4)]

    # reproduction vs v3 / earlier lr25 rerun
    v3 = {(int(float(r['source'])), int(float(r['n'])), int(r['width']), int(r['seed'])): num(r)
          for r in read('fbpc_stage4_v3_summary.csv')}
    old25 = {}
    for si in range(3):
        for r in read('fbpc_stage4_w64lr25_src%d_summary.csv' % si):
            r = num(r)
            old25[(int(r['source']), int(r['n']), int(r['width']), int(r['seed']))] = r
    p('## Reproduction check (FP32 rates, relative difference new vs old)\n')
    p('| comparison | models | best-val max | best-val median | final max | final median | best-val knee identical | best step identical | rates equal to 1e-6 | signed rel. diff, 5th / 50th / 95th pct |')
    p('|---|---|---|---|---|---|---|---|---|---|')
    for name, ref, sel in (('main vs fbpc_stage4_v3', v3, groups[0][1]),
                           ('LR 2.5e-4 vs fbpc_stage4_w64lr25', old25, groups[1][1])):
        db, df, kn, m, sg, bs = [], [], 0, 0, [], 0
        for r in S:
            if r['checkpoint'] != 'bestval' or not sel(r):
                continue
            k = (int(r['source']), int(r['n']), int(r['width']), int(r['seed']))
            o = ref[k]
            sg.append(r['rate_fp32'] / o['rate_fp32'] - 1)
            sg.append(r['rate_final_fp32'] / o['rate_final_fp32'] - 1)
            bs += r['best_step'] == o['best_step']
            db.append(abs(r['rate_fp32'] / o['rate_fp32'] - 1))
            df.append(abs(r['rate_final_fp32'] / o['rate_final_fp32'] - 1))
            kn += (r['knee_b'] == o['knee_b']) or (math.isnan(r['knee_b']) and math.isnan(o['knee_b']))
            m += 1
        if not m:
            continue
        p('| %s | %d | %.2e | %.2e | %.2e | %.2e | %d/%d | %d/%d | %d/%d | %+.3f / %+.3f / %+.3f |' % (
            name, m, max(db), np.median(db), max(df), np.median(df), kn, m, bs, m,
            sum(a < 1e-6 for a in db + df), 2 * m, *np.percentile(sg, [5, 50, 95])))
    p('')

    for gname, sel in groups:
        p('## Results: %s\n' % ('v3 learning rates (width 64: 1e-4, width 32: 5e-4)'
                                 if gname == 'main' else 'width 64, n = 1e6, LR 2.5e-4'))
        p('| n | width | ckpt | eff FP32 | Laplace eff | knee b* median (min–max) [9 values] | overhead | '
          'overhead/(N/d) | entropy-coding saving | no knee | knee rate < lattice floor |')
        p('|---|---|---|---|---|---|---|---|---|---|---|')
        for n in NS:
            for width in (32, 64):
                for ck in ('bestval', 'final'):
                    g = [r for r in S if sel(r) and r['n'] == n and r['width'] == width
                         and r['checkpoint'] == ck]
                    if not g:
                        continue
                    ov = [r['overhead'] for r in g]
                    sav = [1 - r['overhead_comp'] / r['overhead'] for r in g
                           if np.isfinite(r['overhead'])]
                    nok = sum(math.isnan(r['knee_b']) for r in g)
                    nol = sum((not math.isnan(r['knee_b'])) and math.isnan(r['W_lattice'])
                              for r in g)
                    kb = mmm([r['knee_b'] for r in g], '{:g}') + ' [' + ','.join(
                        '–' if math.isnan(r['knee_b']) else str(int(r['knee_b'])) for r in g) + ']'
                    p('| %.0e | %d | %s | %s | %s | %s | %s | %s | %s | %d | %d |' % (
                        n, width, ck, mmm([r['eff_fp32'] for r in g]),
                        mmm([r['laplace_eff'] for r in g]), kb, mmm(ov, '{:.0f}'),
                        mmm([o / ND[width] for o in ov]),
                        mmm([100 * s for s in sav], '{:.1f}') + ' %', nok, nol))
        p('')
        if gname == 'lr25':
            continue
        # slopes
        p('### Log-log slope of FP32 rate vs n (fit over all seeds; prediction -1)\n')
        p('| width | ckpt | source 0 | source 1 | source 2 | pooled |')
        p('|---|---|---|---|---|---|')
        for width in (32, 64):
            for ck in ('bestval', 'final'):
                g = [r for r in S if sel(r) and r['width'] == width and r['checkpoint'] == ck]
                ss = [slope([math.log10(r['n']) for r in g if r['source'] == si],
                            [math.log10(r['rate_fp32']) for r in g if r['source'] == si])
                      for si in range(3)]
                pool = slope([math.log10(r['n']) for r in g], [math.log10(r['rate_fp32']) for r in g])
                p('| %d | %s | %.2f | %.2f | %.2f | %.2f |' % (width, ck, *ss, pool))
        p('')
        p('### Knee slope, bits per decade of n (models with a knee; prediction 1.66)\n')
        p('Slope of a least-squares line through all models; in brackets the mean knee at n = 1e4→1e5→1e6.\n')
        p('| ckpt | width 32 | width 64 | pooled |')
        p('|---|---|---|---|')
        mixsel = lambda r: (r['lr'] == 2.5e-4) if (r['width'] == 64 and r['n'] == 1e6) else sel(r)
        for lab, sl in (('', sel), (' (width 64, n=1e6 at LR 2.5e-4)', mixsel)):
            for ck in ('bestval', 'final'):
                vals = []
                for width in (32, 64, None):
                    g = [r for r in S if sl(r) and r['checkpoint'] == ck
                         and (width is None or r['width'] == width) and not math.isnan(r['knee_b'])]
                    vals.append(slope([math.log10(r['n']) for r in g], [r['knee_b'] for r in g]))
                    means = [np.mean([r['knee_b'] for r in g if r['n'] == n] or [np.nan]) for n in NS]
                    vals.append('%.2f→%.2f→%.2f' % tuple(means))
                p('| %s%s | %.2f (%s) | %.2f (%s) | %.2f (%s) |' % (ck, lab, *vals))
        p('')
    # best-val / final ratio
    p('### Per-model ratio best-val FP32 rate / final FP32 rate\n')
    p('| set | models | median | 90th pct | max | min | final better in |')
    p('|---|---|---|---|---|---|---|')
    for gname, sel in groups:
        for nsel, lab in ((None, 'all n'),) + tuple((n, 'n = %.0e' % n) for n in NS):
            g = [r for r in S if sel(r) and r['checkpoint'] == 'final'
                 and (nsel is None or r['n'] == nsel)]
            if not g:
                continue
            q = np.array([r['rate_bestval_fp32'] / r['rate_final_fp32'] for r in g])
            p('| %s, %s | %d | %.3f | %.3f | %.3f | %.3f | %d |' % (
                gname, lab, len(q), np.median(q), np.percentile(q, 90), q.max(), q.min(),
                int((q > 1).sum())))
    p('')
    # Q4 comparison: width 64 vs width 32 at n=1e6
    p('### n = 1e6: width 64 vs width 32 (median eff FP32)\n')
    p('| ckpt | width 32 (5e-4) | width 64 (1e-4) | width 64 (2.5e-4) |')
    p('|---|---|---|---|')
    for ck in ('bestval', 'final'):
        cell = []
        for width, lr in ((32, 5e-4), (64, 1e-4), (64, 2.5e-4)):
            g = [r['eff_fp32'] for r in S if r['n'] == 1e6 and r['width'] == width
                 and r['lr'] == lr and r['checkpoint'] == ck]
            cell.append(mmm(g))
        p('| %s | %s | %s | %s |' % (ck, *cell))
    txt = '\n'.join(out)
    print(txt)
    open('stage4_final_tables.md', 'w').write(txt + '\n')

if __name__ == '__main__':
    main()
