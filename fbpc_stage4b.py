# fbpc_stage4b.py -- Stage 4b: tiny trained transformers on binary order-k Markov sources
# Run: venv/bin/python fbpc_stage4b.py [--time-one] [--device cpu|cuda]
#      writes fbpc_stage4b.csv, fbpc_stage4b_summary.csv, fbpc_stage4b_versions.json
#
# Same block, quantizer, metrics and training recipe as fbpc_stage4.py, with
#   V = 2, eta = 0.02, k in {1, 2} (d = 2, 4), 1 layer, 1 head, context window = k,
#   width in {1, 2, 4, 8, 16}, n in {1e3, 1e4, 1e5}, 3 test sources + 1 held-out source
#   per order, 3 seeds, LR per (order, width) swept over {3e-4, 1e-3, 3e-3, 1e-2}.
# Only the prediction that follows a full k-token window is trained and evaluated.
# Because the model sees exactly k tokens, its predictor is a function of the context
# s in {0..2^k-1}; each step evaluates the model once on all 2^k contexts and gathers
# the minibatch log-likelihoods (identical to running it on every window), and the
# excess rate is computed exactly as sum_s pi(s) D(P(.|s) || Q(.|s)).
# Models are independent; --workers processes (1 torch thread each) train them in parallel.
import argparse, csv, json, math, multiprocessing as mp, platform, sys, time
import numpy as np
import torch
import torch.nn as nn

import fbpc_check as fc                     # quantize(), bits(), stationary() from Listing A.1
from fbpc_stage4 import quantize_model, lattice_bits_for   # unchanged Stage 4 code

V, ETA = 2, 0.02
ORDERS = [1, 2]
BITS = [16, 12, 10, 8, 7, 6, 5, 4, 3, 2]
NS = [10 ** 3, 10 ** 4, 10 ** 5]
WIDTHS = [1, 2, 4, 8, 16]
LRS = [3e-4, 1e-3, 3e-3, 1e-2]
STEPS = {10 ** 3: 3000, 10 ** 4: 3000, 10 ** 5: 8000}
SEED = 2026
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device('cpu')

# ---------------------------------------------------------------- sources
def make_source(rs, k):
    S = V ** k
    P = ETA + (1 - V * ETA) * rs.dirichlet(np.ones(V), size=S)
    return P, fc.stationary(P, V, k)

def simulate(P, pi, n, k, rs):
    # n symbols after an initial context of k symbols drawn from pi
    S = V ** k
    cum = np.cumsum(P, axis=1)
    s = rs.choice(S, p=pi)
    x = np.empty(n + k, dtype=np.int64)
    for j in range(k):
        x[j] = (s // V ** (k - 1 - j)) % V
    u = rs.rand(n)
    for t in range(n):
        a = min(int(np.searchsorted(cum[s], u[t], side='right')), V - 1)
        x[t + k] = a
        s = (s * V + a) % S
    return x

def ctx_targets(x, k):
    # context index of every full k-token window and the symbol that follows it
    s = np.zeros(len(x) - k, dtype=np.int64)
    for j in range(k):
        s = s * V + x[j:len(x) - k + j]
    return s, x[k:]

def data_for(sources, k, si, n):
    P, pi = sources[k][si]
    drs = np.random.RandomState(SEED + 1000 * si + int(math.log10(n)) + 100 * k)
    x = simulate(P, pi, n, k, drs)
    cut = k + int(0.9 * n)
    return P, pi, x, x[:cut], x[cut - k:]

# ---------------------------------------------------------------- model
class TinyLM(nn.Module):
    # the Stage 4 block with 1 layer, 1 head, context window k
    def __init__(self, width, k):
        super().__init__()
        self.k = k
        self.tok = nn.Embedding(V, width)
        self.pos = nn.Embedding(k, width)
        layer = nn.TransformerEncoderLayer(width, 1, 4 * width, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, V)
        self.register_buffer('mask', nn.Transformer.generate_square_subsequent_mask(k))
        S = V ** k
        digits = [[(s // V ** (k - 1 - j)) % V for j in range(k)] for s in range(S)]
        self.register_buffer('ctx', torch.tensor(digits, dtype=torch.long))

    def table(self):                        # log Q(. | s) for every context s: S x V
        x = self.ctx
        h = self.tok(x) + self.pos.weight[None]
        h = self.body(h, mask=self.mask, is_causal=True)
        return torch.log_softmax(self.head(self.norm(h[:, -1])), dim=-1)

def n_params(width, k):
    return sum(p.numel() for p in TinyLM(width, k).parameters())

def count_matrix(s, a, S):
    C = np.zeros((S, V))
    np.add.at(C, (s, a), 1)
    return C

@torch.no_grad()
def excess_rate(model, P, pi):
    lq = model.table().double().cpu().numpy()
    return float(np.sum(pi[:, None] * P * (np.log(P) - lq)))

def train(width, k, s_tr, a_tr, C_val, seed, lr, steps, batch=256, every=250, warmup=300):
    # AdamW, linear warmup, cosine decay to 1% of peak over the fixed budget; the held-out
    # 10% selects the checkpoint (best validation loss). Same recipe as Stage 4.
    torch.manual_seed(seed)
    model = TinyLM(width, k).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warmup) * (
        0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(t, steps) / steps))))
    st, at = torch.from_numpy(s_tr).to(dev), torch.from_numpy(a_tr).to(dev)
    Cv = torch.from_numpy(C_val).float().to(dev)
    rs = np.random.RandomState(seed)
    best, best_state, best_step, step = float('inf'), None, 0, 0
    while step < steps:
        model.train()
        for _ in range(min(every, steps - step)):
            i = torch.from_numpy(rs.randint(0, len(s_tr), size=batch)).to(dev)
            loss = -model.table()[st[i], at[i]].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
        model.eval()
        with torch.no_grad():
            v = float(-(Cv * model.table()).sum() / Cv.sum())
        if v < best:
            best, best_step = v, step
            best_state = {kk: t.detach().clone() for kk, t in model.state_dict().items()}
    final_state = {kk: t.detach().clone() for kk, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, final_state, best_step

# ---------------------------------------------------------------- Stage 3 lattice
def lattice_curve(P, pi, s, a, k):
    S = V ** k
    C = count_matrix(s, a, S)
    p_hat = (C + 1) / (C.sum(1, keepdims=True) + V)
    Ms = sorted(set(int(round(2 ** (i / 8.0))) for i in range(8 * 17 + 1)))
    curve = []
    for M in Ms:
        Q = fc.quantize(p_hat, M, ETA)
        curve.append((fc.bits(M, V, S), float(np.sum(pi[:, None] * P * np.log(P / Q)))))
    Q = fc.quantize(p_hat, None, ETA)
    return curve, float(np.sum(pi[:, None] * P * np.log(P / Q)))

# ---------------------------------------------------------------- main
def sweep_one(sources, k, width, lr, n=10 ** 4, si=3):
    # learning-rate sweep on the held-out (fourth) source of order k, scored by the
    # final-checkpoint FP32 excess rate
    P, pi, x, x_tr, x_val = data_for(sources, k, si, n)
    s_tr, a_tr = ctx_targets(x_tr, k)
    C_val = count_matrix(*ctx_targets(x_val, k), V ** k)
    t0 = time.time()
    model, final, _ = train(width, k, s_tr, a_tr, C_val, SEED + width + 10 * k, lr, STEPS[n])
    model.load_state_dict(final)
    L = excess_rate(model, P, pi)
    print('sweep k={} width {:>2} lr {:.0e}: final rate {:.3e} ({:.1f} s)'
          .format(k, width, lr, L, time.time() - t0), flush=True)
    return L

SOURCES = None
CKPT = 'best'        # checkpoint that is quantized: 'best' (validation) or 'final'

def _init(sources=None, ckpt='best'):
    global SOURCES, CKPT
    CKPT = ckpt
    if sources is not None:
        SOURCES = sources
    torch.set_num_threads(1)

def _sweep_task(a):
    return sweep_one(SOURCES, *a)

def _run_task(a):
    return run_one(SOURCES, *a)

def run_one(sources, k, si, n, width, sd, lr):
    d = V ** k * (V - 1)
    P, pi, x, x_tr, x_val = data_for(sources, k, si, n)
    s_all, a_all = ctx_targets(x, k)
    curve, lat_floor = lattice_curve(P, pi, s_all, a_all, k)
    s_tr, a_tr = ctx_targets(x_tr, k)
    C_val = count_matrix(*ctx_targets(x_val, k), V ** k)
    t0 = time.time()
    model, final, best_step = train(width, k, s_tr, a_tr, C_val,
                                    SEED + 100 * k + si * 7 + width + n % 97 + 101 * sd,
                                    lr, STEPS[n])
    t_train = time.time() - t0
    N = sum(p.numel() for p in model.parameters())
    L32 = excess_rate(model, P, pi)
    fp32 = {kk: v.clone() for kk, v in model.state_dict().items()}
    model.load_state_dict(final)
    L_final = excess_rate(model, P, pi)
    L_best = L32
    if CKPT == 'final':                 # quantize and score the final checkpoint instead
        fp32 = {kk: v.clone() for kk, v in final.items()}
        L32 = L_final
    rows, res = [], {}
    for b in BITS:
        model.load_state_dict(fp32)
        Wn, Wc = quantize_model(model, b)
        res[b] = (excess_rate(model, P, pi), Wn, Wc)
        rows.append([k, d, si, n, width, sd, N, b, Wn, Wc, res[b][0], L32, L_final,
                     lat_floor, best_step, t_train])
    rows.append([k, d, si, n, width, sd, N, 32, 32.0 * N, 32.0 * N, L32, L32, L_final,
                 lat_floor, best_step, t_train])
    knee = None
    for b in BITS:                                           # descending
        if res[b][0] <= 1.1 * L32:
            knee = b
        else:
            break
    Lk, Wk, Wck = res[knee] if knee else (float('nan'),) * 3
    Wlat = lattice_bits_for(curve, Lk) if knee else float('nan')
    ref = d / (2.0 * n)
    ov = Wk / Wlat
    summ = [k, d, si, n, width, sd, N, N / d, lr, best_step, t_train, L32, L_final,
            L32 / ref, L_final / ref, lat_floor / ref, knee, Wk, Wck, Wlat, ov, Wck / Wlat,
            ov / (N / d), CKPT, L_best]
    print('k={} src {} n={:>6} width {:>2} seed {} N={:>5} (N/d {:>6.1f}): best step {:>4}/{} '
          '({:.1f} s)  L32 {:.3e} (final {:.3e})  eff {:.2f} (final {:.2f}, Laplace {:.2f})  '
          'knee b*={}  W_net {:.4g}  W_lattice {:.1f}  overhead {:.3g}  /(N/d) {:.3g}'
          .format(k, si, n, width, sd, N, N / d, best_step, STEPS[n], t_train, L32, L_final,
                  L32 / ref, L_final / ref, lat_floor / ref, knee, Wk, Wlat, ov, ov / (N / d)),
          flush=True)
    print('   rate by b: ' + '  '.join('{}:{:.3e}'.format(b, res[b][0]) for b in BITS),
          flush=True)
    return rows, summ

SUMMARY_COLS = ['k', 'd', 'source', 'n', 'width', 'seed', 'N_params', 'N_over_d', 'lr',
                'best_step', 'train_s', 'rate_fp32', 'rate_final_fp32', 'eff_fp32',
                'eff_final', 'laplace_eff', 'knee_b', 'W_net_knee', 'W_comp_knee',
                'W_lattice', 'overhead', 'overhead_comp', 'overhead_over_Nd', 'checkpoint',
                'rate_bestval_fp32']

def main():
    global dev, SOURCES
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--checkpoint', choices=['best', 'final'], default='best',
                    help='checkpoint to quantize (best validation loss, or final)')
    ap.add_argument('--lr-from', help='versions JSON of an earlier run: reuse its learning rates')
    ap.add_argument('--time-one', action='store_true',
                    help='train and evaluate one model (k=2, n=1e5, width 16) and exit')
    ap.add_argument('--out', default='fbpc_stage4b.csv')
    args = ap.parse_args()
    dev = torch.device(args.device)

    sources = {}
    for k in ORDERS:
        rs = np.random.RandomState(SEED + k)
        sources[k] = [make_source(rs, k) for _ in range(4)]  # 0-2 evaluated, 3 tunes the LR
    SOURCES = sources
    info = dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__,
                device=args.device, workers=args.workers, checkpoint=args.checkpoint,
                lr_from=args.lr_from, machine=platform.machine(), seed=SEED,
                steps={str(a): b for a, b in STEPS.items()}, seeds=3)
    print(json.dumps(info), flush=True)
    for k in ORDERS:
        d = V ** k * (V - 1)
        print('k={} d={}: '.format(k, d) + '  '.join(
            'width {} N={} N/d={:.1f}'.format(w, n_params(w, k), n_params(w, k) / d)
            for w in WIDTHS), flush=True)

    if args.time_one:
        _init()
        t0 = time.time()
        run_one(sources, 2, 0, 10 ** 5, 16, 0, 1e-3)
        print('one model, end to end: {:.1f} s'.format(time.time() - t0))
        return

    # spawn, not fork: forked children of a process that has started torch threads can deadlock
    pool = mp.get_context('spawn').Pool(args.workers, initializer=_init,
                                        initargs=(sources, args.checkpoint))
    if args.lr_from:
        old = json.load(open(args.lr_from))['lr']
        lr_of = {(k, w): old['k={} w={}'.format(k, w)] for k in ORDERS for w in WIDTHS}
    else:
        stasks = [(k, w, lr) for k in ORDERS for w in WIDTHS for lr in LRS]
        sres = dict(zip(stasks, pool.map(_sweep_task, stasks, chunksize=1)))
        lr_of = {(k, w): min((sres[(k, w, lr)], lr) for lr in LRS)[1]
                 for k in ORDERS for w in WIDTHS}
    print('chosen learning rates:', {'k={} w={}'.format(*kw): v for kw, v in lr_of.items()},
          flush=True)
    info['lr'] = {'k={} w={}'.format(*kw): v for kw, v in lr_of.items()}
    with open(args.out.replace('.csv', '_versions.json'), 'w') as f:
        json.dump(info, f, indent=1)

    # longest jobs first so the pool stays balanced; outputs are written in canonical order
    jobs = [(k, si, n, w, sd, lr_of[(k, w)]) for k in ORDERS for si in range(3) for n in NS
            for w in WIDTHS for sd in range(3)]
    order = sorted(range(len(jobs)), key=lambda i: (-STEPS[jobs[i][2]], -jobs[i][3]))
    res = dict(zip(order, pool.map(_run_task, [jobs[i] for i in order], chunksize=1)))
    pool.close(); pool.join()
    rows, summary = [], []
    for i in range(len(jobs)):
        rows += res[i][0]; summary.append(res[i][1])

    with open(args.out, 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['k', 'd', 'source', 'n', 'width', 'seed', 'N_params', 'b', 'W_net_bits',
                      'W_comp_bits', 'rate_nats', 'rate_fp32', 'rate_final_fp32',
                      'lattice_floor', 'best_step', 'train_s'])
        out.writerows(rows)
    with open(args.out.replace('.csv', '_summary.csv'), 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(SUMMARY_COLS)
        out.writerows(summary)

    print('\n k  width     N   N/d       n   eff_fp32 med (range)   eff_final  knee b*      '
          'overhead med (range)    ovh/(N/d)')
    for k in ORDERS:
        for w in WIDTHS:
            for n in NS:
                g = [r for r in summary if r[0] == k and r[4] == w and r[3] == n]
                e, ef, kb, ov, ovn = ([r[i] for r in g] for i in (13, 14, 16, 20, 22))
                print('{:>2} {:>6} {:>5} {:>5.1f} {:>7}   {:7.2f} ({:.2f}-{:.2f})   {:7.2f}   {:<12} '
                      '{:8.1f} ({:.1f}-{:.1f})   {:.2f}'
                      .format(k, w, g[0][6], g[0][7], n, np.median(e), min(e), max(e),
                              np.median(ef), ','.join(str(x) for x in kb), np.nanmedian(ov),
                              np.nanmin(ov), np.nanmax(ov), np.nanmedian(ovn)))

if __name__ == '__main__':
    main()
