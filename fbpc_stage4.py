# fbpc_stage4.py -- Appendix A, Stage 4: quantized tiny transformer on the GPU
# Run: venv/bin/python fbpc_stage4.py [--only SRC N WIDTH] [--checkpoint bestval|final|both]
#      (writes fbpc_stage4.csv; the best-validation-only version is fbpc_stage4_bestval.py)
import argparse, csv, json, math, os, platform, sys, time
import numpy as np
import torch
import torch.nn as nn

import fbpc_check as fc                    # quantize(), bits(), stationary() from Listing A.1

V, K, ETA = 4, 2, 0.02
S = V ** K
D = S * (V - 1)                             # 48
CTX = 32
BITS = [16, 12, 10, 8, 7, 6, 5, 4, 3, 2]
NS = [10 ** 4, 10 ** 5, 10 ** 6]
WIDTHS = [64, 32]
N_EVAL = 200000
SEED = 2026
dev = torch.device('cuda')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# ---------------------------------------------------------------- sources
def make_source(rs):
    P = ETA + (1 - V * ETA) * rs.dirichlet(np.ones(V), size=S)   # S x V transition table
    return P, fc.stationary(P, V, K)

def simulate(P, pi, n, rs):
    # n symbols after a supplied initial context of K symbols drawn from pi
    cum = np.cumsum(P, axis=1)
    s0 = rs.choice(S, p=pi)
    x = np.empty(n + K, dtype=np.int64)
    x[0], x[1] = s0 // V, s0 % V
    u = rs.rand(n)
    s = s0
    for t in range(n):
        a = min(int(np.searchsorted(cum[s], u[t], side='right')), V - 1)
        x[t + K] = a
        s = (s * V + a) % S
    return x

# ---------------------------------------------------------------- model
class TinyLM(nn.Module):
    def __init__(self, width, layers=2, heads=4):
        super().__init__()
        self.tok = nn.Embedding(V, width)
        self.pos = nn.Embedding(CTX, width)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, V)
        self.register_buffer('mask', nn.Transformer.generate_square_subsequent_mask(CTX))

    def forward(self, x):                   # x: B x CTX -> log-probs B x CTX x V
        h = self.tok(x) + self.pos.weight[None, :x.shape[1]]
        h = self.body(h, mask=self.mask[:x.shape[1], :x.shape[1]], is_causal=True)
        return torch.log_softmax(self.head(self.norm(h)), dim=-1)

# windows: predictions at positions 1..CTX-2 of each window have the full order-2
# context; position i predicts symbol i+1 of the window.
def windows(x, starts):
    idx = starts[:, None] + np.arange(CTX)[None, :]
    return torch.from_numpy(x[idx]).to(dev)

def ce_loss(model, w):
    lp = model(w[:, :-1])[:, 1:]            # predictions for symbols 2..CTX-1
    return -lp.gather(-1, w[:, 2:, None]).mean()

@torch.no_grad()
def val_loss(model, x_val):
    starts = np.arange(0, len(x_val) - CTX, CTX - 2)
    tot, cnt = 0.0, 0
    for i in range(0, len(starts), 512):
        w = windows(x_val, starts[i:i + 512])
        l = ce_loss(model, w)
        tot += l.item() * w.shape[0]; cnt += w.shape[0]
    return tot / cnt

STEPS = {10 ** 4: 3000, 10 ** 5: 8000, 10 ** 6: 20000}    # fixed budget, grows with n

def train(width, x_tr, x_val, seed, lr, steps, batch=256, every=250, warmup=300):
    # AdamW, linear warmup, cosine decay to 1% of peak over the full fixed budget.
    # The held-out 10% selects the checkpoint (best validation loss over all evals);
    # it no longer ends training. Returns (best-val model, final-state dict, best step).
    torch.manual_seed(seed)
    model = TinyLM(width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warmup) * (
        0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(t, steps) / steps))))
    hi = len(x_tr) - CTX
    best, best_state, best_step, step = float('inf'), None, 0, 0
    rs = np.random.RandomState(seed)
    while step < steps:
        model.train()
        for _ in range(min(every, steps - step)):
            w = windows(x_tr, rs.randint(0, hi + 1, size=batch))
            loss = ce_loss(model, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
        model.eval()
        v = val_loss(model, x_val)
        if v < best:
            best, best_step = v, step
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    final_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, final_state, best_step

# ---------------------------------------------------------------- quantization
def quantize_model(model, b):
    # every weight matrix / embedding -> b-bit symmetric per-row codes, fp16 scales;
    # 1-D params (biases, LayerNorm) -> fp16. Returns (W_net bits, W_compressed bits).
    W_net, W_comp = 0.0, 0.0
    qmax = 2 ** (b - 1) - 1
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                w = p.view(p.shape[0], -1)
                sc = (w.abs().amax(dim=1, keepdim=True) / qmax).half().float()
                sc = torch.where(sc > 0, sc, torch.ones_like(sc))
                code = torch.clamp(torch.round(w / sc), -qmax, qmax)
                p.copy_((code * sc).view_as(p))
                rows, cols = w.shape
                W_net += rows * cols * b + rows * 16
                _, cnt = torch.unique(code, return_counts=True)
                f = cnt.double() / cnt.sum()
                W_comp += float(-(f * torch.log2(f)).sum()) * rows * cols + rows * 16
            else:
                p.copy_(p.half().float())
                W_net += 16 * p.numel()
                W_comp += 16 * p.numel()
    return W_net, W_comp

@torch.no_grad()
def excess_rate(model, x_ev, P):
    # mean over predictions of D(P(.|s_t) || Q_net(.|x_<=t)), s_t the true order-2 context
    Pt = torch.from_numpy(P).to(dev)
    negH = (Pt * Pt.log()).sum(1)             # per context
    starts = np.arange(0, len(x_ev) - CTX, CTX - 2)
    tot, cnt = 0.0, 0
    for i in range(0, len(starts), 512):
        w = windows(x_ev, starts[i:i + 512])
        lq = model(w[:, :-1])[:, 1:]          # B x (CTX-2) x V
        s = w[:, :CTX - 2] * V + w[:, 1:CTX - 1]
        kl = negH[s] - (Pt[s] * lq.double()).sum(-1)
        tot += kl.sum().item(); cnt += kl.numel()
    return tot / cnt

# ---------------------------------------------------------------- Stage 3 lattice
def lattice_curve(P, pi, x):
    counts = np.zeros((S, V))
    np.add.at(counts, (x[:-2] * V + x[1:-1], x[2:]), 1)
    p_hat = (counts + 1) / (counts.sum(1, keepdims=True) + V)
    Ms = sorted(set(int(round(2 ** (i / 8.0))) for i in range(8 * 17 + 1)))
    curve = []
    for M in Ms:
        Q = fc.quantize(p_hat, M, ETA)
        curve.append((fc.bits(M, V, S), float(np.sum(pi[:, None] * P * np.log(P / Q)))))
    Q = fc.quantize(p_hat, None, ETA)
    return curve, float(np.sum(pi[:, None] * P * np.log(P / Q)))

def lattice_bits_for(curve, target):
    prev = None
    for W, L in curve:
        if L <= target:
            if prev is None:
                return W
            (W0, L0) = prev
            return W0 + (W - W0) * math.log(L0 / target) / math.log(L0 / L)
        prev = (W, L)
    return float('nan')

# ---------------------------------------------------------------- main
def data_for(sources, si, n):
    P, pi = sources[si]
    drs = np.random.RandomState(SEED + 1000 * si + int(math.log10(n)))
    x = simulate(P, pi, n, drs)                              # one fixed sample of n tokens
    x_ev = simulate(P, pi, N_EVAL + N_EVAL // (CTX - 2) * 2 + CTX, drs)
    cut = K + int(0.9 * n)
    return P, pi, x, x[:cut], x[cut - K:], x_ev

def sweep(sources, lrs, n=10 ** 5, si=3):
    # learning-rate sweep on a fourth source that is not used for evaluation;
    # scored by the final-checkpoint FP32 excess rate on fresh tokens
    P, pi, x, x_tr, x_val, x_ev = data_for(sources, si, n)
    best = {}
    for width in WIDTHS:
        for lr in lrs:
            t0 = time.time()
            model, final, _ = train(width, x_tr, x_val, SEED + width, lr, STEPS[n])
            model.load_state_dict(final)
            L = excess_rate(model, x_ev, P)
            print('sweep width {} lr {:.0e}: final rate {:.3e} ({:.0f} s)'
                  .format(width, lr, L, time.time() - t0), flush=True)
            if L < best.get(width, (float('inf'),))[0]:
                best[width] = (L, lr)
    return {w: best[w][1] for w in WIDTHS}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs=3, type=int, metavar=('SRC', 'N', 'WIDTH'))
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--lrs', type=float, nargs='+', default=[1e-4, 2.5e-4, 5e-4])
    ap.add_argument('--lr-of', nargs='+', metavar='WIDTH=LR',
                    help='fixed per-width learning rates (skips the sweep), e.g. 64=1e-4 32=5e-4')
    ap.add_argument('--checkpoint', choices=('bestval', 'final', 'both'), default='bestval',
                    help='which checkpoint(s) to quantize and score')
    ap.add_argument('--sources', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--ns', type=int, nargs='+', default=NS)
    ap.add_argument('--widths', type=int, nargs='+', default=WIDTHS)
    ap.add_argument('--out', default='fbpc_stage4.csv')
    ap.add_argument('--save-dir', help='if set, save both FP32 state dicts of every model here')
    args = ap.parse_args()

    rs = np.random.RandomState(SEED)
    sources = [make_source(rs) for _ in range(4)]           # sources 0-2 evaluated, 3 tunes
    info = dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                machine=platform.machine(), seed=SEED, steps=STEPS, seeds=args.seeds,
                checkpoint=args.checkpoint)
    print(json.dumps(info), flush=True)

    if args.lr_of:
        lr_of = {int(a.split('=')[0]): float(a.split('=')[1]) for a in args.lr_of}
    elif len(args.lrs) > 1:
        lr_of = sweep(sources, args.lrs)
    else:
        lr_of = {w: args.lrs[0] for w in WIDTHS}
    info['lr'] = lr_of
    print('chosen learning rates:', lr_of, flush=True)
    with open(args.out.replace('.csv', '_versions.json'), 'w') as f:
        json.dump({k: (str(v) if k == 'steps' else v) for k, v in info.items()}, f, indent=1)

    cks = ['bestval', 'final'] if args.checkpoint == 'both' else [args.checkpoint]
    jobs = [(si, n, wd, sd) for si in args.sources for n in args.ns for wd in args.widths
            for sd in range(args.seeds)]
    if args.only:
        jobs = [tuple(args.only) + (sd,) for sd in range(args.seeds)]
    rows, summary = [], []
    for si, n, width, sd in jobs:
        P, pi, x, x_tr, x_val, x_ev = data_for(sources, si, n)
        curve, lat_floor = lattice_curve(P, pi, x)

        t0 = time.time()
        model, final, steps = train(width, x_tr, x_val, SEED + si * 7 + width + n % 97 + 101 * sd,
                                    lr_of[width], STEPS[n])
        t_train = time.time() - t0
        N = sum(p.numel() for p in model.parameters())
        L_best = excess_rate(model, x_ev, P)
        states = {'bestval': {k: v.clone() for k, v in model.state_dict().items()},
                  'final': final}
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            torch.save({k: {kk: t.cpu() for kk, t in st.items()} for k, st in states.items()},
                       os.path.join(args.save_dir, 'src{}_n{}_w{}_lr{:g}_seed{}.pt'.format(
                           si, n, width, lr_of[width], sd)))
        model.load_state_dict(final)
        L_final = excess_rate(model, x_ev, P)
        for ck in cks:
            L32 = L_best if ck == 'bestval' else L_final
            res = {}
            for b in BITS:
                model.load_state_dict(states[ck])
                Wn, Wc = quantize_model(model, b)
                res[b] = (excess_rate(model, x_ev, P), Wn, Wc)
                rows.append([si, n, width, sd, N, b, Wn, Wc, res[b][0], L32, L_final, lat_floor,
                             steps, t_train, ck, L_best, lr_of[width]])
            rows.append([si, n, width, sd, N, 32, 32.0 * N, 32.0 * N, L32, L32, L_final,
                         lat_floor, steps, t_train, ck, L_best, lr_of[width]])

            # knee: smallest b such that every b' >= b stays within 10% of FP32
            knee = None
            for b in BITS:                                   # descending
                if res[b][0] <= 1.1 * L32:
                    knee = b
                else:
                    break
            Lk, Wk, Wck = res[knee] if knee else (float('nan'),) * 3
            Wlat = lattice_bits_for(curve, Lk) if knee else float('nan')
            eff = L32 / (D / (2.0 * n))
            summary.append([si, n, width, sd, N, steps, t_train, L32, L_final, eff,
                            L_final / (D / (2.0 * n)), lat_floor * 2 * n / D,
                            knee, Wk, Wck, Wlat, Wk / Wlat, Wck / Wlat, ck, L_best,
                            lr_of[width]])
            print('src {} n={:>7} width {:>2} seed {} N={:>6} [{}]: best step {:>5}/{} ({:.0f} s)  '
                  'L32 {:.3e} (bestval {:.3e}, final {:.3e})  eff {:.2f}  knee b*={}  '
                  'W_net {:.3g}  W_lattice {:.0f}  overhead {:.3g} (comp {:.3g})'
                  .format(si, n, width, sd, N, ck, steps, STEPS[n], t_train, L32, L_best,
                          L_final, eff, knee, Wk, Wlat, Wk / Wlat, Wck / Wlat), flush=True)
            print('   rate by b: ' + '  '.join('{}:{:.3e}'.format(b, res[b][0]) for b in BITS),
                  flush=True)

    with open(args.out, 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['source', 'n', 'width', 'seed', 'N_params', 'b', 'W_net_bits',
                      'W_comp_bits', 'rate_nats', 'rate_fp32', 'rate_final_fp32',
                      'lattice_floor', 'best_step', 'train_s', 'checkpoint',
                      'rate_bestval_fp32', 'lr'])
        out.writerows(rows)
    with open(args.out.replace('.csv', '_summary.csv'), 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['source', 'n', 'width', 'seed', 'N_params', 'best_step', 'train_s',
                      'rate_fp32', 'rate_final_fp32', 'eff_fp32', 'eff_final', 'laplace_eff',
                      'knee_b', 'W_net_knee', 'W_comp_knee', 'W_lattice', 'overhead',
                      'overhead_comp', 'checkpoint', 'rate_bestval_fp32', 'lr'])
        out.writerows(summary)
    # aggregate over sources and seeds for each (n, width, checkpoint)
    print('\n    n  width  ckpt     eff_fp32(med,range)   knee b*(values)   '
          'W_net/W_lattice(med,range)')
    for n in args.ns:
        for width in args.widths:
            for ck in cks:
                g = [r for r in summary if r[1] == n and r[2] == width and r[18] == ck]
                if not g:
                    continue
                e, kb, ov = ([r[i] for r in g] for i in (9, 12, 16))
                print('{:>7} {:>4}  {:<7}  {:6.2f} ({:.2f}-{:.2f})   {:<18} {:8.0f} ({:.0f}-{:.0f})'
                      .format(n, width, ck, np.median(e), min(e), max(e),
                              ','.join(str(k) for k in kb), np.nanmedian(ov), np.nanmin(ov),
                              np.nanmax(ov)))

if __name__ == '__main__':
    main()
