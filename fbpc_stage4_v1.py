# fbpc_stage4.py -- Appendix A, Stage 4: quantized tiny transformer on the GPU
# Run: venv/bin/python fbpc_stage4.py [--only SRC N WIDTH]   (writes fbpc_stage4.csv)
import argparse, csv, json, math, platform, sys, time
import numpy as np
import torch
import torch.nn as nn

import fbpc_check as fc                    # quantize(), bits(), stationary() from Listing A.1

V, K, ETA = 4, 2, 0.02
S = V ** K
D = S * (V - 1)                             # 48
CTX = 32
BITS = [16, 8, 6, 5, 4, 3, 2]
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

def train(width, x_tr, x_val, seed, max_steps=30000, batch=256, every=250, patience=12,
          warmup=500):
    # AdamW with linear warmup and cosine decay to 1% of peak over max_steps; the
    # held-out 10% selects the checkpoint and stops training after `patience` evals
    torch.manual_seed(seed)
    model = TinyLM(width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warmup) * (
        0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(t, max_steps) / max_steps))))
    hi = len(x_tr) - CTX
    best, best_state, bad, step = float('inf'), None, 0, 0
    rs = np.random.RandomState(seed)
    while step < max_steps:
        model.train()
        for _ in range(every):
            w = windows(x_tr, rs.randint(0, hi + 1, size=batch))
            loss = ce_loss(model, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
        model.eval()
        v = val_loss(model, x_val)
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, step, best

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
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs=3, type=int, metavar=('SRC', 'N', 'WIDTH'))
    ap.add_argument('--out', default='fbpc_stage4.csv')
    args = ap.parse_args()

    rs = np.random.RandomState(SEED)
    sources = [make_source(rs) for _ in range(3)]
    info = dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                machine=platform.machine(), seed=SEED)
    print(json.dumps(info))
    with open('fbpc_stage4_versions.json', 'w') as f:
        json.dump(info, f, indent=1)

    jobs = [(si, n, wd) for si in range(3) for n in NS for wd in WIDTHS]
    if args.only:
        jobs = [tuple(args.only)]
    rows, summary = [], []
    for si, n, width in jobs:
        P, pi = sources[si]
        drs = np.random.RandomState(SEED + 1000 * si + int(math.log10(n)))
        x = simulate(P, pi, n, drs)                          # one fixed sample of n tokens
        x_ev = simulate(P, pi, N_EVAL + N_EVAL // (CTX - 2) * 2 + CTX, drs)
        cut = K + int(0.9 * n)
        x_tr, x_val = x[:cut], x[cut - K:]
        curve, lat_floor = lattice_curve(P, pi, x)

        t0 = time.time()
        model, steps, vbest = train(width, x_tr, x_val, seed=SEED + si * 7 + width + n % 97)
        t_train = time.time() - t0
        N = sum(p.numel() for p in model.parameters())
        L32 = excess_rate(model, x_ev, P)
        fp32 = {k: v.clone() for k, v in model.state_dict().items()}
        res = {}
        for b in BITS:
            model.load_state_dict(fp32)
            Wn, Wc = quantize_model(model, b)
            res[b] = (excess_rate(model, x_ev, P), Wn, Wc)
            rows.append([si, n, width, N, b, Wn, Wc, res[b][0], L32, lat_floor, steps, t_train])
        rows.append([si, n, width, N, 32, 32.0 * N, 32.0 * N, L32, L32, lat_floor, steps, t_train])

        # knee: smallest b such that every b' >= b stays within 10% of FP32
        knee = None
        for b in BITS:                                       # descending
            if res[b][0] <= 1.1 * L32:
                knee = b
            else:
                break
        Lk, Wk, Wck = res[knee] if knee else (float('nan'),) * 3
        Wlat = lattice_bits_for(curve, Lk) if knee else float('nan')
        eff = L32 / (D / (2.0 * n))
        summary.append([si, n, width, N, steps, t_train, L32, eff, lat_floor * 2 * n / D,
                        knee, Wk, Wck, Wlat, Wk / Wlat, Wck / Wlat])
        print('src {} n={:>7} width {:>2} N={:>6}: steps {:>5} ({:.0f} s)  L32 {:.3e}  '
              'eff L/(d/2n) {:.2f}  knee b*={}  W_net {:.3g}  W_comp {:.3g}  '
              'W_lattice {:.0f}  overhead {:.3g} (comp {:.3g})'
              .format(si, n, width, N, steps, t_train, L32, eff, knee, Wk, Wck, Wlat,
                      Wk / Wlat, Wck / Wlat), flush=True)
        print('   rate by b: ' + '  '.join('{}:{:.3e}'.format(b, res[b][0]) for b in BITS),
              flush=True)

    with open(args.out, 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['source', 'n', 'width', 'N_params', 'b', 'W_net_bits', 'W_comp_bits',
                      'rate_nats', 'rate_fp32', 'lattice_floor', 'steps', 'train_s'])
        out.writerows(rows)
    with open(args.out.replace('.csv', '_summary.csv'), 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['source', 'n', 'width', 'N_params', 'steps', 'train_s', 'rate_fp32',
                      'eff_fp32', 'laplace_eff', 'knee_b', 'W_net_knee', 'W_comp_knee',
                      'W_lattice', 'overhead', 'overhead_comp'])
        out.writerows(summary)

if __name__ == '__main__':
    main()
