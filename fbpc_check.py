# fbpc_check.py -- Appendix A, Stages 1-3 (Python 3.6 or later, NumPy only)
# Run: python3 fbpc_check.py   (writes fbpc_results.csv and fbpc_sandwich.csv)
import csv, math, time
import numpy as np

rng = np.random.RandomState(2026)
ETA = 0.02
# Grid resolutions M: 0 means W = 0 (uniform predictor); None means no quantization
MS = [0] + sorted(set(int(round(2 ** (i / 2.0))) for i in range(27))) + [None]

def bits(M, V, rows=1):
    # W = rows * log2 C(M+V-1, V-1), the size of the grid {j/M} on each row
    if M is None:
        return float('inf')
    if M == 0:
        return 0.0
    lg = math.lgamma(M + V) - math.lgamma(M + 1) - math.lgamma(V)
    return rows * lg / math.log(2)

def round_to_grid(s, M):
    # nearest point j/M with j >= 0 and sum(j) = M (largest-remainder rounding)
    x = s * M
    j = np.floor(x)
    deficit = np.round(M - j.sum(axis=1)).astype(int)
    rank = np.argsort(np.argsort(j - x, axis=1), axis=1)
    return (j + (rank < deficit[:, None])) / M

def quantize(p_hat, M, eta):
    # encoder and decoder: map each estimate to a stored predictor in P(0, eta)
    V = p_hat.shape[1]
    if M == 0:
        return np.full(p_hat.shape, 1.0 / V)
    s = np.maximum(p_hat - eta, 0.0)
    s /= s.sum(axis=1, keepdims=True)
    if M is not None:
        s = round_to_grid(s, M)
    return eta + (1 - V * eta) * s

def draw_rows(T, V, eta):
    # T distributions drawn uniformly from the interior simplex
    return eta + (1 - V * eta) * rng.dirichlet(np.ones(V), size=T)

def multinomial(n, P):
    # one Multinomial(n, P[t]) count vector per row, by conditional binomials
    T, V = P.shape
    N = np.zeros((T, V))
    left, mass = np.full(T, n, dtype=np.int64), np.ones(T)
    for a in range(V - 1):
        N[:, a] = rng.binomial(left, np.clip(P[:, a] / mass, 0.0, 1.0))
        left -= N[:, a].astype(np.int64)
        mass -= P[:, a]
    N[:, V - 1] = left
    return N

def stage1(V, n, T=20000, eta=ETA):
    P = draw_rows(T, V, eta)
    p_hat = P if n is None else (multinomial(n, P) + 1) / (n + V)
    for M in MS:
        L = np.sum(P * np.log(P / quantize(p_hat, M, eta)), axis=1)
        yield [1, V, 0, n, M, bits(M, V), L.mean(), L.std() / math.sqrt(T)]

def binom_pmf(n, p):
    # matrix of Binomial(n, p) probabilities: rows are p values, columns are counts
    N = np.arange(n + 1)
    lc = np.array([math.lgamma(n + 1) - math.lgamma(c + 1) - math.lgamma(n - c + 1)
                   for c in N])
    return np.exp(lc + np.outer(np.log(p), N) + np.outer(np.log1p(-p), n - N))

def kl2(p, q):
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

def h2(x):
    return -x * np.log(x) - (1 - x) * np.log(1 - x)

def stage2(n, Wmax=10, G=2001, eta=ETA):
    # V = 2. Lower bound: exact Bayes risk of the best W-bit scheme under a
    # discretized Jeffreys prior (dynamic programming over count intervals).
    # Upper bound: worst-case risk of a W-bit codebook uniform in arcsin(sqrt(p)).
    t0, t1 = math.asin(math.sqrt(eta)), math.asin(math.sqrt(1 - eta))
    p = np.sin(np.linspace(t0, t1, G)) ** 2
    B = binom_pmf(n, p)
    w = B.mean(axis=0)
    mu = B.T.dot(p) / G / w                                   # E[p | count]
    floor = np.mean(np.sum(B * kl2(p[:, None], mu[None, :]), axis=1))
    cw, cm, ch = [np.concatenate([[0.0], np.cumsum(x)])
                  for x in (w, w * mu, w * h2(mu))]
    a, b = np.ogrid[0:n + 1, 0:n + 1]
    bb = np.maximum(a, b)
    ws = cw[bb + 1] - cw[a]
    c = np.clip((cm[bb + 1] - cm[a]) / ws, 1e-12, 1 - 1e-12)
    C = np.where(b >= a, np.maximum(ws * h2(c) - (ch[bb + 1] - ch[a]), 0.0), np.inf)
    D, lower = C[0].copy(), {0: floor + C[0, n]}
    for K in range(2, 2 ** Wmax + 1):                         # at most K cells
        prev = np.concatenate([[np.inf], D[:-1]])
        D = np.minimum(D, np.min(prev[:, None] + C, axis=0))
        if K & (K - 1) == 0:
            lower[int(round(math.log2(K)))] = floor + D[n]
    pg = np.linspace(eta, 1 - eta, 4001)
    Bg = binom_pmf(n, pg)
    th = np.arcsin(np.sqrt(np.clip((np.arange(n + 1) + 1.0) / (n + 2), eta, 1 - eta)))
    upper = float('inf')
    for W in range(Wmax + 1):
        K = 2 ** W
        cell = np.minimum(np.floor((th - t0) / (t1 - t0) * K), K - 1)
        q = np.sin(t0 + (cell + 0.5) * (t1 - t0) / K) ** 2
        upper = min(upper, np.sum(Bg * kl2(pg[:, None], q[None, :]), axis=1).max())
        yield [2, 2, 0, n, W, lower[W], upper, upper / lower[W]]

def stationary(Pt, V, k):
    # stationary law of the length-k context chain (context index in base V)
    S = V ** k
    A = np.zeros((S, S))
    for s in range(S):
        for a in range(V):
            A[s, (s * V + a) % S] += Pt[s, a]
    w, v = np.linalg.eig(A.T)
    pi = np.abs(np.real(v[:, np.argmin(np.abs(w - 1))]))
    return pi / pi.sum()

def stage3(V, k, ns, T=500, eta=ETA):
    S = V ** k
    P = draw_rows(T * S, V, eta).reshape(T, S, V)
    pi = np.array([stationary(P[t], V, k) for t in range(T)])

    def rows(p_hat, n):
        for M in MS:
            Q = quantize(p_hat.reshape(-1, V), M, eta).reshape(T, S, V)
            L = np.sum(pi[:, :, None] * P * np.log(P / Q), axis=(1, 2))
            yield [3, V, k, n, M, bits(M, V, S), L.mean(), L.std() / math.sqrt(T)]

    yield from rows(P, None)                                   # n = infinity
    cum, idx = np.cumsum(P, axis=2), np.arange(T)
    s = np.array([rng.choice(S, p=pi[t]) for t in range(T)])  # supplied context
    counts = np.zeros((T, S, V))
    for t in range(1, max(ns) + 1):
        a = np.minimum((cum[idx, s] < rng.rand(T)[:, None]).sum(axis=1), V - 1)
        counts[idx, s, a] += 1
        s = (s * V + a) % S
        if t in ns:
            yield from rows((counts + 1) / (counts.sum(axis=2, keepdims=True) + V), t)

def report(rows):
    groups = {}
    for stage, V, k, n, M, W, R, se in rows:
        groups.setdefault((stage, V, k), {}).setdefault(n, []).append((M, W, R))
    for (stage, V, k), byn in sorted(groups.items()):
        d = V ** k * (V - 1)
        tail = [(W, R) for M, W, R in byn[None] if M is not None and M >= 8 * V]
        slope = np.polyfit([w for w, r in tail], np.log2([r for w, r in tail]), 1)[0]
        print('stage {} V={} k={} d={}: storage slope {:.3f} (conjecture {:.3f})'
              .format(stage, V, k, d, slope, -2.0 / d))
        r_inf = dict((M, R) for M, W, R in byn[None])
        for n in sorted(x for x in byn if x is not None):
            floor = [R for M, W, R in byn[n] if M is None][0]
            add = max(abs(R / (floor + r_inf[M]) - 1)
                      for M, W, R in byn[n] if M is not None and M >= 4)
            best, prev, wx = float('inf'), None, float('nan')
            for W, R in sorted((W, R) for M, W, R in byn[n] if M is not None):
                best = min(best, R)
                if best <= 2 * floor:
                    wx = W if prev is None else prev[0] + (W - prev[0]) * (
                        math.log(prev[1] / (2 * floor)) / math.log(prev[1] / best))
                    break
                prev = (W, best)
            print('  n={:>6}: floor/(d/2n) {:.3f}  additivity error {:.3f}  '
                  'crossover {:.1f} bits  (d/2)log2(n/d) {:.1f}'
                  .format(n, floor * 2 * n / d, add, wx, d / 2.0 * math.log2(n / d)))

if __name__ == '__main__':
    rows = []
    for V in (2, 4, 8):                                       # stage 1
        for n in (None, 100, 1000, 10000, 100000):
            t0 = time.time()
            rows += list(stage1(V, n))
            print('stage 1 V={} n={}: {:.1f} s'.format(V, n, time.time() - t0))
    for V, k in ((2, 1), (2, 2), (4, 1), (4, 2)):            # stage 3
        t0 = time.time()
        rows += list(stage3(V, k, (1000, 10000, 100000)))
        print('stage 3 V={} k={}: {:.1f} s'.format(V, k, time.time() - t0))
    with open('fbpc_results.csv', 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['stage', 'V', 'k', 'n', 'M', 'W_bits', 'risk_nats', 'std_err'])
        out.writerows(rows)
    report(rows)
    with open('fbpc_sandwich.csv', 'w', newline='') as f:    # stage 2
        out = csv.writer(f)
        out.writerow(['stage', 'V', 'k', 'n', 'W_bits', 'lower', 'upper', 'ratio'])
        for n in (100, 300, 1000):
            for row in stage2(n):
                out.writerow(row)
                print('stage 2 n={:>4} W={:>2}: lower {:.3e} upper {:.3e} '
                      'ratio {:.2f}'.format(n, row[4], row[5], row[6], row[7]))
