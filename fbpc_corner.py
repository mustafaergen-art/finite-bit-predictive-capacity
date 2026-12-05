# fbpc_corner.py -- Section 6.7 corner cases, binary alphabet (Python 3.6+, NumPy only)
# Run: python3 fbpc_corner.py     (prints the Table 3 checks, writes fbpc_corner.csv)
import csv, math, time
import numpy as np

ETA = 0.02
T0, T1 = math.asin(math.sqrt(ETA)), math.asin(math.sqrt(1 - ETA))
LAM = math.log((1 - ETA) / ETA)
KINDS = ('arcsine', 'logit', 'p')

def binom_pmf(n, p):
    N = np.arange(n + 1)
    lc = np.array([math.lgamma(n + 1) - math.lgamma(c + 1) - math.lgamma(n - c + 1)
                   for c in N])
    return np.exp(lc + np.outer(np.log(p), N) + np.outer(np.log1p(-p), n - N))

def kl2(p, q):
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

def h2(x):
    return -x * np.log(x) - (1 - x) * np.log(1 - x)

def quant(ph, b, kind):
    # one stored parameter, 2^b cells uniform in arcsin(sqrt p), in the logit, or in p
    K = 2 ** b
    if kind == 'arcsine':
        c = np.minimum(np.floor((np.arcsin(np.sqrt(ph)) - T0) / (T1 - T0) * K), K - 1)
        return np.sin(T0 + (c + 0.5) * (T1 - T0) / K) ** 2
    if kind == 'logit':
        c = np.minimum(np.floor((np.log(ph / (1 - ph)) + LAM) / (2 * LAM) * K), K - 1)
        return 1 / (1 + np.exp(LAM - (c + 0.5) * 2 * LAM / K))
    c = np.minimum(np.floor((ph - ETA) / (1 - 2 * ETA) * K), K - 1)
    return ETA + (c + 0.5) * (1 - 2 * ETA) / K

def lower_bounds(n, Wmax, G=2001):
    # exact Bayes risk of the best W-bit scheme, discretized Jeffreys prior (as Stage 2)
    p = np.sin(np.linspace(T0, T1, G)) ** 2
    B = binom_pmf(n, p)
    w = B.mean(axis=0)
    mu = B.T.dot(p) / G / w
    floor = np.mean(np.sum(B * kl2(p[:, None], mu[None, :]), axis=1))
    cw, cm, ch = [np.concatenate([[0.0], np.cumsum(x)])
                  for x in (w, w * mu, w * h2(mu))]
    a, b = np.ogrid[0:n + 1, 0:n + 1]
    bb = np.maximum(a, b)
    ws = cw[bb + 1] - cw[a]
    c = np.clip((cm[bb + 1] - cm[a]) / np.maximum(ws, 1e-300), 1e-12, 1 - 1e-12)
    C = np.where(b >= a, np.maximum(ws * h2(c) - (ch[bb + 1] - ch[a]), 0.0), np.inf)
    D, lower = C[0].copy(), {0: floor + C[0, n]}
    for K in range(2, 2 ** Wmax + 1):
        prev = np.concatenate([[np.inf], D[:-1]])
        D = np.minimum(D, np.min(prev[:, None] + C, axis=0))
        if K & (K - 1) == 0:
            lower[int(round(math.log2(K)))] = floor + D[n]
    return lower, floor

def test_a(n, Wmax=10):
    # d = 1: worst-case risk of each one-parameter codebook over the exact lower bound
    lb, floor = lower_bounds(n, Wmax)
    pg = np.linspace(ETA, 1 - ETA, 4001)
    Bg = binom_pmf(n, pg)
    ph = np.clip((np.arange(n + 1) + 1.0) / (n + 2), ETA, 1 - ETA)
    best, ratio = dict((k, np.inf) for k in KINDS), dict((k, []) for k in KINDS)
    for W in range(Wmax + 1):
        for k in KINDS:
            r = np.sum(Bg * kl2(pg[:, None], quant(ph, W, k)[None, :]), axis=1).max()
            best[k] = min(best[k], r)
            ratio[k].append(best[k] / lb[W])
    return ratio, floor * 2 * n

def stationary(Pt, k):
    S = 2 ** k
    A = np.zeros((S, S))
    for s in range(S):
        for a in range(2):
            A[s, (s * 2 + a) % S] += Pt[s, a]
    w, v = np.linalg.eig(A.T)
    pi = np.abs(np.real(v[:, np.argmin(np.abs(w - 1))]))
    return pi / pi.sum()

def draw(k, T, seed):
    rng = np.random.RandomState(seed)
    P1 = ETA + (1 - 2 * ETA) * rng.rand(T, 2 ** k)          # P(1 | context)
    P = np.stack([1 - P1, P1], axis=2)
    pi = np.array([stationary(P[t], k) for t in range(T)])
    return rng, P1, pi

def sim(k, ns, T=500, seed=7):
    rng, P1, pi = draw(k, T, seed)
    S, idx = 2 ** k, np.arange(T)
    s = np.array([rng.choice(S, p=pi[t]) for t in range(T)])
    cnt, snaps = np.zeros((T, S, 2)), {}
    for t in range(1, max(ns) + 1):
        a = (rng.rand(T) < P1[idx, s]).astype(int)
        cnt[idx, s, a] += 1
        s = (s * 2 + a) % S
        if t in ns:
            snaps[t] = cnt.copy()
    return P1, pi, snaps

def risk(P1, pi, q):
    return np.sum(pi * kl2(P1, q), axis=1)

def est(c1, c):
    return np.clip((c1 + 1) / (c + 2), ETA, 1 - ETA)

def check(name, value, lo, hi, rows):
    ok = lo <= value <= hi
    rows.append([name, value, lo, hi, 'PASS' if ok else 'FAIL'])
    print('  {:<58} {:>8.4f}  [{:.4g}, {:.4g}]  {}'.format(name, value, lo, hi, rows[-1][4]))

if __name__ == '__main__':
    t0, rows = time.time(), []
    print('A. d = 1, n = 10..1000, W = 0..10 (exact)')
    mx = dict((k, 0.0) for k in KINDS)
    for n in (10, 30, 100, 300, 1000):
        ratio, fl = test_a(n)
        for k in KINDS:
            mx[k] = max(mx[k], max(ratio[k]))
        if n == 10:
            check('lower-bound floor / (1/2n), n = 10', fl, 0.735, 0.745, rows)
        if n == 30:
            check('lower-bound floor / (1/2n), n = 30', fl, 0.855, 0.865, rows)
    check('max upper/lower, Stage 2 (arcsine) codebook', mx['arcsine'], 3.0, 3.5, rows)
    check('max upper/lower, one stored logit', mx['logit'], 6.0, 6.7, rows)
    print('B. N = d (one parameter per context), k = 1, 2, 500 sources')
    keep = {}
    for k in (1, 2):
        d, ns = 2 ** k, (1000, 10000, 100000)
        P1, pi, snaps = sim(k, ns)
        keep[k] = (P1, pi, snaps)
        for n in ns:
            c = snaps[n]
            ph = est(c[:, :, 1], c.sum(axis=2))
            fl = risk(P1, pi, ph).mean()
            check('floor / (d/2n), d = %d, n = %d' % (d, n), fl * 2 * n / d, 0.91, 1.035, rows)
            for kind in KINDS:
                b = next(b for b in range(20)
                         if risk(P1, pi, quant(ph, b, kind)).mean() <= 2 * fl)
                check('threshold bits - (1/2)log2(n/d), %s, d = %d, n = %d' % (kind, d, n),
                      b - 0.5 * math.log2(n / d), -1.0, 1.0, rows)
    print('C. N < d: misspecification floors, order-2 sources, 4000 sources')
    _, P1, pi = draw(2, 4000, 11)
    q0 = np.sum(pi * P1, axis=1, keepdims=True) * np.ones_like(P1)
    j, q1 = np.arange(4) % 2, np.zeros_like(P1)
    for jj in (0, 1):
        m = j == jj
        q1[:, m] = (np.sum(pi[:, m] * P1[:, m], axis=1) / np.sum(pi[:, m], axis=1))[:, None]
    check('median floor, order-0 model (N = 1), nats/token',
          np.median(risk(P1, pi, q0)), 0.1075, 0.1085, rows)
    check('median floor, order-1 model (N = 2), nats/token',
          np.median(risk(P1, pi, q1)), 0.0535, 0.0545, rows)
    print('D. below one bit per parameter, d = 4, n = 1e4')
    P1, pi, snaps = keep[2]
    c = snaps[10000]
    c0 = c.sum(axis=1)
    ph0 = np.repeat(est(c0[:, 1], c0.sum(axis=1))[:, None], 4, axis=1)
    ph2 = est(c[:, :, 1], c.sum(axis=2))
    r0 = [risk(P1, pi, quant(ph0, W, 'arcsine')).mean() for W in range(4)]
    r2 = [risk(P1, pi, quant(ph2, b, 'arcsine')).mean() for b in range(5)]
    check('risk at W = 0 (nats)', r0[0], 0.195, 0.205, rows)
    check('best risk with W < 4 bits (nats)', min(r0), 0.13, 0.14, rows)
    check('risk at one bit per parameter, W = 4 (nats)', r2[1], 0.0625, 0.0635, rows)
    check('risk ratio per further bit per parameter (mean)',
          np.mean([r2[i] / r2[i + 1] for i in (1, 2, 3)]), 3.6, 3.9, rows)
    with open('fbpc_corner.csv', 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['check', 'value', 'low', 'high', 'status'])
        out.writerows(rows)
    print('%d of %d checks pass; %.0f s'
          % (sum(r[4] == 'PASS' for r in rows), len(rows), time.time() - t0))
