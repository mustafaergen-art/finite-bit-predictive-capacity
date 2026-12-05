# FBPC corner cases and Stage 4b: handoff v2 (Jetson Orin Nano, 2026-12-02)

**v2 changes from v1.** Knee, overhead and overhead/(N/d) are now computed on the final checkpoint (run 2). The run-1 best-validation numbers remain in fbpc_stage4b_summary.csv. Retraining reproduced every run-1 model exactly: the best-validation and final rates match for all 270 models (max relative difference 0). Q1 is unchanged; Q2 and Q3 are revised below.

## 1. Table 3 reproduction (fbpc_corner.py, unedited; CPU, NumPy 1.26.4, Python 3.12.3)

Result: **34 of 34 checks pass** (20 s). Three checks pass with little margin:
- floor/(d/2n) for d=2, n=1e5 is 0.9132 (lower limit 0.91);
- floor/(d/2n) for d=4, n=1e4 is 1.0338 (upper limit 1.035);
- the order-0 floor is 0.1083 (upper limit 0.1085).

```
A. d = 1, n = 10..1000, W = 0..10 (exact)
  lower-bound floor / (1/2n), n = 10                           0.7400  [0.735, 0.745]  PASS
  lower-bound floor / (1/2n), n = 30                           0.8563  [0.855, 0.865]  PASS
  max upper/lower, Stage 2 (arcsine) codebook                  3.4704  [3, 3.5]  PASS
  max upper/lower, one stored logit                            6.6251  [6, 6.7]  PASS
B. N = d (one parameter per context), k = 1, 2, 500 sources
  floor / (d/2n), d = 2, n = 1000                              0.9543  [0.91, 1.035]  PASS
  threshold bits - (1/2)log2(n/d), arcsine, d = 2, n = 1000    0.5171  [-1, 1]  PASS
  threshold bits - (1/2)log2(n/d), logit, d = 2, n = 1000      0.5171  [-1, 1]  PASS
  threshold bits - (1/2)log2(n/d), p, d = 2, n = 1000          0.5171  [-1, 1]  PASS
  floor / (d/2n), d = 2, n = 10000                             0.9918  [0.91, 1.035]  PASS
  threshold bits - (1/2)log2(n/d), arcsine, d = 2, n = 10000  -0.1439  [-1, 1]  PASS
  threshold bits - (1/2)log2(n/d), logit, d = 2, n = 10000     0.8561  [-1, 1]  PASS
  threshold bits - (1/2)log2(n/d), p, d = 2, n = 10000        -0.1439  [-1, 1]  PASS
  floor / (d/2n), d = 2, n = 100000                            0.9132  [0.91, 1.035]  PASS
  threshold bits - (1/2)log2(n/d), arcsine, d = 2, n = 100000   0.1952  [-1, 1]  PASS
  threshold bits - (1/2)log2(n/d), logit, d = 2, n = 100000    0.1952  [-1, 1]  PASS
  threshold bits - (1/2)log2(n/d), p, d = 2, n = 100000        0.1952  [-1, 1]  PASS
  floor / (d/2n), d = 4, n = 1000                              0.9636  [0.91, 1.035]  PASS
  threshold bits - (1/2)log2(n/d), arcsine, d = 4, n = 1000    0.0171  [-1, 1]  PASS
  threshold bits - (1/2)log2(n/d), logit, d = 4, n = 1000      0.0171  [-1, 1]  PASS
  threshold bits - (1/2)log2(n/d), p, d = 4, n = 1000          0.0171  [-1, 1]  PASS
  floor / (d/2n), d = 4, n = 10000                             1.0338  [0.91, 1.035]  PASS
  threshold bits - (1/2)log2(n/d), arcsine, d = 4, n = 10000   0.3561  [-1, 1]  PASS
  threshold bits - (1/2)log2(n/d), logit, d = 4, n = 10000     0.3561  [-1, 1]  PASS
  threshold bits - (1/2)log2(n/d), p, d = 4, n = 10000         0.3561  [-1, 1]  PASS
  floor / (d/2n), d = 4, n = 100000                            1.0290  [0.91, 1.035]  PASS
  threshold bits - (1/2)log2(n/d), arcsine, d = 4, n = 100000  -0.3048  [-1, 1]  PASS
  threshold bits - (1/2)log2(n/d), logit, d = 4, n = 100000    0.6952  [-1, 1]  PASS
  threshold bits - (1/2)log2(n/d), p, d = 4, n = 100000        0.6952  [-1, 1]  PASS
C. N < d: misspecification floors, order-2 sources, 4000 sources
  median floor, order-0 model (N = 1), nats/token              0.1083  [0.1075, 0.1085]  PASS
  median floor, order-1 model (N = 2), nats/token              0.0541  [0.0535, 0.0545]  PASS
D. below one bit per parameter, d = 4, n = 1e4
  risk at W = 0 (nats)                                         0.2016  [0.195, 0.205]  PASS
  best risk with W < 4 bits (nats)                             0.1349  [0.13, 0.14]  PASS
  risk at one bit per parameter, W = 4 (nats)                  0.0630  [0.0625, 0.0635]  PASS
  risk ratio per further bit per parameter (mean)              3.7086  [3.6, 3.9]  PASS
34 of 34 checks pass; 20 s
```

## 2. Stage 4b setup (fbpc_stage4b.py)

- **Sources.** V=2, η=0.02, order k=1 (d=2) and k=2 (d=4). Each order has 3 test sources and 1 held-out source for the LR sweep, all with rows drawn from Dirichlet(1,1) mapped to [η, 1−η].
- **Model.** The Stage 4 pre-norm block (`nn.TransformerEncoderLayer`, FF = 4·width) with 1 layer, 1 head, context window k, and widths 1, 2, 4, 8, 16. Parameter counts:
  - k=1: N = 34, 90, 274, 930, 3394, so N/d = 17, 45, 137, 465, 1697;
  - k=2: N = 35, 92, 278, 938, 3410, so N/d = 8.8, 23, 69.5, 234.5, 852.5.
- **Data.** n ∈ {1e3, 1e4, 1e5}, with the last 10% held out for validation, and 3 seeds. Only the prediction that follows a full k-token window is trained and scored.
- **Training.** AdamW (weight decay 0.01), 300-step warmup, cosine decay to 1% of peak, batch 256, and 3k/3k/8k steps for n = 1e3/1e4/1e5. Validation runs every 250 steps. Both the best-validation and the final checkpoint are recorded.
- **LR sweep.** Run on the held-out source at n=1e4 over {3e-4, 1e-3, 3e-3, 1e-2}, scored by the final-checkpoint FP32 rate. Chosen values:
  - k=1, by width 1/2/4/8/16: 1e-3, 1e-2, 1e-2, 3e-4, 3e-4;
  - k=2, by width 1/2/4/8/16: 1e-2, 1e-2, 3e-3, 1e-2, 3e-4.
- **Quantization and metrics.** Identical to Stage 4. The code imports `quantize_model` and `lattice_bits_for` from fbpc_stage4.py. The b grid is {16, 12, 10, 8, 7, 6, 5, 4, 3, 2}, with fp16 scales, biases and LayerNorm. Definitions:
  - efficiency = FP32 rate / (d/2n);
  - knee b* is the smallest b for which every b' ≥ b stays within 10% of FP32;
  - overhead = W_net(b*)/W_lattice, where W_lattice comes from the Stage 3 grid scheme (Laplace estimate on the same n tokens) for (V,k) = (2,1) and (2,2).
- **Outputs.**
  - Run 1 (best-validation checkpoint quantized): fbpc_stage4b.csv, fbpc_stage4b_summary.csv, stage4b_run.log, fbpc_stage4b_versions.json; code frozen as fbpc_stage4b_bestval.py.
  - Run 2 (final checkpoint quantized, `--checkpoint final`, learning rates reused from run 1): fbpc_stage4b_final.csv, fbpc_stage4b_final_summary.csv, stage4b_final_run.log. Its summary also records the best-validation rate (column rate_bestval_fp32).
  - Stage 4 files are untouched.

## 3. Results: final checkpoint (median and min–max over 3 sources × 3 seeds = 9 models per row)

Efficiency is shown for both checkpoints. The knee and overhead columns use the final checkpoint.
- **"no knee"**: even 16-bit quantization raises the rate by more than 10%. These are always models whose final rate is very small; biases and LayerNorm stay fp16 at every b, so their error has a fixed size. Their knee would lie above 16 bits, so the knee median is censored from above. There are 11 such models in total, 5 of them in k=1, width 16, n=1e5.
- **‡m**: m models have a rate at the knee below the lattice scheme's floor, so W_lattice is undefined; they are left out of the overhead columns. There are 7 such models.

### Order k = 1 (d = 2)

| width | N | N/d | n | efficiency (final ckpt) | efficiency (best-val ckpt) | knee b* median (range) | overhead median (min–max) | overhead/(N/d) median (min–max) |
|---|---|---|---|---|---|---|---|---|
| 1 | 34 | 17.0 | 10^3 | 0.53 (0.28–43.48) | 0.68 (0.20–43.24) | 2 (2–2) | 89 (86–129) | 5.23 (5.04–7.61) |
| 1 | 34 | 17.0 | 10^4 | 0.92 (0.38–422.52) | 1.54 (0.27–434.36) | 2 (2–2) | 72 (58–129) | 4.22 (3.41–7.59) |
| 1 | 34 | 17.0 | 10^5 | 8.36 (2.77–4225.06) | 9.43 (3.36–4228.66) | 2 (2–2) | 58 (47–129) | 3.41 (2.79–7.59) |
| 2 | 90 | 45.0 | 10^3 | 0.48 (0.29–43.03) | 0.33 (0.18–43.47) | 4 (2–7) | 203 (135–243) | 4.50 (3.01–5.39) |
| 2 | 90 | 45.0 | 10^4 | 0.90 (0.30–422.44) | 2.36 (0.37–432.67) | 7 (2–8) | 150 (127–243) | 3.34 (2.83–5.40) |
| 2 | 90 | 45.0 | 10^5 | 8.36 (0.02–4226.10) | 9.48 (5.35–4229.32) | 3.5 (2–6) (1 no knee) | 135 (111–257) | 2.99 (2.46–5.70) |
| 4 | 274 | 137.0 | 10^3 | 0.53 (0.17–0.97) | 0.31 (0.08–2.93) | 4 (2–8) | 490 (312–546) ‡1 | 3.57 (2.28–3.99) |
| 4 | 274 | 137.0 | 10^4 | 0.52 (0.15–1.76) | 2.13 (0.86–10.62) | 7 (5–10) | 319 (233–480) | 2.33 (1.70–3.50) |
| 4 | 274 | 137.0 | 10^5 | 2.60 (0.35–3.43) | 8.32 (3.56–34.28) | 7.5 (7–10) (1 no knee) | 319 (273–385) | 2.33 (1.99–2.81) |
| 8 | 930 | 465.0 | 10^3 | 0.64 (0.24–0.82) | 0.44 (0.24–2.04) | 7 (4–10) | 1585 (700–2183) ‡1 | 3.41 (1.51–4.69) |
| 8 | 930 | 465.0 | 10^4 | 0.53 (0.07–1.16) | 0.87 (0.02–2.95) | 10 (8–12) (1 no knee) | 1113 (695–1405) | 2.39 (1.49–3.02) |
| 8 | 930 | 465.0 | 10^5 | 0.75 (0.14–2.43) | 4.15 (1.06–10.34) | 10 (10–12) (2 no knee) | 886 (604–1121) | 1.91 (1.30–2.41) |
| 16 | 3394 | 1697.0 | 10^3 | 0.52 (0.17–0.80) | 1.39 (0.07–4.07) | 8 (4–10) | 5180 (3682–7314) | 3.05 (2.17–4.31) |
| 16 | 3394 | 1697.0 | 10^4 | 0.53 (0.15–0.76) | 2.79 (0.14–3.86) | 8 (6–12) | 3362 (1981–4839) | 1.98 (1.17–2.85) |
| 16 | 3394 | 1697.0 | 10^5 | 0.67 (0.08–3.62) | 3.76 (2.04–10.69) | 8.5 (7–12) (5 no knee) | 2481 (1574–3829) | 1.46 (0.93–2.26) |

### Order k = 2 (d = 4)

| width | N | N/d | n | efficiency (final ckpt) | efficiency (best-val ckpt) | knee b* median (range) | overhead median (min–max) | overhead/(N/d) median (min–max) |
|---|---|---|---|---|---|---|---|---|
| 1 | 35 | 8.8 | 10^3 | 10.82 (2.58–39.21) | 10.42 (2.66–39.34) | 2 (2–2) | 72 (55–82) | 8.23 (6.25–9.32) |
| 1 | 35 | 8.8 | 10^4 | 103.85 (25.62–391.92) | 106.14 (26.41–391.94) | 2 (2–2) | 72 (55–82) | 8.18 (6.32–9.32) |
| 1 | 35 | 8.8 | 10^5 | 1037.94 (256.09–3918.95) | 1038.87 (256.87–3918.95) | 2 (2–2) | 72 (55–82) | 8.18 (6.32–9.32) |
| 2 | 92 | 23.0 | 10^3 | 10.98 (2.57–35.34) | 10.39 (2.77–39.39) | 2 (2–3) | 134 (101–159) | 5.81 (4.40–6.89) |
| 2 | 92 | 23.0 | 10^4 | 103.99 (23.40–391.98) | 107.31 (24.17–392.07) | 2 (2–4) | 133 (102–158) | 5.78 (4.43–6.87) |
| 2 | 92 | 23.0 | 10^5 | 1037.88 (38.37–3919.48) | 1038.79 (47.30–3918.79) | 2 (2–4) | 134 (75–167) | 5.84 (3.25–7.25) |
| 4 | 278 | 69.5 | 10^3 | 1.64 (1.17–3.14) | 1.82 (0.32–2.42) | 5 (3–7) | 243 (193–341) | 3.50 (2.77–4.91) |
| 4 | 278 | 69.5 | 10^4 | 0.64 (0.11–1.59) | 2.33 (0.45–7.21) | 7 (6–10) | 171 (145–222) ‡1 | 2.46 (2.09–3.20) |
| 4 | 278 | 69.5 | 10^5 | 1.42 (0.38–7.56) | 1.88 (0.50–12.60) | 7 (5–10) | 136 (116–168) ‡1 | 1.96 (1.67–2.42) |
| 8 | 938 | 234.5 | 10^3 | 1.73 (1.10–2.94) | 1.42 (0.88–3.19) | 3 (2–6) | 545 (436–833) ‡1 | 2.32 (1.86–3.55) |
| 8 | 938 | 234.5 | 10^4 | 0.93 (0.20–1.46) | 4.11 (0.31–9.58) | 6 (5–10) | 404 (323–638) | 1.72 (1.38–2.72) |
| 8 | 938 | 234.5 | 10^5 | 0.68 (0.14–1.66) | 4.87 (0.34–12.04) | 7 (6–8) | 373 (295–404) ‡2 | 1.59 (1.26–1.72) |
| 16 | 3410 | 852.5 | 10^3 | 1.54 (1.01–3.03) | 1.75 (1.08–2.68) | 5 (4–8) | 2183 (1457–3649) | 2.56 (1.71–4.28) |
| 16 | 3410 | 852.5 | 10^4 | 0.56 (0.10–153.01) | 2.74 (0.50–153.91) | 7.5 (3–12) (1 no knee) | 1929 (1383–2158) | 2.26 (1.62–2.53) |
| 16 | 3410 | 852.5 | 10^5 | 1.29 (0.28–2.02) | 3.16 (0.96–23.09) | 10 (7–12) | 1436 (1196–1621) | 1.68 (1.40–1.90) |

## 4. Answers

**Q1. Misspecification floor: widths 1 and 2 fail; widths ≥ 4 track d/2n.** This is unchanged from v1, since the final-checkpoint rates are identical.
- Width 1 is constant. For k=2 the log-log slope of rate against n is 0.00 on all 3 sources, with floors of 7.8e-2, 2.1e-2 and 5.1e-3; efficiency rises from 10 to 1,039 across n. For k=1, source 2 stays at 4.2e-2. Sources 0 and 1 have nearly equal rows, so they reach their order-0 floors (8e-5 and 3e-5) by n=1e4.
- Width 2 also fails, which goes beyond the brief's expectation. For k=2 it is indistinguishable from width 1. For k=1 it is seed-dependent: on source 2 at n=1e5, two seeds sit at 4.2e-2 and one reaches 2.2e-7.
- Likely mechanism (not tested separately): LayerNorm of 2 units outputs ±(1,−1) up to ε, so it acts as a sign function with almost no gradient. The model can then hold at most two predictors, and how the contexts split between them is fixed at initialization.
- Widths 4–16 track d/2n. The per-source slopes of the final-checkpoint rate are −0.93 to −1.29 for k=2 and −0.42 to −1.19 for k=1; k=1 is noisier because one d=2 source's error is close to a χ²₂ draw. The median final-checkpoint efficiency is 0.56–1.73 for k=2 and 0.52–0.75 for k=1, except 2.60 for k=1, width 4, n=1e5. The Laplace estimator on the same samples scores 0.16–0.34 for k=1 and 0.48–1.17 for k=2.
- The best-validation checkpoint would wrongly suggest a floor for k=1 at widths 4–16: its efficiency is 2–9 at n ≥ 1e4. Per model it is a median 4.3× worse than the final checkpoint, and 22× worse at the 90th percentile. The validation set has only 0.1n tokens, and selecting on it partly fits that set's noise.

**Q2. overhead/(N/d) reaches about 1.5–2.3 once n ≥ 1e4, but at n = 1e3 it is 2.3–3.6. A genuinely small N/d cannot be tested with this model.**

Median overhead/(N/d) for the widths that learn (4, 8, 16):

| | k=1, N/d = 137 / 465 / 1697 | k=2, N/d = 69.5 / 234.5 / 852.5 |
|---|---|---|
| n = 1e3 | 3.57 / 3.41 / 3.05 | 3.50 / 2.32 / 2.56 |
| n = 1e4 | 2.33 / 2.39 / 1.98 | 2.46 / 1.72 / 2.26 |
| n = 1e5 | 2.33 / 1.91 / 1.46 | 1.96 / 1.59 / 1.68 |

- At n = 1e5, four of the six cells fall inside 1.4–2.0; the exceptions are 2.33 for k=1, width 4 and 1.96 for k=2, width 4, which are at or just above the top of the band.
- The ratio falls with n and, more weakly, with N/d. That is the opposite of what "near 1.4–2.0 when N/d is small" predicts, although the smallest valid N/d here is 69.5, which is not small.
- Widths 1–2 (N/d = 8.8 to 45) give 3.0–8.2. They are misspecified, so W_lattice is measured against a floor rate and isn't comparable.
- Compared with v1 (best-validation checkpoint), 10 of the 12 cells at n ≥ 1e4 are 5–25% lower, as expected once the inflated best-validation rates are gone. Two k=1 cells rose: width 4 at n=1e5 by 15% and width 8 at n=1e4 by 20%.

**Q3. Roughly yes. The knee rises by 1.3–1.5 bits per decade, against the predicted 1.66, and the shortfall is plausibly due to censoring.**
- k=2, widths 4–16: the mean knee per n is 5.2→7.2→7.0 (width 4), 3.7→6.3→6.9 (width 8) and 5.8→7.9→9.7 (width 16). Per-width slopes are 0.89, 1.61 and 1.94 bits per decade, and the pooled slope is **1.48**.
- k=1, widths 4–16: per-width slopes are 1.56, 1.86 and 0.53, and the pooled slope is **1.31**. The width-16 slope is held down by censoring: at n=1e5, 5 of its 9 models have no knee (above 16 bits) and are left out.
- In v1, with best-validation checkpoints, the pooled slopes were 1.02 (k=2) and 0.09 (k=1). The final checkpoint removes most of that gap.
- Individual knees still scatter by ±2–3 bits within a cell, so the slope uncertainty is a few tenths of a bit per decade.

## 5. Deviations from the brief

1. **CPU, not GPU.** These models are small enough that the CPU is faster: 67 s against 140 s for one n=1e5 model. Each run used 4 worker processes with 1 thread each and took about 1 hour. An earlier launch that forked its workers deadlocked after 19 sweep runs and was discarded (log kept as stage4b_run_deadlocked.log); the relaunch spawns fresh worker processes.
2. **Exact excess rate.** The model sees only k tokens, so the rate is computed exactly as Σ_s π(s) D(P(·|s) ‖ Q(·|s)) over the 2ᵏ contexts, instead of being averaged over fresh tokens. Training gathers the minibatch log-likelihoods from a single evaluation of all 2ᵏ contexts, which is the same as running the model on every window.
3. **LR at the edge of the grid.** Six of the ten (order, width) cells chose 3e-4 or 1e-2. For widths 1–2 the choice is uninformative, because the rate is flat across learning rates.
4. **Final checkpoint for knee and overhead.** Stage 4 used the best-validation checkpoint. With a validation set of only 0.1n tokens, that selection fits validation noise, so v2 uses the final checkpoint. Run 1 keeps the protocol numbers.
5. **Censored knees.** 11 models have no knee at b ≤ 16 because biases and LayerNorm are stored as fp16 at every b, and 7 have a rate at the knee below the lattice floor. Both groups are excluded from medians and fits, and both are concentrated at large n and width.
6. **N/d cannot be made small.** The smallest valid N/d is 69.5, so Q2's small-N/d regime can't be reached with this model family.
