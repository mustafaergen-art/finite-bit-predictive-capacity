# FBPC corner cases and Stage 4b: handoff v1 (Jetson Orin Nano, 2026-12-01)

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
- **Outputs.** fbpc_stage4b.csv (2,970 rows), fbpc_stage4b_summary.csv (270 models), stage4b_run.log and fbpc_stage4b_versions.json. Stage 4 files are untouched.

## 3. Results (median and min–max over 3 sources × 3 seeds = 9 models per row)

Knee, overhead and overhead/(N/d) are computed on the best-validation checkpoint, as in Stage 4. The final-checkpoint efficiency is shown next to the best-validation one because the two differ strongly (see Q1 and deviation 4).
‡ marks a cell where one model's rate at the knee fell below the lattice scheme's floor, so W_lattice is undefined; that model is excluded from the overhead median. There are 4 such models in total, and 1 model has no knee (the 16-bit rate was already more than 10% above FP32).

### Order k = 1 (d = 2)

| width | N | N/d | n | efficiency, best-val (protocol) | efficiency, final ckpt | knee b* median (range) | overhead median (min–max) | overhead/(N/d) |
|---|---|---|---|---|---|---|---|---|
| 1 | 34 | 17.0 | 10^3 | 0.68 (0.20–43.24) | 0.53 (0.28–43.48) | 2 (2–2) | 103 (84–129) | 6.06 |
| 1 | 34 | 17.0 | 10^4 | 1.54 (0.27–434.36) | 0.92 (0.38–422.52) | 2 (2–2) | 72 (50–129) | 4.24 |
| 1 | 34 | 17.0 | 10^5 | 9.43 (3.36–4228.66) | 8.36 (2.77–4225.06) | 2 (2–2) | 72 (58–129) | 4.22 |
| 2 | 90 | 45.0 | 10^3 | 0.33 (0.18–43.47) | 0.48 (0.29–43.03) | 5 (2–7) | 222 (129–243) | 4.92 |
| 2 | 90 | 45.0 | 10^4 | 2.36 (0.37–432.67) | 0.90 (0.30–422.44) | 5 (2–8) | 151 (91–272) | 3.36 |
| 2 | 90 | 45.0 | 10^5 | 9.48 (5.35–4229.32) | 8.36 (0.02–4226.10) | 4 (2–8) | 139 (110–258) | 3.09 |
| 4 | 274 | 137.0 | 10^3 | 0.31 (0.08–2.93) | 0.53 (0.17–0.97) | 7 (4–10) | 506 (325–688) | 3.69 |
| 4 | 274 | 137.0 | 10^4 | 2.13 (0.86–10.62) | 0.52 (0.15–1.76) | 7 (3–10) | 427 (201–673) | 3.11 |
| 4 | 274 | 137.0 | 10^5 | 8.32 (3.56–34.28) | 2.60 (0.35–3.43) | 5 (3–7) | 277 (198–408) | 2.02 |
| 8 | 930 | 465.0 | 10^3 | 0.44 (0.24–2.04) | 0.64 (0.24–0.82) | 7 (4–10) | 1764 (1043–2034) | 3.79 |
| 8 | 930 | 465.0 | 10^4 | 0.87 (0.02–2.95) | 0.53 (0.07–1.16) | 10 (5–12) | 926 (742–1523) | 1.99 |
| 8 | 930 | 465.0 | 10^5 | 4.15 (1.06–10.34) | 0.75 (0.14–2.43) | 8 (6–12) | 989 (621–1233) | 2.13 |
| 16 | 3394 | 1697.0 | 10^3 | 1.39 (0.07–4.07) | 0.52 (0.17–0.80) | 6.5 (4–10) | 4521 (3208–5690) ‡ | 2.66 |
| 16 | 3394 | 1697.0 | 10^4 | 2.79 (0.14–3.86) | 0.53 (0.15–0.76) | 7 (4–10) | 3847 (1711–6782) | 2.27 |
| 16 | 3394 | 1697.0 | 10^5 | 3.76 (2.04–10.69) | 0.67 (0.08–3.62) | 8 (6–12) | 3298 (2218–5566) | 1.94 |

### Order k = 2 (d = 4)

| width | N | N/d | n | efficiency, best-val (protocol) | efficiency, final ckpt | knee b* median (range) | overhead median (min–max) | overhead/(N/d) |
|---|---|---|---|---|---|---|---|---|
| 1 | 35 | 8.8 | 10^3 | 10.42 (2.66–39.34) | 10.82 (2.58–39.21) | 2 (2–2) | 72 (55–82) | 8.18 |
| 1 | 35 | 8.8 | 10^4 | 106.14 (26.41–391.94) | 103.85 (25.62–391.92) | 2 (2–2) | 72 (55–82) | 8.21 |
| 1 | 35 | 8.8 | 10^5 | 1038.87 (256.87–3918.95) | 1037.94 (256.09–3918.95) | 2 (2–2) | 72 (55–82) | 8.18 |
| 2 | 92 | 23.0 | 10^3 | 10.39 (2.77–39.39) | 10.98 (2.57–35.34) | 2 (2–4) | 133 (101–160) | 5.79 |
| 2 | 92 | 23.0 | 10^4 | 107.31 (24.17–392.07) | 103.99 (23.40–391.98) | 3 (2–6) | 141 (102–165) | 6.12 |
| 2 | 92 | 23.0 | 10^5 | 1038.79 (47.30–3918.79) | 1037.88 (38.37–3919.48) | 4 (2–6) | 139 (80–176) | 6.04 |
| 4 | 278 | 69.5 | 10^3 | 1.82 (0.32–2.42) | 1.64 (1.17–3.14) | 5 (4–7) | 255 (194–332) ‡ | 3.68 |
| 4 | 278 | 69.5 | 10^4 | 2.33 (0.45–7.21) | 0.64 (0.11–1.59) | 7 (5–10) | 194 (151–283) | 2.79 |
| 4 | 278 | 69.5 | 10^5 | 1.88 (0.50–12.60) | 1.42 (0.38–7.56) | 8 (5–10) | 165 (104–169) ‡ | 2.38 |
| 8 | 938 | 234.5 | 10^3 | 1.42 (0.88–3.19) | 1.73 (1.10–2.94) | 4 (3–6) | 503 (436–906) | 2.15 |
| 8 | 938 | 234.5 | 10^4 | 4.11 (0.31–9.58) | 0.93 (0.20–1.46) | 5 (3–7) | 461 (318–552) | 1.97 |
| 8 | 938 | 234.5 | 10^5 | 4.87 (0.34–12.04) | 0.68 (0.14–1.66) | 6 (5–8) | 399 (214–550) ‡ | 1.70 |
| 16 | 3410 | 852.5 | 10^3 | 1.75 (1.08–2.68) | 1.54 (1.01–3.03) | 7 (4–8) | 2187 (1458–3616) | 2.57 |
| 16 | 3410 | 852.5 | 10^4 | 2.74 (0.50–153.91) | 0.56 (0.10–153.01) | 7 (3–12) | 2159 (1551–2775) | 2.53 |
| 16 | 3410 | 852.5 | 10^5 | 3.16 (0.96–23.09) | 1.29 (0.28–2.02) | 8 (5–12) | 1507 (1196–2276) | 1.77 |

## 4. Answers

**Q1. Misspecification floor: widths 1 and 2 fail; widths ≥ 4 track d/2n.**
The test is the slope of log L_final against log n, with L_final the median over seeds for each source. A slope near −1 means the rate tracks d/2n; a slope near 0 means it has hit a floor.
- Width 1 is constant, as expected. For k=2 the slope is 0.00 for all three sources, with rates of 7.8e-2, 2.1e-2 and 5.1e-3; efficiency climbs from 10 to 1,039 as n grows. For k=1, source 2 sits at 4.2e-2 for every n. Sources 0 and 1 reach their order-0 floors (8e-5 and 3e-5) by n=1e4, because P(·|0) ≈ P(·|1) for those two.
- **Width 2 also fails.** That goes beyond the brief's expectation. For k=2 its rates equal width 1's to two digits, so it learned nothing beyond the constant predictor. For k=1 it is unstable: on source 2 at n=1e5, two seeds collapse to 4.2e-2 and one reaches 2.2e-7. On sources 0 and 1 it sits on the same order-0 floor as width 1.
- Likely mechanism for width 2 (not verified by a separate experiment): for a 2-vector, LayerNorm returns ±(1,−1) up to ε, so it acts as a sign function. Its gradient is close to 0 unless the two coordinates are within about √ε = 3e-3 of each other. The model can therefore produce at most two distinct predictors, and the partition of contexts between them is essentially fixed at initialization.
- Widths 4, 8 and 16 track d/2n. For k=2 the per-source slopes are −0.93 to −1.29, and the median final-checkpoint efficiency stays between 0.56 and 1.73 across n. For k=1 the slopes are −0.42 to −1.19; they are noisier because, with d=2, one source's estimation error is close to a χ²₂ (exponential) draw. The median final-checkpoint efficiency is 0.52–0.75, except 2.60 for width 4 at n=1e5. For comparison, the Laplace estimator on the same samples scores 0.16–0.34 (k=1) and 0.48–1.17 (k=2).
- **Checkpoint choice matters a lot here.** With the best-validation checkpoint, k=1 widths 4–16 reach efficiencies of 2–9 at n=1e4–1e5. Those models have not hit a floor; the checkpoint choice causes it. The median best step is 42% of the budget, and the validation set has only 0.1n tokens, so the selected checkpoint partly fits the noise in the validation sample. The final checkpoints show no floor at those widths.

**Q2. overhead/(N/d) is not near 1.4–2.0 when N/d is small. It approaches that range only for widths 8–16 at the largest n.**
- **Valid widths (4–16, N/d = 69.5 to 1697).** overhead/(N/d) ranges from 1.70 to 3.79. It falls as n grows: at n=1e5 it is 1.70–2.38, at n=1e3 it is 2.15–3.79.
- **Widths 1–2 (N/d = 8.8 to 45),** the only small-N/d models, give 3.1–8.2. Those models are misspecified, so their overhead is measured against a floor rate and isn't comparable.
- **N/d can't be made small enough here.** This model family can't reach N/d of order 1: the smallest that still learns is 69.5 (width 4, k=2).
- These overheads come from the best-validation checkpoints, whose rates are inflated. A higher rate at the knee means the lattice scheme needs fewer bits to match it (smaller W_lattice), which raises the ratio. On final checkpoints the values would most likely be lower.

**Q3. The knee rises with n, but at about 1 bit per decade, not 1.7.**
- **k=2, widths 4–16.** Mean knee per n: width 4 gives 5.7, 7.3, 8.0; width 8 gives 4.6, 4.8, 6.6; width 16 gives 6.1, 7.8, 7.9. The per-width slopes are 1.17, 1.00 and 0.89 bits per decade, and the pooled slope is **1.02 bits per decade**, against (1/2)·log₂10 = 1.66.
- **k=1, widths 4–16.** The pooled slope is **0.09 bits per decade**. Width 4 falls by 1.1, width 8 rises by 0.4, width 16 rises by 1.0. Individual knees range from 3 to 12 bits within a single cell, which is too noisy to resolve the trend.
- **Caveat.** The knee is measured relative to the best-validation FP32 rate. That rate is inflated most at large n, which loosens the 10% tolerance and lowers the knee exactly where the prediction says it should be highest. Both slopes are therefore probably biased low. The test should be repeated on final checkpoints (see recommendation).

## 5. Deviations from the brief

1. **CPU, not GPU.** These models are small enough that the CPU is faster: 67 s against 140 s for one n=1e5 model. The run used 4 worker processes with 1 thread each and took 62 minutes for the sweep plus 270 models. An earlier launch that forked its workers deadlocked after 19 sweep runs and was discarded (log kept as stage4b_run_deadlocked.log). The relaunch spawns fresh worker processes and gives identical numbers.
2. **Exact excess rate.** The model sees exactly k tokens, so its prediction depends only on the context s (2ᵏ values). The rate is computed exactly as Σ_s π(s) D(P(·|s) ‖ Q(·|s)) instead of being averaged over fresh tokens. Each training step evaluates the model once on all 2ᵏ contexts and gathers the minibatch log-likelihoods, which is the same as running it on every window. Validation loss is computed from held-out context counts.
3. **LR at the edge of the grid.** Six of the ten (order, width) cells chose 3e-4 or 1e-2. For widths 1–2 the sweep is uninformative, because the rate is flat across learning rates.
4. **Best-validation selection breaks down here.** The brief asks for knee and overhead on the protocol checkpoint, and section 3 reports them that way. With a validation set of only 0.1n tokens, the best-validation checkpoint is worse than the final one at n ≥ 1e4 (widths 4–16): per model the median ratio is 4.3× and the 90th percentile 22×; per cell the medians differ by 1.3–7.1×. That distorts Q1, and probably Q2 and Q3.
5. **N/d can't be made small enough to test Q2.** See Q2.

## 6. Recommendation

Rerun the knee, overhead and overhead/(N/d) on the **final** checkpoint. It uses the same script with the quantized model switched from best-validation to final, writes new files, and takes about 1 hour on 4 CPU workers. This is the main uncertainty in Q2 and Q3.
