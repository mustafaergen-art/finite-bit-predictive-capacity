# FBPC Stage 4 (v3) — final findings, 2026-11-29

Paper: "Finite-Bit Predictive Capacity for Sequential Models" (target: IEEE Trans. Inf. Theory).
Conjecture: R* ≍ min{log V, d/n + 2^(−2W/d)}, storage threshold W ≈ (d/2)log2(n/d).

## Stages 1–3: done, all Appendix A.6 criteria pass
- Storage slope / (−2/d): 1.000–1.012 for all 7 sources (d = 1,2,3,4,7,12,48).
- Sampling floor / (d/2n): 0.92–1.06 for n/d ≥ 100.
- Additivity error ≤ 6.9%.
- Crossover W× / (d/2)log2(n/d): within 7% for n/d ≥ 100; worst +16% at n/d < 25.
- Stage 2 (V=2) upper/lower bound ratio: peak 3.36/3.44/3.47 at W=1 (n=100/300/1000); 1.03–1.05 at W=10.

## Stage 4 setup
- Source: order-2 Markov, V=4, d=48, η=0.02. Three test sources plus a fourth source held out for the LR sweep.
- Model: 2-layer causal transformer, 4 heads, context 32. Width 64 has 102,660 params; width 32 has 26,756.
- Training: AdamW, warmup + cosine, fixed budget (3k/8k/20k steps for n = 1e4/1e5/1e6), 3 seeds.
- Quantization: symmetric per-row b-bit codes, b ∈ {16,12,10,8,7,6,5,4,3,2}, with fp16 scales, biases and LayerNorm.
- Metrics:
  - eff = FP32 excess rate divided by d/2n (the Laplace estimator's own ratio, laplace_eff, is 0.5–1.04).
  - knee b* = smallest b with all larger b within 10% of FP32.
  - overhead = W_net(b*) divided by the bits the Stage 3 lattice scheme needs for the same rate.
- LR sweep (held-out source, n=1e5): chose width 64 → 1e-4 (lowest value tried) and width 32 → 5e-4.

## Final results: 54 of 54 models (3 sources × 3 seeds × 3 n × 2 widths); median (min–max)
| n | width | eff (FP32 / (d/2n)) | knee b* (9 values) | overhead W_net/W_lattice |
|---|---|---|---|---|
| 1e4 | 64 | 4.06 (2.95–7.27) | 5,6,6,5,5,5,5,6,6 | 4122 (3748–4686) |
| 1e4 | 32 | 2.35 (1.69–4.01) | 6 for all 9 | 1098 (1007–1181) |
| 1e5 | 64 | 5.01 (3.51–6.17) | 6,7,7,7,6,7,7,7,7 | 3482 (2887–3648) |
| 1e5 | 32 | 3.99 (3.01–5.82) | 7,6,6,7,6,6,7,7,6 | 861 (789–934) |
| 1e6 | 64 | 4.14 (3.22–6.46) † | 8,8,8,8,8,7,7,8,8 | 2902 (2564–3258) |
| 1e6 | 32 | 3.20 (2.87–5.19) | 8,7,8,10,8,8,8,10,8 | 771 (672–988) |

- † LR 2.5e-4 rerun (same data, lattice floors match). The first run at 1e-4 gave 7.47 (5.78–12.45), 3147×.
- Headline: the networks need 6.7e2 to 4.7e3 times more stored bits than the lattice scheme to reach the same rate. Overhead falls slowly with n.
- The knee rises with n, from 5–6 bits at n = 1e4 to 8 bits at n = 1e6.
- Entropy-coding the weight codes saves only 3–6%.
- Figs 5–7 and figs/captions_fig5-7.tex have been regenerated from this run.

## Open issues
1. RESOLVED by the rerun (table updated). Original note: width 64 at n=1e6 did worse than in v2 (eff about 4.6 in v2). The likely cause is that LR 1e-4 is too low for that budget: it sits at the edge of the swept grid and was tuned at n=1e5. Proposed fix: rerun width 64 at n=1e6 with LR 2.5e-4 (6 models, about 1 h).
2. Best-val checkpoint selection is noisy at large n. Example: src 1, n=1e6, w64, seed 1 has eff 9.15 at the best-val checkpoint but 5.25 at the final one. Proposal: report final-checkpoint rates; the CSV has rate_final_fp32.

## Files (on the Jetson, /home/m/fbpc)
- fbpc_check.py: Stages 1–3. Outputs fbpc_results.csv, fbpc_sandwich.csv, run.log.
- fbpc_stage4.py: Stage 4. Outputs fbpc_stage4_v3*.csv (first run), fbpc_stage4_w64lr25_src*.csv (rerun), merged in fbpc_stage4_v4.csv / _summary.csv.
- make_figs.py: writes figs/fig1–7 as .pdf and .png. Figs 1–4 are final; Figs 5–7 are drafts from v2.
- figs/captions_fig1-4.tex: final captions for Figs 1–4.
