# FBPC Stage 4 on the final checkpoint: handoff v4 (Jetson Orin Nano, 2026-12-03)

**v4 changes from v3.** Every model is quantized at both the best-validation and the final checkpoint in one run. Unlike Stage 4b, the switch changes little: the FP32 rates of the two checkpoints differ by a median factor of 1.00 (90th percentile 1.30), efficiency stays at 2.4–7.5, and the pooled knee slope is 1.19 bits per decade at both checkpoints. v3 files and figs/fig5–7 are untouched.

## 1. Setup (fbpc_stage4.py --checkpoint both)

- **Source.** Order-2 Markov, V=4, d=48, η=0.02; 3 test sources (the fourth is the LR-sweep source).
- **Model.** 2-layer causal pre-norm transformer, 4 heads, context 32. Width 32: N=26,756, N/d=557.4. Width 64: N=102,660, N/d=2138.75.
- **Data.** n ∈ {1e4, 1e5, 1e6}, last 10% held out for validation, 3 seeds, 200k fresh tokens for the excess rate. Seeds, data and split are those of v3.
- **Training.** AdamW (weight decay 0.01), 300-step warmup, cosine decay to 1% of peak, batch 256, 3k/8k/20k steps. Validation every 250 steps. LR: width 64 → 1e-4, width 32 → 5e-4 (v3 values, sweep not rerun). Extra row: width 64, n=1e6, LR 2.5e-4.
- **Quantization and metrics.** `quantize_model` and `lattice_bits_for` are unchanged (fbpc_stage4b.py still imports them). b ∈ {16, 12, 10, 8, 7, 6, 5, 4, 3, 2}; fp16 scales, biases and LayerNorm.
  - efficiency = FP32 excess rate / (d/2n);
  - knee b* = smallest b for which every b' ≥ b stays within 10% of FP32;
  - overhead = W_net(b*)/W_lattice, with W_lattice from the Stage 3 lattice scheme on the same n tokens.
- **Run.** 63 models (54 + 9), all retrained on the GPU, one process, 6.1 h. Median training time 86 / 223 / 572 s for n = 1e4 / 1e5 / 1e6. torch 2.14.1+cu130, NumPy 1.26.4, Python 3.12.3.
- **Outputs.**
  - fbpc_stage4_final.csv, fbpc_stage4_final_summary.csv (columns `checkpoint`, `rate_bestval_fp32`, `lr` added; the LR 2.5e-4 rows come last), stage4_final_run.log.
  - stage4_final_weights/: both FP32 state dicts of all 63 models. stage4_final_parts/: per-chunk CSVs and logs.
  - figs/fig5_final_…, fig6_final_…, fig7_final_… (.pdf, 300-dpi .png), figs/captions_fig5-7_final.tex.
  - Code: fbpc_stage4.py (new flags `--checkpoint`, `--lr-of`, `--sources`, `--ns`, `--widths`, `--save-dir`; default checkpoint is bestval), fbpc_stage4_bestval.py (frozen v3 script), run_stage4_final.sh, analyze_stage4_final.py (writes the tables below to stage4_final_tables.md), make_figs_final.py.

## 2. Reproduction of v3

No v3 weights were saved, so every model was retrained. GPU training is not bit-exact: none of the 126 FP32 rates matches its v3 value to 1e-6.

| comparison | models | best-val rate: max / median rel. diff | final rate: max / median rel. diff | same best step | same best-val knee |
|---|---|---|---|---|---|
| v4 vs fbpc_stage4_v3.csv | 54 | 63% / 0.07% | 0.78% / 0.08% | 46/54 | 45/54 |
| LR 2.5e-4 vs fbpc_stage4_w64lr25_src*.csv | 9 | 6.5% / 0.20% | 0.25% / 0.13% | 8/9 | 9/9 |

- The final rates reproduce to within 0.8%. The signed differences are centered on zero (5th/95th percentile −0.6% / +0.5%).
- The large best-val differences come from models whose selected step changed. All 8 such models in the main set are width 32; the worst is source 2, n=1e6, seed 0 (step 19000 → 14250, rate +63%), followed by two at +19%. Their final rates agree to 0.7% or better.
- Best-val selection is therefore not reproducible run to run at the model level, while the final checkpoint is. The group medians below agree with v3 to within 7%.

## 3. Results: both checkpoints (median and min–max over 3 sources × 3 seeds = 9 models per row)

No model is excluded: 0 of 126 (model, checkpoint) pairs lack a knee at b ≤ 16, and 0 have a rate at the knee below the lattice floor. The Laplace estimator's efficiency on the same samples is 0.56 (0.51–0.94), 1.04 (0.97–1.04) and 0.91 (0.70–0.92) for n = 1e4, 1e5, 1e6.

### v3 learning rates (width 64: 1e-4, width 32: 5e-4)

| n | width | ckpt | efficiency | knee b* median (min–max) | overhead | overhead/(N/d) | entropy-coding saving |
|---|---|---|---|---|---|---|---|
| 1e4 | 32 | best-val | 2.35 (1.69–4.02) | 6 (6–7) | 1105 (1004–1238) | 1.98 (1.80–2.22) | 3.9% (3.7–4.3) |
| 1e4 | 32 | final | 2.43 (1.69–4.39) | 6 (6–7) | 1110 (1008–1231) | 1.99 (1.81–2.21) | 3.9% (3.7–4.4) |
| 1e4 | 64 | best-val | 4.06 (2.95–7.27) | 5 (5–6) | 4120 (3737–4686) | 1.93 (1.75–2.19) | 3.8% (2.7–4.6) |
| 1e4 | 64 | final | 4.06 (2.95–7.27) | 5 (5–6) | 4120 (3737–4686) | 1.93 (1.75–2.19) | 3.8% (2.7–4.6) |
| 1e5 | 32 | best-val | 4.13 (2.82–5.82) | 7 (6–7) | 903 (853–973) | 1.62 (1.53–1.75) | 3.8% (3.4–4.6) |
| 1e5 | 32 | final | 3.52 (2.80–5.36) | 7 (6–7) | 890 (795–974) | 1.60 (1.43–1.75) | 3.8% (3.4–4.6) |
| 1e5 | 64 | best-val | 5.01 (3.51–6.18) | 7 (6–7) | 3483 (2888–3646) | 1.63 (1.35–1.70) | 2.8% (2.5–3.8) |
| 1e5 | 64 | final | 4.87 (3.51–5.72) | 7 (6–7) | 3463 (2888–3613) | 1.62 (1.35–1.69) | 2.8% (2.5–3.8) |
| 1e6 | 32 | best-val | 3.42 (2.88–5.83) | 8 (7–10) | 811 (695–932) | 1.46 (1.25–1.67) | 4.2% (3.9–5.8) |
| 1e6 | 32 | final | 3.05 (2.84–4.28) | 8 (7–10) | 776 (670–921) | 1.39 (1.20–1.65) | 4.1% (3.9–5.8) |
| 1e6 | 64 | best-val | 7.47 (5.79–12.47) | 8 (7–8) | 3189 (2959–3396) | 1.49 (1.38–1.59) | 2.7% (2.5–2.9) |
| 1e6 | 64 | final | 7.51 (5.25–8.82) | 8 (7–10) | 3185 (2872–3880) | 1.49 (1.34–1.81) | 2.7% (2.5–2.9) |

At n=1e4 the width-64 rows are identical because all 9 models have their best validation loss at the last step.

### Separate row: width 64, n = 1e6, LR 2.5e-4

| n | width | ckpt | efficiency | knee b* median (min–max) | overhead | overhead/(N/d) | entropy-coding saving |
|---|---|---|---|---|---|---|---|
| 1e6 | 64 | best-val | 3.95 (3.22–6.46) | 8 (7–8) | 2906 (2571–3257) | 1.36 (1.20–1.52) | 3.2% (3.0–3.7) |
| 1e6 | 64 | final | 4.03 (3.49–5.69) | 8 (7–8) | 2902 (2567–3044) | 1.36 (1.20–1.42) | 3.3% (3.0–3.7) |

The v3 run of these 9 models had finished, but only its best-val checkpoint was quantized and no weights were kept, so they were retrained. The v3 best-val values (4.14, 2902×) are reproduced to within 5%.

### Log-log slope of the FP32 rate against n (prediction −1)

| width | ckpt | source 0 | source 1 | source 2 | pooled |
|---|---|---|---|---|---|
| 32 | best-val | −0.92 | −0.98 | −0.84 | −0.91 |
| 32 | final | −0.93 | −1.00 | −0.91 | −0.95 |
| 64 | best-val | −0.87 | −0.96 | −0.82 | −0.88 |
| 64 | final | −0.87 | −1.01 | −0.86 | −0.91 |

### Knee slope, bits per decade of n (prediction 1.66)

Least-squares line through all models; in brackets, the mean knee at n = 1e4 → 1e5 → 1e6.

| ckpt | width 32 | width 64 | pooled |
|---|---|---|---|
| best-val | 1.17 (6.11→6.78→8.44) | 1.22 (5.44→6.78→7.89) | 1.19 (5.78→6.78→8.17) |
| final | 1.06 (6.11→6.78→8.22) | 1.33 (5.44→6.78→8.11) | 1.19 (5.78→6.78→8.17) |
| best-val, width 64 at n=1e6 from the LR 2.5e-4 row | 1.17 | 1.17 (5.44→6.78→7.78) | 1.17 |
| final, width 64 at n=1e6 from the LR 2.5e-4 row | 1.06 | 1.11 (5.44→6.78→7.67) | 1.08 |

### Per-model ratio of best-val to final FP32 rate

| set | models | median | 90th percentile | max | min | final better in |
|---|---|---|---|---|---|---|
| v3 LRs, all n | 54 | 1.001 | 1.30 | 1.74 | 0.92 | 28 |
| n = 1e4 | 18 | 1.000 | 1.02 | 1.09 | 0.92 | 4 |
| n = 1e5 | 18 | 1.082 | 1.27 | 1.44 | 0.97 | 12 |
| n = 1e6 | 18 | 1.056 | 1.69 | 1.74 | 0.97 | 12 |
| width 64, n = 1e6, LR 2.5e-4 | 9 | 1.000 | 1.09 | 1.14 | 0.92 | 4 |

### The v3 learning-rate sweep

- It was already scored on the **final-checkpoint** FP32 excess rate (200k fresh tokens, held-out source 3, n=1e5, one seed per LR). The code is `sweep()` in fbpc_stage4_bestval.py and the log lines read "final rate". Scoring on the final rate therefore picks the same values.
- Logged final rates, width 64: 9.85e-4 (1e-4), 1.08e-3 (2.5e-4, printed as "3e-04"), 1.86e-3 (5e-4). Width 32: 3.10e-3, 9.16e-4, 7.30e-4.
- The logs do not hold the sweep's best-val rates, so the reverse comparison is not possible.
- The width-64 choice rests on a 10% difference in one run, at the lower edge of the grid and at n=1e5 only. At n=1e6, LR 2.5e-4 is 1.9 times better.

## 4. Answers

**Q1. No. The networks do not reach the sampling floor; the 2.4–7.5 of v3 remains.**
- Final-checkpoint median efficiency is 2.43 / 3.52 / 3.05 for width 32 and 4.06 / 4.87 / 7.51 for width 64 (n = 1e4 / 1e5 / 1e6). With LR 2.5e-4 the last value is 4.03. The lowest single model is 1.69.
- The final checkpoint improves the group medians by at most 15% (width 32, n=1e5: 4.13 → 3.52). This is far from Stage 4b's 4.3×: the per-model ratio has median 1.00 and 90th percentile 1.30.
- The rate does fall nearly as 1/n (final-checkpoint slopes −0.86 to −1.01 per source), so the gap is a roughly constant factor above d/2n and not a rate floor.

**Q2. Nearly. Final-checkpoint medians of overhead/(N/d) are 1.36–1.99; per model the range is 1.20–2.21.**
- By cell: 1.99 and 1.93 at n=1e4, 1.60 and 1.62 at n=1e5, 1.39 and 1.49 at n=1e6 (1.36 with LR 2.5e-4).
- Two medians fall just below 1.4, both at n=1e6. The ratio decreases with n, as in Stage 4b.
- The best-val checkpoint gives the same picture: medians 1.36–1.98, per model 1.20–2.22.

**Q3. No. The knee rises by 1.19 bits per decade (pooled), against the predicted 1.66.**
- Per width at the final checkpoint: 1.06 (width 32) and 1.33 (width 64). Using the LR 2.5e-4 row for width 64 at n=1e6 gives 1.11 and a pooled 1.08.
- The best-val slope is the same 1.19, so the checkpoint switch does not close the gap here, unlike Stage 4b (1.0 and 0.1 → 1.5 and 1.3).
- No knee is censored (none above 16 bits). The b grid has no 9 or 11, so knees above 8 are resolved only to 2 bits.

**Q4. Yes at both learning rates, but at 2.5e-4 the difference is small.**
- LR 1e-4: width 64 has final efficiency 7.51 (5.25–8.82) against 3.05 (2.84–4.28) for width 32, a factor of 2.5 with non-overlapping ranges.
- LR 2.5e-4: 4.03 (3.49–5.69), a factor of 1.3, and the ranges overlap.
- At the best-val checkpoint the figures are 7.47 and 3.95 against 3.42.

## 5. Deviations from the brief

1. **All models retrained.** v3 saved no weights, for the main set or for the LR 2.5e-4 rerun. The earlier rerun CSVs were used only for the reproduction check. This run saves both state dicts of every model in stage4_final_weights/.
2. **Not bit-exact.** See section 2. Final rates agree with v3 to 0.8%; best-val rates differ by up to 63% where the selected step moved.
3. **One GPU process, chunked.** A first launch on 2026-12-02 ran three processes in parallel; the machine (7.4 GB RAM, no swap) stalled and was reset after one model per source. Its logs are in stage4_final_parts/aborted_parallel_launch/ and none of its numbers are used. The relaunch runs one chunk per (source, n) and can resume.
4. **Figures use LR 2.5e-4 for width 64 at n=1e6**, the convention of the existing Figs. 5–7 and their captions. The Fig. 6 caption states the 1e-4 value. `make_figs_final.py --w64-1e6-lr 1e-4` draws the other version. Fig. 5 shows source 0 only, as before.
5. **Freeze.** fbpc_stage4_bestval.py is the v3 script; it differs from fbpc_stage4.py only by the new flags, the per-checkpoint loop and the three added CSV columns.
6. **Sweep.** Not rerun. It was already scored on the final rate, so the second half of item 5 has a trivial answer.
