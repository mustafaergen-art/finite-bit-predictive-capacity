# Finite-Bit Predictive Capacity

Code, results and figures for the numerical experiments of the manuscript
*Finite-Bit Predictive Capacity for Sequential Models* by Mustafa Ergen.

The experiments test one conjecture: a predictor that stores `W` bits and is fitted to `n`
tokens of a source with `d` free parameters has excess rate

```
R*  ≍  min{ log V,  d/n + 2^(−2W/d) }
```

so stored bits stop helping at the storage threshold `W ≈ (d/2) log2(n/d)`.
Sources are order-`k` Markov chains over an alphabet of size `V`, with `d = V^k (V − 1)`.

![Fig. 8: three views of the conjectured capacity](figs/fig8_capacity_map.png)

## What is here

| Stage | Script | What it does | Runs on |
|---|---|---|---|
| 1–3 | `fbpc_check.py` | Quantized Laplace estimator on a simplex lattice: storage slope, sampling floor, crossover, and the two-sided bound for `V = 2` | CPU, NumPy only |
| Corner cases | `fbpc_corner.py` | Binary-alphabet corner cases (`d = 1`, `N = d`, `N < d`, below one bit per parameter); prints 34 checks | CPU, NumPy only |
| 4 | `fbpc_stage4.py` | Two-layer causal transformers (26,756 and 102,660 parameters) trained on an order-2 source with `V = 4` (`d = 48`), then quantized to 2–16 bits per weight and compared with the lattice scheme | GPU (PyTorch) |
| 4b | `fbpc_stage4b.py` | One-layer transformers of width 1–16 on binary order-1 and order-2 sources (`d = 2, 4`) | CPU (PyTorch) |
| Figures | `make_figs.py`, `make_figs_final.py`, `make_fig8.py` | Figs. 1–7, the final-checkpoint versions of Figs. 5–7, and Fig. 8 | CPU |

Other files:

- `fbpc_stage4_bestval.py`, `fbpc_stage4b_bestval.py`, `fbpc_stage4_v1.py`, `fbpc_stage4_v2.py`: frozen earlier versions of the Stage 4 scripts, kept so that every CSV can be traced to the code that wrote it.
- `run_stage4_final.sh`, `analyze_stage4_final.py`: driver and analysis for the Stage 4 run that quantizes both checkpoints.
- `HANDOFF_*.md`: working notes with the setup, result tables and open issues of each run. `HANDOFF_stage4_v4.md` is the most recent one for Stage 4 and `HANDOFF_corner_v2.md` for Stage 4b and the corner cases.
- `figs/`: all figures as PDF and 300-dpi PNG, with LaTeX captions in `figs/captions_*.tex`.
- `stage4_final_weights/`: FP32 weights of the 63 Stage 4 models, at the best-validation and the final checkpoint.

## Main results

**Stages 1–3 (lattice scheme).**
- Storage slope divided by `−2/d`: 1.000–1.012 for all 7 sources (`d` = 1 to 48).
- Sampling floor divided by `d/2n`: 0.92–1.06 for `n/d ≥ 100`.
- Crossover within 7% of `(d/2) log2(n/d)` for `n/d ≥ 100`.
- All 34 corner-case checks pass.

**Stage 4 (trained transformers, `d = 48`, final checkpoint).** Median over 3 sources × 3 seeds:

| n | width | FP32 rate / (d/2n) | knee b* (bits per weight) | stored bits vs lattice scheme |
|---|---|---|---|---|
| 1e4 | 32 | 2.43 | 6 | 1110× |
| 1e4 | 64 | 4.06 | 5 | 4120× |
| 1e5 | 32 | 3.52 | 7 | 890× |
| 1e5 | 64 | 4.87 | 7 | 3463× |
| 1e6 | 32 | 3.05 | 8 | 776× |
| 1e6 | 64 | 7.51 (4.03 at LR 2.5e-4) | 8 | 3185× (2902×) |

- The networks do not reach the sampling floor; they stay a factor of 2.4–7.5 above it.
- The precision knee rises by 1.19 bits per decade of `n`, against a predicted 1.66.
- The storage overhead divided by `N/d` is 1.36–1.99.
- Entropy-coding the weight codes saves only 3–6%.

Full tables, ranges and the comparison of the two checkpoints are in `HANDOFF_stage4_v4.md`.

## Reproducing

Stages 1–3 and the corner cases need only Python 3.6+ and NumPy:

```
python3 fbpc_check.py      # writes fbpc_results.csv, fbpc_sandwich.csv
python3 fbpc_corner.py     # prints the 34 checks, writes fbpc_corner.csv
```

Stages 4 and 4b need PyTorch, and the figures need Matplotlib:

```
python3 fbpc_stage4.py --lr-of 64=1e-4 32=5e-4 --checkpoint both --out fbpc_stage4.csv
python3 fbpc_stage4b.py --device cpu
python3 analyze_stage4_final.py
python3 make_figs.py && python3 make_figs_final.py && python3 make_fig8.py
```

Notes:

- The results in this repository were produced on an NVIDIA Jetson Orin Nano (aarch64) with Python 3.12.3, NumPy 1.26.4 and PyTorch 2.14.1 (CUDA 13.0).
- `fbpc_stage4.py` requires a CUDA GPU. The full Stage 4 run (63 models) took about 6 hours on the Jetson.
- `run_stage4_final.sh` is the driver that was actually used; it contains paths specific to that machine and must be edited before use elsewhere.
- Seeds are fixed, but GPU training is not bit-exact. A rerun reproduced the final-checkpoint rates to within 0.8%; best-validation rates can differ more, because the selected step can change.
- Without an explicit `--lr-of`, `fbpc_stage4.py` first runs its learning-rate sweep on a held-out source.

## License

MIT; see `LICENSE`.
