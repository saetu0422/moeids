# LA-MoE single-flow CPU inference: fused SIMD + exact early exit

Follow-up on the frozen grouped 5-fold models in `la_moe_linux/fixtures` (not the paper's 70:30 splits).
Timing: one pre-scaled flow → predicted class, compiled C, pinned to one P-core of an Intel Core i9-14900HX,
per-fold p95 over 3,600 calls (1,200 inputs × 3 repeats, 30 warm-up), averaged over 5 folds and 10 independent runs.
Feature extraction, scaling and the SDN controller are excluded.

## What the LA-MoE kernel does
- Gate (77→N, float64, 8 FMA chains) → rank experts → packet-rate decides k (low rate: 3, otherwise 2).
- Exact early exit: after each expert, stop if the best score so far exceeds the next expert's gate weight
  (sigmoid ≤ 1, so no remaining expert can change the argmax). The first expert alone settles 98.4% of flows on InSDN and 92.7% on CIC-DDoS2019.
- AVX2/FMA expert kernel; subnormal weights (|w| < FLT_MIN) set to zero for every SIMD model (without this, InSDN MLP p95 0.22 → 0.57 µs).
- Predictions are identical to the reference: 0 mismatches over 15.5 M full-test-fold kernel calls (`f1_results/kernel_prediction_checks.csv`).

## Revised Table II (`table2_revised.tex`)
| Model | Impl. | InSDN F1 | InSDN p95 (µs) | CIC F1 | CIC p95 (µs) |
|---|---|---|---|---|---|
| Decision Tree | C | 0.980 ± 0.003 | 0.097 | 0.924 ± 0.001 | 0.139 |
| Random Forest† | – | 0.979 ± 0.005 | – | 0.925 ± 0.001 | – |
| Single MLP | C (AVX2) | 0.971 ± 0.006 | 0.220 | 0.926 ± 0.002 | 0.205 |
| MoE (top-2) | C | 0.887 ± 0.007 | 1.237 | 0.919 ± 0.003 | 0.933 |
| MoE (top-3) | C | 0.939 ± 0.004 | 1.482 | 0.920 ± 0.003 | 1.155 |
| MoE (full) | C | 0.940 ± 0.006 | 1.921 | 0.920 ± 0.003 | 1.384 |
| LA-MoE | Proposed | 0.939 ± 0.004 | 0.178 | 0.920 ± 0.003 | 0.206 |

† F1 from the earlier run on the same folds; not timed.

## Per-class F1 (%, mean over 5 folds; `f1_results/f1_per_class_summary.csv`)
The SIMD/early-exit LA-MoE predicts the same class as the reference on every test row, so these values hold for both.

| InSDN | DDoS | DoS | Normal | Other-Attack | Probe |
|---|---|---|---|---|---|
| LA-MoE | 99.97 | 99.22 | 99.74 | 70.63 | 99.69 |
| MoE top-1 | 99.96 | 94.76 | 99.01 | 38.99 | 98.03 |
| MoE top-2 | 99.97 | 98.53 | 99.50 | 45.99 | 99.67 |
| MoE top-3 | 99.97 | 99.26 | 99.77 | 70.63 | 99.69 |
| MoE full | 99.97 | 99.27 | 99.77 | 71.30 | 99.70 |
| Single MLP | 99.99 | 99.45 | 99.67 | 86.85 | 99.78 |
| Decision Tree | 99.99 | 99.89 | 99.95 | 90.47 | 99.79 |

| CIC-DDoS2019 | Normal | Reflection | SYN | Volumetric |
|---|---|---|---|---|
| LA-MoE | 99.34 | 95.27 | 99.12 | 74.09 |
| MoE top-1 | 99.14 | 95.17 | 98.08 | 69.94 |
| MoE top-2 | 99.29 | 95.27 | 99.10 | 74.02 |
| MoE top-3 | 99.37 | 95.29 | 99.11 | 74.10 |
| MoE full | 99.38 | 95.29 | 99.12 | 74.11 |
| Single MLP | 99.63 | 95.52 | 99.28 | 75.81 |
| Decision Tree | 99.84 | 95.68 | 99.28 | 74.80 |

## Findings to keep in mind
- LA-MoE vs SIMD Single MLP (p95): InSDN −19% (10/10 runs faster); CIC-DDoS2019 +0.001 µs, i.e. on par (1/10 runs faster).
- The same engine applied to fixed top-k gives almost the same latency: top-2 0.177 / 0.199 µs, top-3 0.179 / 0.205 µs
  (`results_v2/summary.csv`). Top-3 also matches LA-MoE F1; top-2 loses 0.052 F1 on InSDN.
- Decision Tree is faster and more accurate than LA-MoE on both datasets. Forcing SIMD into it (`dt_simd`, depth-3 blocks)
  makes it slower (p95 0.107 / 0.134 µs) but still faster than LA-MoE.
- Tried and rejected for the CIC tail: gate-margin speculation, prefetching the next expert, zero-input skipping (all slower).

## Files
- `simd.c` (AVX2 kernels), `harness.c` (in-C rdtsc timing), `run.py` (one run: build, verify, time), `aggregate.py`, `f1.py`, `make_table2.py`, `explore.py` (quick per-path profiling).
- `results_v2/`: final 10-run protocol, current kernels. `results/`: first 10-run protocol, earlier 4-chain gate kernel, including no-flush variants.
- `f1_results/`: full-test-fold macro-F1, per-class F1 and kernel prediction checks (raw data SHA-256 matched the archived manifest).

## Reproduce
```bash
for r in $(seq 1 10); do taskset -c 8 python3 run.py --round $r --repeats 3 --out results_new; done
python3 aggregate.py results_new 'LA-MoE · fused SIMD + EE (seq)'
python3 f1.py f1_new
python3 make_table2.py   # reads results_v2/ and f1_results/
```
Requires the `la_moe_linux` bundle at `/home/user/Downloads/la_moe_linux`, GCC with AVX2/FMA, numpy, pandas, scipy, scikit-learn, pyarrow.
