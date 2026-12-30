# ACCESS-Seq Algorithm–Chip Co-Design (`alg-draft`)

64×64 systolic-array-aligned, multi-exit, hardware-exact Pure-INT8 Shifted-Window
Mixers and multi-gear silicon IVFS co-design analysis for real-time nanopore
pre-basecalling filtering on fixed RHB-Lite / ACCESS IVFS silicon.

## Files

- `ivfs_codesign_analysis.py` — Exact 64×64 array-alignment calculator (verified
  against `main:test/analysis/ivfs_replay.py` and `docs/ACCESS-Seq-Jetson-Energy.pptx`)
  and multi-gear silicon IVFS replay using all 13 operating points in
  `docs/IVFS_PowerTest.pdf` (raw table + conservative $CV^2f$ bounds, plus 10 µs
  on-chip IVFS vs. 5 ms off-chip PMIC DVFS).
- `aligned_early_exit_mixer.py` — 64×64-aligned Pure INT8 Mixer presets
  (`aligned_w64_c64_b16`, `aligned_w64_c128_b8`, etc.) with elastic-depth multi-exit
  CTC heads, `p99.9` power-of-two QAT, 8-segment RHB-Lite SPU Softmax STE, exact BN
  folding, packed native INT8 export, 2D streaming screener, and RHB-Lite ONNX export.
- `prepare_hg002_dataset.py` — Builds zero-leakage GRCh38-labeled HG002 train/dev
  chunks from `human/{41,44}` (train) and `human/47` (dev) using `minimap2 -c`.
- `train_aligned_mixer.py` — Two-stage training (Pure GRCh38 CTC + final-to-early
  self-distillation, then BN folding + `p99.9` pow2 calibration + hardware-exact QAT
  + dev blank-bias calibration + bit-exact packed INT8 export).
- `eval_real_benchmarks.py` & `finish_sepsis_full_and_ivfs.py` — Zero-leakage
  evaluation on held-out HG002 (384 reads, `human2/49`) and zero-shot clinical
  Sepsis vs. Human background (1,000 + 2,000 reads), plus real-metric IVFS replay.
- `test_codesign.py` — Automated verification suite (8 tests).
- `checkpoints/` — Trained packed INT8 checkpoints (`< 500 KB` each, `0.00e+00`
  parity error vs. INT32 hardware reference, `0.00 pp` SPU8 Softmax drop) and
  `train_summary.json` for `aligned_w64_c64_b16` and `aligned_w64_c128_b8`.
- `sepsis_full_and_ivfs_results.json` — Real Sepsis 3,000-read (full + 2D 6s) and
  real-metric IVFS replay results.

## Key Verified Results (`alg-draft`)

| Model (Packed INT8, Exact INT32 / SPU8) | 64×64 Speedup | HG002 384 (beam=5 / 1) | HG002 Ret / FP (beam=1) | Sepsis Full (beam=1, mq≥0 / mq≥5) | Sepsis 6s (beam=1, mq≥0) | 1% IVFS Core (`0.655V CV²f` / `+0.602V sleep`) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: |
| Baseline `W=32,C=96,B=12` | 1.00× | 82.78% / 81.01% | 92.05% / 3.82% | 94.18% (FP 0.40%) / 91.93% (0.05%) | 83.35% (FP 0.30%) | 89.99 mJ (`0.756/0.803V`) |
| **`aligned_w64_c64_b16`** | **2.59×** | 82.29% / **81.57%** | **94.70% / 2.55%** | **96.22% (0.25%) / 94.59% (0.00%)** | **85.60% (0.30%)** | **28.06 mJ / 4.63 mJ** (6s) |
| **`aligned_w64_c128_b8`** | **1.72×** | **83.20% / 82.13%** | **97.35% / 3.82%** | **96.83% (0.25%) / 95.40% (0.05%)** | **86.62% (0.35%)** | **28.44 mJ / 5.07 mJ** (6s) |

## Quick Commands

```bash
# 1. Verify exact reproduction of baseline numbers and print co-design tables
python3 experiments/mixer_codesign/ivfs_codesign_analysis.py

# 2. Run unit test suite
/opt/anaconda3/bin/python experiments/mixer_codesign/test_codesign.py
```
