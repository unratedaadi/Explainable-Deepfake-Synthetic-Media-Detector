# Evaluation — REAL FaceForensics++ (c23) subset, lightweight forensic model

Dataset: `data/ffpp_subset/` built by `src/fetch_ffpp_subset.py` from the
FaceForensics++ c23 mirror with **official identity-disjoint splits**
(train 900 frames / val 350 / test 500 frames; 5 sampled frames per video; methods: Deepfakes, Face2Face, FaceSwap, NeuralTextures).
Model selection on **val**, conformal calibration on **val**, test untouched until now.

## Model selection (val, frame-level)

| model | AUC | accuracy@0.5 | ECE |
|---|---|---|---|
| random_forest | 0.616 | 0.800 | 0.077 |
| hist_gradient_boosting | 0.613 | 0.769 | 0.157 |
| logistic_regression | 0.608 | 0.643 | 0.211 |
| rf_logreg_ensemble **← selected** | 0.626 | 0.757 | 0.128 |

## Final test results (selected model)

| level | AUC | accuracy@0.5 | ECE | Brier |
|---|---|---|---|---|
| frame (500 frames) | 0.634 | 0.748 | 0.148 | 0.178 |
| video (100 videos, frame-mean prob) | 0.676 | 0.780 | 0.136 | 0.171 |

### Video-level AUC by manipulation method (vs originals)

| method | AUC |
|---|---|
| Deepfakes | 0.772 |
| Face2Face | 0.732 |
| FaceSwap | 0.417 |
| NeuralTextures | 0.782 |

## Conformal (Mondrian, alpha=0.1) — calibrated on val, tested on test

- Thresholds: P(real) ≥ 0.154, P(fake) ≥ 0.474
- Test coverage: **0.912** (target 90%; REAL 0.920, FAKE 0.910)
- Mean set size 1.78; routed to human review **78.4%**; empty 0.0%
- Note: frames within a video are correlated, so frame-level coverage is an estimate clustered by video/identity; video-level AUC above is the deployment-relevant number.

## Proxy ablation model → FF++ transfer (zero-shot, no retraining)

- Frame AUC 0.564 · Video AUC 0.560 (video acc 0.520)
- This is why the demo must be retrained per domain: cues learned from
  proxy manipulations transfer only partially to real generator artefacts.

## Feature importances

- `noise_tb_asym` — 0.099
- `noise_std_interior` — 0.096
- `boundary_grad_ratio` — 0.092
- `skin_hf_lower` — 0.091
- `noise_lr_asym` — 0.088
- `ela_ratio_in_out` — 0.082
- `resample_peak` — 0.073
- `fft_mid_ratio` — 0.064
- `hf_energy_ratio` — 0.063
- `chroma_std_interior` — 0.049
- `noise_ratio_in_out` — 0.044
- `saturation_mean` — 0.037
- `lap_ratio_in_out` — 0.031
- `grad_entropy` — 0.031
- `blockiness_ratio` — 0.031
- `color_diff_ring` — 0.030

## Scope

- Subset scale (70 identity-pairs) — directional, not a leaderboard claim.
- Lightweight forensic features only; the EfficientNet/ViT pipeline in
  `src/train_deep.py` is the production model class for this dataset.
- c23 compression only (c40/LQ and raw variants are future work).
