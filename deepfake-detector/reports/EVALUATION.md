# Evaluation — lightweight forensic detector (demo model)

- Samples: **136** (51 real / 85 manipulated) from **17 identities**
- Protocol: **GroupKFold by identity** (unseen-person test), out-of-fold probs
- Dataset is the documented proxy set in `src/make_synthetic.py` — FaceForensics++/Celeb-DF numbers require the deep pipeline in `src/train_deep.py`.

## Candidate models (identity-held-out, OOF)

| model | AUC | accuracy@0.5 | ECE | Brier |
|---|---|---|---|---|
| random_forest | 0.737 | 0.669 | 0.069 | 0.197 |
| hist_gradient_boosting | 0.735 | 0.640 | 0.303 | 0.303 |
| logistic_regression | 0.731 | 0.684 | 0.116 | 0.217 |
| rf_logreg_ensemble **← selected** | 0.746 | 0.699 | 0.059 | 0.196 |

## Per-variant behaviour (mean P(fake), OOF)

| variant | n | mean P(fake) | recall@0.5 | specificity@0.5 |
|---|---|---|---|---|
| fake_blend | 17 | 0.481 | 0.41 | — |
| fake_color | 17 | 0.636 | 0.88 | — |
| fake_resample | 17 | 0.718 | 1.00 | — |
| fake_smooth | 17 | 0.907 | 1.00 | — |
| fake_warp | 17 | 0.506 | 0.47 | — |
| real_clean | 17 | 0.517 | — | 0.47 |
| real_jpeg75 | 17 | 0.466 | — | 0.71 |
| real_resize | 17 | 0.440 | — | 0.65 |

## Conformal prediction (Mondrian, alpha=0.1, target coverage 90%)

- Thresholds: P(real) ≥ 0.309, P(fake) ≥ 0.345
- Empirical OOF coverage: **0.919** (REAL 0.922, FAKE 0.918)
- Mean set size: **1.57** (singleton-real 13.2%, singleton-fake 30.1%)
- Routed to human review (both-class sets): **56.6%**; empty sets: 0.0%

## Feature importances

- `resample_peak` — 0.153
- `chroma_std_interior` — 0.121
- `ela_ratio_in_out` — 0.104
- `lap_ratio_in_out` — 0.071
- `hf_energy_ratio` — 0.071
- `fft_mid_ratio` — 0.067
- `color_diff_ring` — 0.064
- `noise_ratio_in_out` — 0.063
- `blockiness_ratio` — 0.050
- `skin_hf_lower` — 0.048
- `boundary_grad_ratio` — 0.044
- `grad_entropy` — 0.035
- `noise_std_interior` — 0.032
- `noise_lr_asym` — 0.029
- `saturation_mean` — 0.026
- `noise_tb_asym` — 0.021
