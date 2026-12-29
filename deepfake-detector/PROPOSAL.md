# Proposal: Uncertainty-Aware, Explainable Deepfake Detection
### For discussion — CAIR (IIT Mandi) × Reagvis Labs

**One line:** a deepfake detector that outputs a *calibrated prediction set*
{REAL}, {FAKE} or {REAL, FAKE} → human review, with Grad-CAM/occlusion
evidence — designed for forensic and BFSI/KYC triage, where a blind binary
guess is professionally unusable.

---

## 1. Why this, why you

Reagvis's stated stack is exactly this contract: multi-modal, explainable
deepfake screening for images/video/audio with heatmaps and confidence
scores, sold into KYC, legal forensics and fraud detection in BFSI.
CAIR-IIT Mandi brings the CV research depth (and NTIRE experience in
*robust* AI-generated-image detection under crop/resize/compression).

The missing research piece — and the contribution proposed here — is
**statistically honest uncertainty**: softmax scores are not probabilities
an analyst can quote. Conformal prediction turns any classifier into
prediction sets with a finite-sample, distribution-free coverage guarantee
(per class, via Mondrian calibration). The set *size* is then an economic
variable Reagvis can price: confident sets auto-clear; {REAL, FAKE} sets
go to an analyst — with the heatmap already attached.

## 2. What we will build (12 weeks, gated)

| Phase | Work | Exit gate (measured, not promised) |
|---|---|---|
| **1. Data protocol (wk 1–2)** | FF++ + Celeb-DF frames; **identity-disjoint** train/val/cal/test; corruption suite (JPEG q∈{95,75,50}, resize, blur, crop) | split audit script proves no identity/video straddles splits |
| **2. Backbones (wk 3–5)** | EfficientNet-B0 vs ViT-B/16, corruption augmentation, label smoothing | in-dataset AUC + cross-dataset (FF++→Celeb-DF) AUC reported; ECE table |
| **3. Explanations (wk 5–7)** | Grad-CAM (CNN), ViT attention rollout, occlusion sensitivity; faithfulness checks (randomisation + deletion/insertion) | agreement matrix between the 3 views; failure gallery |
| **4. Conformal layer (wk 7–9)** | Mondrian split-conformal (α = 0.05/0.10/0.20 operating points); asymmetric costs (missed fake ≫ false alarm in KYC) | held-out coverage within ±2 pts of target *per class*; review-rate vs set-size curves |
| **5. Robustness & fairness audit (wk 9–10)** | per-corruption and per-subgroup coverage/AUC breakdowns | no subgroup silently below coverage floor; recalibration recipe documented |
| **6. Analyst study + handover (wk 11–12)** | heatmap+set UI (prototype exists), analyst-in-the-loop timing/accuracy vs binary-only baseline | study report; API + model cards for Reagvis integration |

**Research questions:** (a) Does conformal abstention actually reduce
analyst error vs a binary verdict at equal review budget? (b) How does the
review rate scale with generator shift — can set size serve as a drift
alarm? (c) Do Grad-CAM and occlusion agree enough to be shown to a
non-technical decision-maker?

## 3. What exists today (this repository)

- Working web demo + CLI: upload → P(fake), conformal set, occlusion
  heatmap, forensic-cue z-score table (`app.py`, `src/predictor.py`).
- Identity-held-out evaluation harness and Mondrian conformal
  implementation with unit-verified coverage (`src/conformal.py`,
  `tests_smoke.py`: simulated 90% target → 90.1% empirical).
- Full deep pipeline ready to run where torch/GPU and FF++ access exist:
  EfficientNet/ViT, Grad-CAM, identity-disjoint splitting, calibration
  split, test metrics (`src/train_deep.py`, `src/gradcam.py`,
  `src/extract_frames.py`).
- Honest baseline numbers for the lightweight model on a documented
  proxy set: AUC 0.746, ECE 0.059, 91.9% coverage at 90% target, 57%
  review rate (`reports/EVALUATION.md`). The high review rate is the
  *point*: weak evidence → visible uncertainty, not fake confidence.
  Shrinking that rate with the deep backbone — at fixed guaranteed
  coverage — is the headline experiment.
- **Updated — real-data check done:** the lightweight model retrained and
  evaluated on a real FaceForensics++ (c23) subset with official
  identity-disjoint splits (`reports/FFPP_EVALUATION.md`): test
  video-level AUC 0.68 (per-method 0.42–0.78; FaceSwap below chance for
  hand-crafted cues), conformal coverage 91.2% at 90% target with 78% of
  frames routed to review, and the proxy-trained model transfers at only
  AUC 0.56 zero-shot. The guarantee survives real data; the features
  don't — hence Phase 2's deep backbones.

## 4. Fit with Reagvis deployment realities

- **BFSI economics:** price the review queue, don't hide it. α becomes a
  business knob (auto-clear rate vs residual risk), set per class —
  a missed synthetic identity in KYC costs more than a false alarm.
- **Evidence, not scores:** heatmap + cue table attach directly to a
  case file; the conformal set states the error budget in writing.
- **Drift:** rising mean set size on live traffic = calibration alarm →
  recalibrate on fresh capture-pipeline data (exchangeability is an
  operational requirement, planned for in Phase 5, not assumed away).
- **Multimodal roadmap:** the same conformal wrapper applies unchanged
  to audio/video/reused frame scores — Reagvis's image+video+audio
  surface gets one uncertainty contract.

## 5. Asks

1. GPU time for Phase 2–5 training (single modern GPU suffices;
   EfficientNet-B0 epoch ≈ minutes at FF++ frame scale).
2. Institute-mediated FF++/Celeb-DF access + licence-compliant storage.
3. One analyst-day for the Phase-6 review-workflow study.
4. Feedback on the α operating point Reagvis would price in production.

## 6. Risks, stated plainly

Generator shift will degrade any fixed detector (hence recalibration +
set-size monitoring); Haar detection in the demo must become
RetinaFace/MediaPipe; per-class coverage ≠ per-subgroup fairness
(audited in Phase 5); and no detector substitutes for provenance
(C2PA/metadata) — this system is the *triage and evidence* layer,
designed to say "I don't know" exactly when it doesn't.
