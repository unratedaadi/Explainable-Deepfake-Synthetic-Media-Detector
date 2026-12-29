# Explainable Deepfake / Synthetic Media Detector

**A binary classifier is not enough for forensics.** In KYC, legal evidence and
BFSI fraud workflows, "Fake, 73%" is not an answer an analyst can act on. This
project builds a detector that also tells you **where** the manipulation is,
**why** it thinks so, and **how sure it is** — with a conformal prediction set
that has a coverage guarantee, routing borderline media to a human instead of
guessing.

> Prototype built for discussion with **CAIR × Reagvis Labs** — Reagvis works on
> deepfake/document/synthetic-identity detection for digital forensics and BFSI,
> with an explicitly explainable platform (heatmaps + confidence), which is
> exactly the contract implemented here. See `PROPOSAL.md` for the pitched
> research programme and `reports/EVALUATION.md` for measured numbers.

## Try the live demo (2 minutes, CPU only)

```bash
cd deepfake-detector
pip install -r requirements.txt
python app.py                      # http://localhost:5000 — shipped model is
                                   # already trained on the REAL FaceForensics++
                                   # subset (data/ffpp_subset/), no training needed
python tests_smoke.py              # conformal coverage + predictor smoke tests

# retrain the shipped model on the real dataset (downloads ~580 MB of FF++ c23 video):
python src/fetch_ffpp_subset.py    # -> data/ffpp_subset/ (see Dataset source below)
python src/evaluate_ffpp.py        # -> models/ffpp_* + reports/FFPP_EVALUATION.md

# optional proxy-data ablation (overwrites models/lightweight.joblib — re-run
# evaluate_ffpp.py afterwards to restore the shipped FF++ bundle):
python src/make_synthetic.py && python src/train_lightweight.py
```

Upload any face photo, or click a curated sample. The shipped demo model is
trained on a real FaceForensics++ subset (below), and the samples are frames
from its official **test** split — identities never seen in training:

| Sample (FF++ test split) | P(fake) | Conformal set | System action |
|---|---|---|---|
| original video 227 (real) | 0.36 | `{REAL}` | confident authentic |
| Deepfakes manipulation of 227 | 0.94 | `{FAKE}` | confident synthetic |
| Deepfakes manipulation of 953 (harder) | 0.56 | `{REAL, FAKE}` | **uncertain → human review** |

![Evidence](reports/sample_evidence.png)
*Explanation example from the earlier proxy-dataset experiment. Top: face crops.
Bottom: occlusion-sensitivity heatmaps (hot = blurring that region most reduces
the fake score). The over-smoothed face is caught on its skin; the blended face
localises to the donor eye/forehead region — and is still honestly flagged for
review rather than guessed.*

CLI equivalent:

```bash
python -m src.predictor path/to/image.jpg --out heatmap.png
```

## How it works

```
image ─► face crop (256²) ─► classifier ─► P(fake)
                                  │
              ┌───────────────────┼────────────────────┐
              ▼                   ▼                    ▼
     Mondrian conformal   occlusion heatmap    forensic-cue z-scores
     {REAL} / {FAKE} /     (where)             (why: ELA, FFT, noise,
     {REAL,FAKE}→review                          boundary gradient…)
```

1. **Classifier — two interchangeable backbones, one contract**
   - *Demo (runs anywhere):* 16 forensic features (FFT band energies,
     noise-residual in/out ratios, ELA-style JPEG error, blending-boundary
     gradient, 8×8 blockiness, colour discontinuity, resampling peaks…)
     feeding a RandomForest+LogReg ensemble. Features are mostly
     interior-vs-surround *ratios*, so a global re-save moves real and fake
     together.
   - *Production:* EfficientNet-B0/B4 or ViT-B/16 (`src/model_deep.py`),
     trained on FaceForensics++ / Celeb-DF frames with corruption
     augmentation (JPEG, resize, blur — the transformations real
     KYC/WhatsApp images go through).

2. **Where — visual explanations**
   Grad-CAM on the EfficientNet head, last-block attention for ViT, and
   occlusion sensitivity as the model-agnostic fallback (`src/gradcam.py`).
   The demo's lightweight model uses occlusion directly. Agreement between
   views is itself a reportable diagnostic.

3. **How sure — conformal prediction (`src/conformal.py`)**
   Split/Mondrian (class-conditional) conformal prediction with the LAC
   score, ~70 auditable lines of NumPy (MAPIE-equivalent; no dependency
   magic). At α = 0.10 it guarantees, distribution-free:
   `P(true label ∈ set) ≥ 90%` per class. `{REAL, FAKE}` sets are not
   failures — they are the triage queue.

## Measured results (demo model — read the caveat)

Identity-held-out (GroupKFold by person; the model never sees test faces)
on the proxy dataset (`src/make_synthetic.py` — five programmatic
manipulation families over 17 portrait identities, 136 samples):

| model | AUC | acc@0.5 | ECE |
|---|---|---|---|
| RandomForest | 0.737 | 0.669 | 0.069 |
| HistGradientBoosting | 0.735 | 0.640 | 0.303 |
| Logistic regression | 0.731 | 0.684 | 0.116 |
| **RF+LR ensemble (shipped)** | **0.746** | **0.699** | **0.059** |

Conformal @ 90% target: empirical coverage **91.9%** (REAL 92.2% / FAKE 91.8%),
mean set size 1.57, **56.6% routed to human review**, 0% empty sets.
Per-variant: over-smoothing and resampling are caught reliably;
blending/warping are hard for 16 hand-crafted features — which is precisely
why the conformal layer abstains instead of hallucinating certainty.
Full table: `reports/EVALUATION.md`.

> ⚠ **Scope honesty:** the proxy numbers above (0.746 AUC) remain an
> ablation, not a deepfake claim. The FF++ subset results below ARE real
> benchmark data — but at subset scale (70 identity-pairs, lightweight
> features, c23 only), so treat them as directional. Deep training on
> FF++/Celeb-DF still requires the official dataset access + a GPU
> (pipeline below); Celeb-DF has not been fetched yet.

## Real benchmark: FaceForensics++ (c23) subset — now measured

`src/fetch_ffpp_subset.py` downloads a subset of the **real** FaceForensics++
c23 benchmark using the **official identity-disjoint splits**: 36 train /
14 val / 20 test identity-pairs, each contributing the original video plus
its Deepfakes, Face2Face, FaceSwap and NeuralTextures manipulations
(350 videos, 1,750 sampled face frames, stored in `data/ffpp_subset/`).
`src/evaluate_ffpp.py` trains the lightweight model on train identities,
selects/calibrates on val, and evaluates once on test.

### 📥 Dataset source — where the real data was downloaded from

| What | Link |
|---|---|
| **HuggingFace mirror actually used for the download** (individual c23 `.mp4` files under `faceforensics_c23/FaceForensics++_C23/{original,Deepfakes,Face2Face,FaceSwap,NeuralTextures}/`) | https://huggingface.co/datasets/gonnerthetooner/FaceForensics |
| **Official FaceForensics++ repo** (dataset, access form, download script — use this for publication-grade work) | https://github.com/ondyari/FaceForensics |
| **Official split files used** (`train.json` / `val.json` / `test.json` — [target, source] identity pairs) | https://github.com/ondyari/FaceForensics/tree/master/dataset/splits |
| Project page / paper (Rössler et al., ICCV 2019) | https://niessnerlab.org/projects/roessler2018faceforensics.html |
| Local copy in this repo (extracted frames + per-frame labels) | `data/ffpp_subset/frames/` + `data/ffpp_subset/metadata.csv` (see `PROVENANCE.txt`) |

Reproduce the download exactly with:

```bash
python src/fetch_ffpp_subset.py            # downloads the subset above, extracts frames
python src/evaluate_ffpp.py                # trains on train split -> reports/FFPP_EVALUATION.md
```

> The mirror is a third-party re-upload of the official c23 videos; the
> official channel requires a research-access form [2](https://github.com/ondyari/FaceForensics).
> Research use only — cite Rössler et al., ICCV 2019.

| level (test split) | AUC | accuracy@0.5 | ECE |
|---|---|---|---|
| frame (500 frames) | 0.634 | 0.748 | 0.148 |
| **video (100 videos)** | **0.676** | 0.780 | 0.136 |

Per-method video AUC vs originals: Deepfakes 0.77 · Face2Face 0.73 ·
NeuralTextures 0.78 · FaceSwap **0.42** (below chance — swapped faces can
look *cleaner* than noisy web originals to hand-crafted cues).
Mondrian conformal calibrated on val → **test coverage 91.2%** at 90% target
(REAL 92.0% / FAKE 91.0%), mean set size 1.78, **78.4% of frames routed to
human review**. The guarantee holds on real data; the weak lightweight
features are exactly why the review queue is large.

Ablations that matter: the proxy-trained demo model scores only **AUC 0.56
zero-shot** on this FF++ test split — proxy cues do not transfer, which is
why the shipped demo model is now the FF++-trained bundle
(`models/ffpp_*`, also copied to `models/lightweight.joblib`; the proxy
bundle is preserved as `models/proxy_*`). Shrinking the 78% review rate at
fixed guaranteed coverage with the deep backbone is the headline next
experiment. Full report: `reports/FFPP_EVALUATION.md` ·
`reports/ffpp_metrics.json`.

## Production path: train on FaceForensics++ / Celeb-DF

```bash
pip install -r requirements-deep.txt   # torch + torchvision (GPU recommended)

# 1) extract face crops from videos (every 10th frame)
python src/extract_frames.py --videos <ffpp>/original_sequences/youtube \
    --label real --out data/ffpp_pool/real  --max-frames 40
python src/extract_frames.py --videos <ffpp>/manipulated_sequences/Deepfakes \
    --label fake --out data/ffpp_pool/fake  --max-frames 40

# 2) identity-disjoint train/val/cal/test splits (frames of one video never
#    straddle splits — the #1 leakage pitfall in this literature)
python -c "import sys; sys.path.insert(0,'src'); from train_deep import prepare_data; \
  prepare_data('data/ffpp_pool','data/ffpp_frames')"

# 3) train + conformal calibration + held-out test report
python -m src.train_deep --root data/ffpp_frames \
    --backbone efficientnet_b0 --epochs 12 --alpha 0.10
python -m src.train_deep --root data/ffpp_frames \
    --backbone vit_b16 --epochs 12 --alpha 0.10   # research comparison
```

Outputs `models/deep/{checkpoint.pt, conformal.json, metrics.json}` with
test AUC, ECE, coverage, set size and review rate. Inference must consume
`conformal.json` — the system never emits a bare verdict without its set.
Grad-CAM/attention requests go through `src/gradcam.py` with the same
`model + target layer` contract used by the demo's occlusion heatmap.

Suggested experiments (the actual research programme — see `PROPOSAL.md`):
cross-dataset generalisation (train FF++ → test Celeb-DF), corruption
robustness curves, coverage-vs-review-rate operating points, and per-group
(physically, demographically) Mondrian coverage audits.

## Repository map

```
app.py                    self-contained web demo (upload → verdict+heatmap+why)
src/features.py           16 forensic features + face detection/cropping
src/make_synthetic.py     proxy demo dataset (5 manipulation families, by identity)
src/train_lightweight.py  GroupKFold eval, model selection, conformal calibration
src/fetch_ffpp_subset.py  REAL FaceForensics++ c23 subset via HF mirror + official splits
src/evaluate_ffpp.py      train/val/test FF++ evaluation + conformal + proxy zero-shot
src/predictor.py          predict + occlusion heatmap + feature explanations (CLI too)
src/conformal.py          Mondrian split-conformal (auditable, NumPy-only)
src/model_deep.py         EfficientNet-B0/B4 / ViT-B/16 definitions + transforms
src/gradcam.py            Grad-CAM · ViT attention · occlusion sensitivity
src/extract_frames.py     video → face-crop frames for FF++/Celeb-DF
src/train_deep.py         production training + calibration + test metrics
tests_smoke.py            conformal-coverage simulation + end-to-end predictor
reports/EVALUATION.md     proxy-dataset results (ablation)
reports/FFPP_EVALUATION.md  REAL FaceForensics++ results (shipped demo model)
data/ffpp_subset/         FF++ subset frames + metadata.csv + PROVENANCE.txt
PROPOSAL.md               CAIR × Reagvis research pitch + 12-week plan
```

## Limitations & risks (stated up front)

- Proxy-dataset numbers do not transfer to real generators; the deep model
  still degrades under generator/compression shift — conformal coverage
  assumes exchangeability between calibration and deployment data, so
  **recalibrate on deployment-domain data** (their KYC capture pipeline).
- Haar face detection is brittle (profile faces, occlusion) — swap
  `features.detect_face` for RetinaFace/MediaPipe in production; the
  interface is one function.
- Conformal sets guarantee marginal/per-class coverage, not fairness:
  audit coverage by subgroup before any BFSI deployment.
- A detector is an arms race: pair deployment with provenance signals
  (C2PA/metadata) and periodic recalibration, not a one-off threshold.

## References & context

- Reagvis Labs: multi-modal explainable deepfake screening (heatmaps,
  confidence) for KYC/legal/forensics/BFSI — Startup India DPIIT profile
  DIPP211073 and UPES Runway announcement (2026).
- CAIR, IIT Mandi: CV/robotics/medical imaging; NTIRE participation in
  robust AI-generated image detection — the natural research home for the
  cross-dataset + calibration study proposed here.
- FaceForensics++ (Rössler et al., ICCV'19); Celeb-DF (Li et al., CVPR'20);
  Grad-CAM (Selvaraju et al., ICCV'17); conformal prediction
  (Vovk et al.; Romano et al. CQR) — MAPIE implements the same Mondrian
  constructions used in `src/conformal.py`.
# Explainable-Deepfake-Synthetic-Media-Detector
