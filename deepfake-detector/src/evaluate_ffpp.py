"""
Evaluate the lightweight forensic detector on REAL FaceForensics++ (c23).

Protocol (official, identity-disjoint splits from fetch_ffpp_subset.py):
  train  = model fitting        (36 official train pairs, 900 frames)
  val    = model selection + Mondrian conformal calibration (14 pairs)
  test   = untouched final evaluation (20 pairs, 500 frames, 100 videos)

Reported at frame level AND video level (frames of a video averaged -
the deployment unit). Per-manipulation-method breakdowns included.
Also evaluates the *proxy-trained* ablation model (models/proxy_lightweight.joblib)
zero-shot on the
FF++ test split, to quantify proxy->real generalisation honestly.

Outputs: reports/FFPP_EVALUATION.md, reports/ffpp_metrics.json and a
trained bundle models/ffpp_lightweight.joblib (+ conformal thresholds).
The web demo is NOT auto-swapped; see FFPP_EVALUATION.md recommendation.
"""
import json
import os
import sys

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conformal import MondrianConformal, evaluate_sets, expected_calibration_error  # noqa: E402
from features import FEATURE_NAMES, extract_features  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "ffpp_subset")
MODELS = os.path.join(ROOT, "models")
REPORTS = os.path.join(ROOT, "reports")
ALPHA = 0.10


def candidate_models():
    rf = lambda: RandomForestClassifier(  # noqa: E731
        n_estimators=400, min_samples_leaf=3, class_weight="balanced",
        n_jobs=2, random_state=0)
    lr = lambda C: make_pipeline(  # noqa: E731
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=C, class_weight="balanced"))
    return {
        "random_forest": rf(),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
            min_samples_leaf=8, random_state=0),
        "logistic_regression": lr(0.5),
        "rf_logreg_ensemble": VotingClassifier(
            estimators=[("rf", rf()), ("lr", lr(0.1))],
            voting="soft", weights=[1, 1]),
    }


def load_features(meta):
    cache = os.path.join(DATA, "features.csv")
    if os.path.exists(cache):
        feats = pd.read_csv(cache)
        if len(feats) == len(meta):
            return feats
    rows = []
    for i, rel in enumerate(meta["file"]):
        img = cv2.imread(os.path.join(DATA, rel))
        f, _, _ = extract_features(img)
        rows.append(f)
        if (i + 1) % 250 == 0:
            print(f"  features {i+1}/{len(meta)}")
    feats = pd.DataFrame(rows, columns=FEATURE_NAMES)
    feats.to_csv(cache, index=False)
    return feats


def frame_metrics(y, p):
    return {"auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            "accuracy@0.5": float(accuracy_score(y, p >= 0.5)),
            "ece": float(expected_calibration_error(p, y)),
            "brier": float(np.mean((p - y) ** 2))}


def video_level(meta_split, p):
    """Average frame probs per video -> (y_video, p_video, video_keys)."""
    df = meta_split.assign(p=p)
    g = df.groupby(["method", "target", "source", "video"], as_index=False, dropna=False).agg(
        p=("p", "mean"), label=("label", "first"))
    return g["label"].values, g["p"].values, g


def main():
    os.makedirs(REPORTS, exist_ok=True)
    meta = pd.read_csv(os.path.join(DATA, "metadata.csv"))
    meta["source"] = meta["source"].fillna("")
    n_vid = meta.groupby("split").apply(lambda d: d.groupby(["method", "video"]).ngroups, include_groups=False)
    print(f"FF++ subset: {len(meta)} frames, {n_vid.to_dict()} videos/split")
    feats = load_features(meta)
    X = feats.values.astype(float)
    y = meta["label"].values.astype(int)
    parts = {s: (meta["split"].values == s) for s in ("train", "val", "test")}

    # ---- model selection on VAL (never test) -------------------------------
    print("\nmodel selection (val split):")
    val_results, fitted = {}, {}
    for name, model in candidate_models().items():
        m = candidate_models()[name].fit(X[parts["train"]], y[parts["train"]])
        p_val = m.predict_proba(X[parts["val"]])[:, 1]
        val_results[name] = frame_metrics(y[parts["val"]], p_val)
        fitted[name] = m
        print(f"  {name:24s} val AUC={val_results[name]['auc']:.3f} "
              f"acc={val_results[name]['accuracy@0.5']:.3f} ECE={val_results[name]['ece']:.3f}")
    best = max(val_results, key=lambda k: val_results[k]["auc"])
    model = fitted[best]
    print(f"selected on val: {best}")

    # ---- conformal calibration on val, evaluation on test -------------------
    p_val = model.predict_proba(X[parts["val"]])[:, 1]
    conf = MondrianConformal(alpha=ALPHA).fit(
        np.column_stack([1 - p_val, p_val]), y[parts["val"]])
    p_test = model.predict_proba(X[parts["test"]])[:, 1]
    y_test = y[parts["test"]]
    test_frame = frame_metrics(y_test, p_test)
    sets = conf.predict_sets(np.column_stack([1 - p_test, p_test]))
    conf_diag = evaluate_sets(sets, y_test)

    # video-level test metrics
    mt = meta[parts["test"]].reset_index(drop=True)
    y_vid, p_vid, gvid = video_level(mt, p_test)
    test_video = frame_metrics(y_vid, p_vid)

    # per-method (video-level AUC: this method's fakes vs all real videos)
    per_method = {}
    real_mask = gvid["method"].values == "original"
    for meth in ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]:
        mm = real_mask | (gvid["method"].values == meth)
        per_method[meth] = float(roc_auc_score(y_vid[mm], p_vid[mm]))

    # ---- zero-shot: proxy-trained ablation model on FF++ test ---------------
    # NOTE: models/lightweight.joblib is now the FF++ bundle itself (shipped
    # demo), so load the preserved proxy bundle explicitly.
    proxy = joblib.load(os.path.join(MODELS, "proxy_lightweight.joblib"))["model"]
    p_proxy = proxy.predict_proba(X[parts["test"]])[:, 1]
    proxy_frame = frame_metrics(y_test, p_proxy)
    _, p_proxy_vid, _ = video_level(mt, p_proxy)
    proxy_video = frame_metrics(y_vid, p_proxy_vid)

    # ---- save FF++ bundle ------------------------------------------------------
    real_stats = {n: {"mean": float(feats.loc[parts["train"] & (y == 0), n].mean()),
                      "std": float(feats.loc[parts["train"] & (y == 0), n].std() + 1e-9)}
                  for n in FEATURE_NAMES}
    importances = {}
    if hasattr(model, "feature_importances_"):
        importances = {n: float(v) for n, v in zip(FEATURE_NAMES, model.feature_importances_)}
    elif hasattr(model, "estimators_"):
        rf_imp = model.estimators_[0].feature_importances_
        lr_coef = np.abs(model.estimators_[1].named_steps["logisticregression"].coef_[0])
        blended = 0.5 * rf_imp / (rf_imp.sum() + 1e-9) + 0.5 * lr_coef / (lr_coef.sum() + 1e-9)
        importances = {n: float(v) for n, v in zip(FEATURE_NAMES, blended)}
    elif hasattr(model, "named_steps"):
        coef = model.named_steps["logisticregression"].coef_[0]
        importances = {n: float(abs(v)) for n, v in zip(FEATURE_NAMES, coef)}
    joblib.dump({"model": model, "model_name": f"ffpp_{best}",
                 "feature_names": FEATURE_NAMES},
                os.path.join(MODELS, "ffpp_lightweight.joblib"))
    with open(os.path.join(MODELS, "ffpp_conformal.json"), "w") as fh:
        json.dump(conf.to_dict(), fh, indent=2)
    with open(os.path.join(MODELS, "ffpp_reference_stats.json"), "w") as fh:
        json.dump({"real_stats": real_stats, "importances": importances}, fh, indent=2)

    metrics = {
        "dataset": "FaceForensics++ c23 subset via src/fetch_ffpp_subset.py "
                   "(official identity-disjoint splits; 36 train / 14 val / 20 test pairs)",
        "frames": {s: int(parts[s].sum()) for s in parts},
        "videos_test": int(len(y_vid)),
        "selected_on_val": best,
        "val_selection": val_results,
        "test_frame_level": test_frame,
        "test_video_level": test_video,
        "test_video_auc_per_method_vs_real": per_method,
        "conformal": {"alpha": ALPHA, "thresholds": conf.thresholds,
                      "test_frame_diagnostics": conf_diag},
        "proxy_ablation_model_zero_shot_on_ffpp_test": {
            "frame_level": proxy_frame, "video_level": proxy_video},
        "feature_importances": importances,
    }
    with open(os.path.join(REPORTS, "ffpp_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    L = [
        "# Evaluation — REAL FaceForensics++ (c23) subset, lightweight forensic model",
        "",
        "Dataset: `data/ffpp_subset/` built by `src/fetch_ffpp_subset.py` from the",
        "FaceForensics++ c23 mirror with **official identity-disjoint splits**",
        f"(train {int(parts['train'].sum())} frames / val {int(parts['val'].sum())} / "
        f"test {int(parts['test'].sum())} frames; 5 sampled frames per video; "
        "methods: Deepfakes, Face2Face, FaceSwap, NeuralTextures).",
        "Model selection on **val**, conformal calibration on **val**, test untouched until now.",
        "",
        "## Model selection (val, frame-level)",
        "", "| model | AUC | accuracy@0.5 | ECE |", "|---|---|---|---|",
    ]
    for name, r in val_results.items():
        mark = " **← selected**" if name == best else ""
        L.append(f"| {name}{mark} | {r['auc']:.3f} | {r['accuracy@0.5']:.3f} | {r['ece']:.3f} |")
    L += ["", "## Final test results (selected model)", "",
          "| level | AUC | accuracy@0.5 | ECE | Brier |", "|---|---|---|---|---|",
          f"| frame ({len(y_test)} frames) | {test_frame['auc']:.3f} | {test_frame['accuracy@0.5']:.3f} | {test_frame['ece']:.3f} | {test_frame['brier']:.3f} |",
          f"| video ({len(y_vid)} videos, frame-mean prob) | {test_video['auc']:.3f} | {test_video['accuracy@0.5']:.3f} | {test_video['ece']:.3f} | {test_video['brier']:.3f} |",
          "", "### Video-level AUC by manipulation method (vs originals)", "",
          "| method | AUC |", "|---|---|",
          *[f"| {m} | {v:.3f} |" for m, v in per_method.items()],
          "",
          f"## Conformal (Mondrian, alpha={ALPHA}) — calibrated on val, tested on test",
          "",
          f"- Thresholds: P(real) ≥ {conf.thresholds[0]:.3f}, P(fake) ≥ {conf.thresholds[1]:.3f}",
          f"- Test coverage: **{conf_diag['coverage']:.3f}** (target {1-ALPHA:.0%}; "
          f"REAL {conf_diag['coverage_per_class']['REAL']:.3f}, FAKE {conf_diag['coverage_per_class']['FAKE']:.3f})",
          f"- Mean set size {conf_diag['mean_set_size']:.2f}; routed to human review "
          f"**{conf_diag['frac_both_review']:.1%}**; empty {conf_diag['frac_empty']:.1%}",
          "- Note: frames within a video are correlated, so frame-level coverage is "
          "an estimate clustered by video/identity; video-level AUC above is the "
          "deployment-relevant number.",
          "",
          "## Proxy ablation model → FF++ transfer (zero-shot, no retraining)", "",
          f"- Frame AUC {proxy_frame['auc']:.3f} · Video AUC {proxy_video['auc']:.3f} "
          f"(video acc {proxy_video['accuracy@0.5']:.3f})",
          "- This is why the demo must be retrained per domain: cues learned from",
          "  proxy manipulations transfer only partially to real generator artefacts.",
          "",
          "## Feature importances", ""]
    for n, v in sorted(importances.items(), key=lambda kv: -kv[1]):
        L.append(f"- `{n}` — {v:.3f}")
    L += ["", "## Scope", "",
          "- Subset scale (70 identity-pairs) — directional, not a leaderboard claim.",
          "- Lightweight forensic features only; the EfficientNet/ViT pipeline in",
          "  `src/train_deep.py` is the production model class for this dataset.",
          "- c23 compression only (c40/LQ and raw variants are future work)."]
    with open(os.path.join(REPORTS, "FFPP_EVALUATION.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")

    print(f"\nSELECTED {best}")
    print(f"test frame : AUC={test_frame['auc']:.3f} acc={test_frame['accuracy@0.5']:.3f} ECE={test_frame['ece']:.3f}")
    print(f"test video : AUC={test_video['auc']:.3f} acc={test_video['accuracy@0.5']:.3f} ECE={test_video['ece']:.3f}")
    print(f"per-method video AUC: {per_method}")
    print(f"conformal: coverage={conf_diag['coverage']:.3f} review={conf_diag['frac_both_review']:.1%} mean|C|={conf_diag['mean_set_size']:.2f}")
    print(f"proxy zero-shot FF++ test: frame AUC={proxy_frame['auc']:.3f} video AUC={proxy_video['auc']:.3f}")
    print("saved reports/FFPP_EVALUATION.md + models/ffpp_* bundle")


if __name__ == "__main__":
    main()
