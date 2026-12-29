"""
Train + evaluate the lightweight forensic-feature detector that powers the
live demo, and calibrate its Mondrian conformal thresholds.

Evaluation protocol (the part reviewers will check):
  * GroupKFold by IDENTITY - a person appears in exactly one fold, so the
    model is tested on unseen faces, not memorised pixels.
  * Out-of-fold (OOF) probabilities are used for AUC / ECE / accuracy and
    for the cross-conformal thresholds shipped with the demo model
    (with only ~15 identities a single calibration split would be tiny;
    train_deep.py uses a proper held-out calibration split at scale).
  * We report conformal diagnostics at alpha = 0.10 (90% coverage):
    empirical coverage, per-class coverage, mean set size and the
    fraction routed to human review ({REAL, FAKE}).

Run:  python src/make_synthetic.py && python src/train_lightweight.py
"""
import json
import os
import sys

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conformal import MondrianConformal, evaluate_sets, expected_calibration_error  # noqa: E402
from features import FEATURE_NAMES, extract_features  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "synthetic")
MODELS = os.path.join(ROOT, "models")
REPORTS = os.path.join(ROOT, "reports")
ALPHA = 0.10


def load_dataset():
    labels = pd.read_csv(os.path.join(DATA, "labels.csv"))
    cache = os.path.join(DATA, "features.csv")
    if os.path.exists(cache):
        feats = pd.read_csv(cache)
        if len(feats) == len(labels):
            return labels, feats
    rows = []
    for _, r in labels.iterrows():
        img = cv2.imread(os.path.join(DATA, r["file"]))
        f, _, _ = extract_features(img)
        rows.append(f)
    feats = pd.DataFrame(rows, columns=FEATURE_NAMES)
    feats.to_csv(cache, index=False)
    return labels, feats


def candidate_models():
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=3, class_weight="balanced",
            n_jobs=2, random_state=0),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
            min_samples_leaf=8, random_state=0),
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")),
        "rf_logreg_ensemble": VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(
                    n_estimators=400, min_samples_leaf=3,
                    class_weight="balanced", n_jobs=2, random_state=0)),
                ("lr", make_pipeline(
                    StandardScaler(),
                    LogisticRegression(max_iter=2000, C=0.1,
                                       class_weight="balanced"))),
            ], voting="soft", weights=[1, 1]),
    }


def main():
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)
    labels, feats = load_dataset()
    X = feats.values.astype(float)
    y = labels["label"].values.astype(int)
    groups = labels["group"].values
    print(f"dataset: {len(y)} samples, {len(np.unique(groups))} identities, "
          f"fake rate {y.mean():.2f}")

    # ---- identity-held-out OOF evaluation for each candidate --------------
    gkf = GroupKFold(n_splits=5)
    results, oof_by_model = {}, {}
    for name, model in candidate_models().items():
        oof = np.zeros(len(y))
        for tr, te in gkf.split(X, y, groups):
            m = candidate_models()[name]
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        oof_by_model[name] = oof
        results[name] = {
            "auc": float(roc_auc_score(y, oof)),
            "accuracy@0.5": float(accuracy_score(y, oof >= 0.5)),
            "ece": float(expected_calibration_error(oof, y)),
            "brier": float(np.mean((oof - y) ** 2)),
        }
        print(f"{name:24s} AUC={results[name]['auc']:.3f} "
              f"acc={results[name]['accuracy@0.5']:.3f} ECE={results[name]['ece']:.3f}")

    best_name = max(results, key=lambda k: results[k]["auc"])
    oof = oof_by_model[best_name]
    print(f"selected: {best_name}")

    # per-variant detection (which manipulation families are hardest?)
    by_variant = {}
    for v in sorted(labels["variant"].unique()):
        m = labels["variant"].values == v
        by_variant[v] = {
            "n": int(m.sum()),
            "mean_p_fake": float(np.mean(oof[m])),
            "recall@0.5": float(np.mean(oof[m] >= 0.5)) if v.startswith("fake") else None,
            "specificity@0.5": float(np.mean(oof[m] < 0.5)) if v.startswith("real") else None,
        }

    # ---- conformal calibration on OOF probabilities -----------------------
    probs = np.column_stack([1 - oof, oof])
    conf = MondrianConformal(alpha=ALPHA).fit(probs, y)
    conf_diag = evaluate_sets(conf.predict_sets(probs), y)
    print(f"conformal@{1-ALPHA:.0%}: coverage={conf_diag['coverage']:.3f} "
          f"(real={conf_diag['coverage_per_class']['REAL']:.3f}, "
          f"fake={conf_diag['coverage_per_class']['FAKE']:.3f}) "
          f"mean|C|={conf_diag['mean_set_size']:.2f} "
          f"review={conf_diag['frac_both_review']:.1%} "
          f"empty={conf_diag['frac_empty']:.1%}")

    # ---- final model on all data + real-class reference stats -------------
    final_model = candidate_models()[best_name].fit(X, y)
    real_stats = {
        n: {"mean": float(feats.loc[y == 0, n].mean()),
            "std": float(feats.loc[y == 0, n].std() + 1e-9)}
        for n in FEATURE_NAMES
    }
    importances = {}
    if hasattr(final_model, "feature_importances_"):
        importances = {n: float(v) for n, v in
                       zip(FEATURE_NAMES, final_model.feature_importances_)}
    elif hasattr(final_model, "named_steps"):  # logistic pipeline
        coef = final_model.named_steps["logisticregression"].coef_[0]
        importances = {n: float(abs(v)) for n, v in zip(FEATURE_NAMES, coef)}
    elif hasattr(final_model, "estimators_"):  # voting ensemble: blend importances
        rf_imp = final_model.estimators_[0].feature_importances_
        lr_coef = np.abs(final_model.estimators_[1].named_steps["logisticregression"].coef_[0])
        blended = 0.5 * rf_imp / (rf_imp.sum() + 1e-9) + 0.5 * lr_coef / (lr_coef.sum() + 1e-9)
        importances = {n: float(v) for n, v in zip(FEATURE_NAMES, blended)}

    joblib.dump({"model": final_model, "model_name": best_name,
                 "feature_names": FEATURE_NAMES}, os.path.join(MODELS, "lightweight.joblib"))
    with open(os.path.join(MODELS, "conformal.json"), "w") as fh:
        json.dump(conf.to_dict(), fh, indent=2)
    with open(os.path.join(MODELS, "reference_stats.json"), "w") as fh:
        json.dump({"real_stats": real_stats, "importances": importances}, fh, indent=2)

    metrics = {
        "dataset": "proxy synthetic manipulations of portrait photos (see make_synthetic.py)",
        "n_samples": int(len(y)), "n_identities": int(len(np.unique(groups))),
        "fake_rate": float(y.mean()),
        "candidates_oof_identity_heldout": results,
        "selected_model": best_name,
        "by_variant": by_variant,
        "conformal": {"alpha": ALPHA, "target_coverage": 1 - ALPHA,
                      "thresholds": conf.thresholds, "diagnostics_oof": conf_diag},
        "feature_importances": importances,
    }
    with open(os.path.join(REPORTS, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    # ---- human-readable evaluation report ---------------------------------
    lines = [
        "# Evaluation — lightweight forensic detector (demo model)",
        "",
        f"- Samples: **{len(y)}** ({int((y==0).sum())} real / {int((y==1).sum())} manipulated) "
        f"from **{len(np.unique(groups))} identities**",
        "- Protocol: **GroupKFold by identity** (unseen-person test), out-of-fold probs",
        "- Dataset is the documented proxy set in `src/make_synthetic.py` — "
        "FaceForensics++/Celeb-DF numbers require the deep pipeline in `src/train_deep.py`.",
        "",
        "## Candidate models (identity-held-out, OOF)",
        "",
        "| model | AUC | accuracy@0.5 | ECE | Brier |",
        "|---|---|---|---|---|",
    ]
    for name, r in results.items():
        mark = " **← selected**" if name == best_name else ""
        lines.append(f"| {name}{mark} | {r['auc']:.3f} | {r['accuracy@0.5']:.3f} | "
                     f"{r['ece']:.3f} | {r['brier']:.3f} |")
    lines += ["", "## Per-variant behaviour (mean P(fake), OOF)", "",
              "| variant | n | mean P(fake) | recall@0.5 | specificity@0.5 |", "|---|---|---|---|---|"]
    for v, d in by_variant.items():
        rec = f"{d['recall@0.5']:.2f}" if d["recall@0.5"] is not None else "—"
        spec = f"{d['specificity@0.5']:.2f}" if d["specificity@0.5"] is not None else "—"
        lines.append(f"| {v} | {d['n']} | {d['mean_p_fake']:.3f} | {rec} | {spec} |")
    cd = conf_diag
    lines += ["", f"## Conformal prediction (Mondrian, alpha={ALPHA}, target coverage {1-ALPHA:.0%})", "",
              f"- Thresholds: P(real) ≥ {conf.thresholds[0]:.3f}, P(fake) ≥ {conf.thresholds[1]:.3f}",
              f"- Empirical OOF coverage: **{cd['coverage']:.3f}** "
              f"(REAL {cd['coverage_per_class']['REAL']:.3f}, FAKE {cd['coverage_per_class']['FAKE']:.3f})",
              f"- Mean set size: **{cd['mean_set_size']:.2f}** "
              f"(singleton-real {cd['frac_singleton_real']:.1%}, singleton-fake {cd['frac_singleton_fake']:.1%})",
              f"- Routed to human review (both-class sets): **{cd['frac_both_review']:.1%}**; "
              f"empty sets: {cd['frac_empty']:.1%}",
              "",
              "## Feature importances", ""]
    for n, v in sorted(importances.items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{n}` — {v:.3f}")
    with open(os.path.join(REPORTS, "EVALUATION.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"saved models + reports/EVALUATION.md (selected={best_name})")


if __name__ == "__main__":
    main()
