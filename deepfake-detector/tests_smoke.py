"""Smoke tests: conformal guarantees (synthetic, known distribution) +
end-to-end predictor on demo samples. Run: python tests_smoke.py"""
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from conformal import MondrianConformal, evaluate_sets  # noqa: E402

rng = np.random.default_rng(0)

# --- conformal: on exchangeable data, coverage must hold at ~90% ----------
def test_conformal_coverage():
    # a decent-but-imperfect classifier: p_fake drawn around the truth
    n = 4000
    y = rng.integers(0, 2, n)
    score = np.clip(rng.normal(np.where(y == 1, 0.72, 0.28), 0.18), 0.01, 0.99)
    probs = np.column_stack([1 - score, score])
    cal = MondrianConformal(alpha=0.10).fit(probs[:2000], y[:2000])
    diag = evaluate_sets(cal.predict_sets(probs[2000:]), y[2000:])
    assert diag["coverage"] >= 0.87, diag          # >=90% target (sampling slack)
    assert diag["coverage_per_class"]["REAL"] >= 0.85, diag
    assert diag["coverage_per_class"]["FAKE"] >= 0.85, diag
    assert diag["mean_set_size"] >= 1.0
    print("conformal coverage test:", {k: round(v, 3) if isinstance(v, float) else v
                                       for k, v in diag.items()})
    # confident case -> singleton; borderline -> both (review)
    assert cal.predict_one(0.99)["set"] == ["FAKE"]
    assert cal.predict_one(0.5)["action"] in ("human_review", "confident")
    print("predict_one sanity:", cal.predict_one(0.99), "|", cal.predict_one(0.5))


def test_predictor():
    from predictor import Predictor
    pred = Predictor()
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data", "synthetic")
    for name in ["id00__real_clean.jpg", "id00__fake_smooth.jpg",
                 "id00__fake_blend.jpg"]:
        img = cv2.imread(os.path.join(base, name))
        r = pred.predict(img, heatmap=True)
        assert 0.0 <= r["p_fake"] <= 1.0
        assert r["_heatmap_bgr"] is not None and r["_heatmap_bgr"].shape[:2] == (256, 256)
        assert len(r["top_anomalies"]) == 6
        print(f"{name:28s} p_fake={r['p_fake']:.3f} set={r['conformal']['set']} "
              f"verdict={r['conformal']['verdict']} action={r['conformal']['action']}")
    print("predictor smoke test passed")


if __name__ == "__main__":
    test_conformal_coverage()
    test_predictor()
    print("ALL SMOKE TESTS PASSED")
