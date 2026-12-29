"""
Prediction + explanation layer used by the web demo (app.py) and the CLI.

For one image it returns:
  * p_fake, verdict and the conformal prediction set (with the promised
    coverage level) - {REAL}, {FAKE} or {REAL, FAKE} -> human review
  * a feature-level explanation: which forensic cues are anomalous relative
    to the real-image reference distribution (z-scores), in plain English
  * an occlusion-sensitivity heatmap: each spatial patch of the face crop is
    blurred away and the drop in P(fake) is measured. Patches whose removal
    collapses the 'fake' score are the ones driving the decision - this is
    the model-agnostic analogue of Grad-CAM for the lightweight model, and
    the same interface as gradcam.py provides for the deep model.
"""
import io
import json
import os
import sys

import cv2
import joblib
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conformal import MondrianConformal  # noqa: E402
from features import (FEATURE_DESCRIPTIONS, FEATURE_NAMES, canonical_crop,  # noqa: E402
                      detect_face, features_from_crop)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")


def load_image_rgb(data_bytes):
    img = Image.open(io.BytesIO(data_bytes)).convert("RGB")
    arr = np.asarray(img)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


class Predictor:
    def __init__(self, models_dir=MODELS):
        bundle = joblib.load(os.path.join(models_dir, "lightweight.joblib"))
        self.model = bundle["model"]
        self.model_name = bundle.get("model_name", "lightweight")
        with open(os.path.join(models_dir, "conformal.json")) as fh:
            self.conformal = MondrianConformal.from_dict(json.load(fh))
        with open(os.path.join(models_dir, "reference_stats.json")) as fh:
            ref = json.load(fh)
        self.real_stats = ref["real_stats"]
        self.importances = ref.get("importances", {})

    # ------------------------------------------------------------------ core
    def _prob_fake_from_crop(self, crop_bgr, face_box=None):
        feats = features_from_crop(crop_bgr, face_box)
        x = np.array([[feats[n] for n in FEATURE_NAMES]], dtype=float)
        return float(self.model.predict_proba(x)[0, 1]), feats

    def predict(self, img_bgr, heatmap=True, grid=7):
        face = detect_face(img_bgr)
        crop, box_in_crop = canonical_crop(img_bgr, face)
        p_fake, feats = self._prob_fake_from_crop(crop, box_in_crop)
        conf = self.conformal.predict_one(p_fake)

        # feature-level explanation: z vs real reference distribution
        explain = []
        for n in FEATURE_NAMES:
            st = self.real_stats[n]
            z = (feats[n] - st["mean"]) / st["std"]
            explain.append({"feature": n,
                            "label": FEATURE_DESCRIPTIONS[n],
                            "value": round(float(feats[n]), 4),
                            "real_mean": round(st["mean"], 4),
                            "z_vs_real": round(float(z), 2),
                            "importance": round(float(self.importances.get(n, 0)), 3)})
        explain.sort(key=lambda d: -abs(d["z_vs_real"]))

        result = {
            "p_fake": round(p_fake, 4),
            "p_real": round(1 - p_fake, 4),
            "model": self.model_name,
            "face_found": face is not None,
            "conformal": conf,
            "top_anomalies": explain[:6],
            "all_features": explain,
        }
        if heatmap:
            overlay, raw = self._occlusion_heatmap(crop, p_fake, grid=grid,
                                                   face_box=box_in_crop)
            result["_crop_bgr"] = crop
            result["_heatmap_bgr"] = overlay
            result["_heatmap_raw"] = raw
        return result

    def _occlusion_heatmap(self, crop, p_fake, grid=7, face_box=None):
        h, w = crop.shape[:2]
        ph, pw = h // grid, w // grid
        score = np.zeros((grid, grid), dtype=np.float32)
        for i in range(grid):
            for j in range(grid):
                y0, y1, x0, x1 = i * ph, (i + 1) * ph, j * pw, (j + 1) * pw
                patch = crop[y0:y1, x0:x1]
                blurred = cv2.GaussianBlur(crop.copy(), (0, 0), 7)
                occluded = crop.copy()
                occluded[y0:y1, x0:x1] = blurred[y0:y1, x0:x1]
                if patch.shape[0] == 0 or patch.shape[1] == 0:
                    continue
                p_occ, _ = self._prob_fake_from_crop(occluded, face_box)
                score[i, j] = p_fake - p_occ   # >0: patch pushes verdict to FAKE
        lo, hi = float(np.min(score)), float(np.max(score))
        norm = (score - lo) / (hi - lo + 1e-9) if hi > lo else np.zeros_like(score)
        heat = cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC)
        heat_u8 = np.uint8(np.clip(heat, 0, 1) * 255)
        colormap = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(crop, 0.55, colormap, 0.45, 0)
        return overlay, score


def bgr_to_data_uri(img_bgr, max_side=512):
    import base64
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main_cli():
    """python -m src.predictor <image> [--no-heatmap] [--out heatmap.png]"""
    import argparse
    ap = argparse.ArgumentParser(description="Explainable deepfake check (lightweight model)")
    ap.add_argument("image")
    ap.add_argument("--out", default=None, help="save heatmap overlay PNG here")
    ap.add_argument("--no-heatmap", action="store_true")
    args = ap.parse_args()
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"could not read {args.image}")
    pred = Predictor().predict(img, heatmap=not args.no_heatmap)
    overlay = pred.pop("_heatmap_bgr", None); pred.pop("_crop_bgr", None); pred.pop("_heatmap_raw", None)
    print(json.dumps(pred, indent=2))
    if overlay is not None and args.out:
        cv2.imwrite(args.out, overlay)
        print(f"heatmap saved -> {args.out}")


if __name__ == "__main__":
    main_cli()
