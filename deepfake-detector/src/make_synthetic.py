"""
Build the *proxy* demo dataset from portrait photographs.

IMPORTANT - read before citing numbers from this dataset:
FaceForensics++ and Celeb-DF require a research access request and are far
too large to fetch inside this sandbox, so for the runnable demo we create
labelled manipulations programmatically from portrait photos. The five
manipulation families below mimic the classic artefacts of face-swap /
re-enactment pipelines (skin over-smoothing, feathered-mask blending,
geometric warping, in-face resampling + double JPEG, colour transfer
mismatch). They are a *proxy* for benchmarking the forensic-feature model
and the conformal machinery end-to-end (identity-held-out), NOT a substitute
for FaceForensics++/Celeb-DF. The deep pipeline in train_deep.py is the
production path and consumes the real benchmarks.

Split discipline: every sample carries `group` = source-identity id. All
evaluation in train_lightweight.py is GroupKFold by identity, so the model
is always tested on people it has never seen.

Output: data/synthetic/<identity>__<variant>.jpg + data/synthetic/labels.csv
        data/raw_faces/ should contain one portrait per identity.
"""
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import canonical_crop, detect_face  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw_faces")
OUT_DIR = os.path.join(ROOT, "data", "synthetic")
rng = np.random.default_rng(7)

# Data-quality exclusions (documented, not cherry-picking by label: these
# sources cannot serve as "real" ground truth at all):
#  - older-...-2 : AI-generated stock portrait sold as a photo
#  - close-up--3 : hand occludes much of the face / off-centre crop
#  - close-up--4 : agency watermark printed across the face
EXCLUDE_SOURCES = {
    "older-person-portrait-face-photograph-2.jpg": "AI-generated stock image",
    "portrait-photograph-human-face-close-up--3.jpg": "hand occludes face",
    "portrait-photograph-human-face-close-up--4.jpg": "watermark across face",
}


def feather_mask(shape, scale=1.0, face_box=None):
    """Soft elliptical alpha mask (1 inside face, 0 outside),
    aligned to the detected face box when available."""
    h, w = shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if face_box is not None:
        fx, fy, fw, fh = [float(v) for v in face_box]
        cx, cy = fx + fw / 2.0, fy + fh / 2.0
        ax, ay = max(fw * 0.52 * scale, 8.0), max(fh * 0.58 * scale, 8.0)
    else:
        cx, cy = w / 2.0, h / 2.0
        ax, ay = w * 0.36 * scale, h * 0.42 * scale
    d = ((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2
    alpha = np.clip((1.0 - np.sqrt(d)) * 6.0 + 0.5, 0, 1)  # feathered edge
    return alpha[..., None].astype(np.float32)


def paste_inside(base, modified, scale=1.0, face_box=None):
    a = feather_mask(base.shape, scale, face_box)
    return (base * (1 - a) + modified * a).astype(np.uint8)


def manip_smooth(img, face_box=None):
    """GAN-style over-smoothed skin: strong bilateral+gaussian inside face."""
    sm = cv2.bilateralFilter(img, 9, 75, 75)
    sm = cv2.GaussianBlur(sm, (9, 9), 0)
    return paste_inside(img, sm, face_box=face_box)


def manip_blend(img, donor_crop, face_box=None):
    """Face-swap style blend: donor face, imperfect colour match, feathered."""
    donor = cv2.resize(donor_crop, (img.shape[1], img.shape[0]))
    # imperfect per-channel colour transfer (mean/std matched only partially)
    out = donor.astype(np.float32)
    for ch in range(3):
        m_d, s_d = donor[:, :, ch].mean(), donor[:, :, ch].std() + 1e-6
        m_b, s_b = img[:, :, ch].mean(), img[:, :, ch].std() + 1e-6
        out[:, :, ch] = (out[:, :, ch] - m_d) * (0.82 * s_b / s_d) + (0.82 * m_b + 0.18 * m_d)
    return paste_inside(img, np.clip(out, 0, 255).astype(np.uint8), face_box=face_box)


def manip_warp(img, face_box=None):
    """Local elastic warp of the inner face (re-enactment artefacts)."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = 6.0 * np.sin(yy / 31.0) * np.exp(-(((xx - w / 2) / (w * .4)) ** 2 + ((yy - h * .55) / (h * .35)) ** 2))
    dy = 4.0 * np.cos(xx / 37.0) * np.exp(-(((xx - w / 2) / (w * .4)) ** 2 + ((yy - h * .55) / (h * .35)) ** 2))
    warped = cv2.remap(img, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return paste_inside(img, warped, face_box=face_box)


def manip_resample(img, face_box=None):
    """In-face downscale/upscale + double JPEG (generator-decode artefacts)."""
    small = cv2.resize(img, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    ok, enc = cv2.imencode(".jpg", big, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if ok:
        big = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return paste_inside(img, big, face_box=face_box)


def manip_color(img, face_box=None):
    """Colour-transfer mismatch inside the face mask."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + 7) % 180
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.25, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 0.94 + 6, 0, 255)
    shifted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return paste_inside(img, shifted, face_box=face_box)


def global_augment_real(img, kind):
    """Whole-image transforms that must NOT flip the label to 'fake'."""
    if kind == "jpeg75":
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img
    if kind == "resize":
        s = cv2.resize(img, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
        return cv2.resize(s, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    if kind == "blur":
        return cv2.GaussianBlur(img, (3, 3), 0)
    return img


def build():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(RAW_DIR)
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    # pass 1: canonical real crops per identity
    crops = {}
    for i, f in enumerate(files):
        if f in EXCLUDE_SOURCES:
            print(f"exclude {f} ({EXCLUDE_SOURCES[f]})"); continue
        img = cv2.imread(os.path.join(RAW_DIR, f))
        if img is None:
            print(f"skip unreadable {f}"); continue
        face = detect_face(img)
        if face is None:
            print(f"skip no-face {f}"); continue
        crop, box = canonical_crop(img, face)
        crops[f"id{i:02d}|{f}"] = (crop, box)
    ids = sorted(crops.keys())
    print(f"{len(ids)} usable identities")

    rows = []
    def save(identity, variant, label, img):
        name = f"{identity.split('|')[0]}__{variant}.jpg"
        cv2.imwrite(os.path.join(OUT_DIR, name), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"file": name, "label": label, "group": identity.split("|")[0],
                     "variant": variant, "source": identity.split("|", 1)[1]})

    for k, identity in enumerate(ids):
        crop, box = crops[identity]
        donor = crops[ids[(k + 7) % len(ids)]][0] if len(ids) > 1 else crop
        save(identity, "real_clean", 0, crop)
        save(identity, "real_jpeg75", 0, global_augment_real(crop, "jpeg75"))
        save(identity, "real_resize", 0, global_augment_real(crop, "resize"))
        save(identity, "fake_smooth", 1, manip_smooth(crop, box))
        save(identity, "fake_blend", 1, manip_blend(crop, donor, box))
        save(identity, "fake_warp", 1, manip_warp(crop, box))
        save(identity, "fake_resample", 1, manip_resample(crop, box))
        save(identity, "fake_color", 1, manip_color(crop, box))

    with open(os.path.join(OUT_DIR, "labels.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "label", "group", "variant", "source"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} samples to {OUT_DIR}")
    return rows


if __name__ == "__main__":
    build()
