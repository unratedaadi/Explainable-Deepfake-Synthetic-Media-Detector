"""
Forensic feature extraction for the lightweight (demo) detector.

These are classic media-forensics cues that deepfake / face-swap pipelines
tend to disturb, and that the deep model (model_deep.py) is expected to
learn implicitly:

  * high-frequency energy  -- GAN / smoothing pipelines leave unnaturally
                              smooth, or unnaturally noisy, skin
  * noise-residual mismatch-- interior of a swapped face has a different
                              sensor-noise/JPEG texture than the surround
  * blending-boundary gradient -- feathered alpha masks leave a faint edge
                              ring where donor and host pixels meet
  * JPEG blockiness / double-compression error (ELA-style)
  * resampling peaks in the FFT (resize up/down inside the face)
  * colour / chroma discontinuity between face interior and its surround
  * left-right / top-bottom noise asymmetry (one half blended more)

Everything is computed on a canonical 256x256 face-centred crop and most
features are *ratios* (interior vs surround), so a global JPEG re-save or
resize of the whole image moves real and fake images together.
"""
import cv2
import numpy as np

CROP = 256

FEATURE_DESCRIPTIONS = {
    "hf_energy_ratio":        "High-frequency energy in skin (FFT)",
    "fft_mid_ratio":          "Mid-frequency energy ratio (FFT)",
    "noise_std_interior":     "Noise-residual level inside face",
    "noise_ratio_in_out":     "Noise inside vs outside face",
    "ela_ratio_in_out":       "JPEG re-compression error, in vs out (ELA)",
    "boundary_grad_ratio":    "Gradient strength on the blending boundary",
    "blockiness_ratio":       "JPEG 8x8 block-boundary discontinuity",
    "color_diff_ring":        "Colour jump between face and its surround",
    "chroma_std_interior":    "Colour-channel variability inside face",
    "saturation_mean":        "Mean saturation inside face",
    "lap_ratio_in_out":       "Sharpness (Laplacian) inside vs outside",
    "noise_lr_asym":          "Left-right noise asymmetry",
    "noise_tb_asym":          "Top-bottom noise asymmetry",
    "resample_peak":          "FFT periodicity from in-face resampling",
    "grad_entropy":           "Gradient-orientation entropy (texture richness)",
    "skin_hf_lower":          "High-frequency texture of lower face (cheeks/mouth)",
}
FEATURE_NAMES = list(FEATURE_DESCRIPTIONS.keys())


# ---------------------------------------------------------------- detection
def _face_cascade():
    return cv2.CascadeClassifier(cv2.data.haarcascades +
                                 "haarcascade_frontalface_default.xml")


def detect_face(img_bgr):
    """Largest frontal face box (x, y, w, h) or None.

    Tight face crops often fail Haar detection for lack of surrounding
    context, so a reflect-padded variant is tried as well (coordinates are
    mapped back). Attempts run strict -> padded -> relaxed."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cascade = _face_cascade()
    pad = int(0.30 * min(gray.shape))
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REFLECT)

    def _largest(image, scale, neighbours, min_size, offset=0):
        faces = cascade.detectMultiScale(image, scale, neighbours,
                                         minSize=(min_size, min_size))
        if len(faces) == 0:
            return None
        f = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
        x, y, w, h = [int(v) for v in f[:4]]
        x, y = x - offset, y - offset
        # padded detection can place boxes partly outside the real image
        # (in the reflected margin): clip to the actual image bounds
        H, W = img_bgr.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        return (x0, y0, x1 - x0, y1 - y0)

    for image, off, scale, neigh, ms in [
            (gray, 0, 1.1, 5, 36),
            (padded, pad, 1.1, 5, 36),
            (gray, 0, 1.05, 3, 30),
            (padded, pad, 1.05, 3, 30)]:
        box = _largest(image, scale, neigh, ms, off)
        if box is not None:
            return box
    return None


def canonical_crop(img_bgr, face_box=None, size=CROP):
    """Centre a square crop (1.7x face size) on the face, resize to size x size.

    Returns (crop, face_box_in_crop_coords_or_None) so downstream masks can
    be aligned to the *actual* detected face, not an assumed centred ellipse.
    """
    h, w = img_bgr.shape[:2]
    if face_box is None:
        face_box = detect_face(img_bgr)
    if face_box is None:
        s = min(h, w)
        x0, y0 = (w - s) // 2, (h - s) // 2
        crop = img_bgr[y0:y0 + s, x0:x0 + s]
        return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA), None
    x, y, fw, fh = face_box
    cx = float(np.clip(x + fw / 2.0, 0, w - 1)); cy = float(np.clip(y + fh / 2.0, 0, h - 1))
    half = max(fw, fh) * 0.85
    x0 = int(max(0, cx - half)); x1 = int(min(w, cx + half))
    y0 = int(max(0, cy - half)); y1 = int(min(h, cy + half))
    if x1 - x0 < 16 or y1 - y0 < 16:  # degenerate box near a corner: square fallback
        s = min(h, w)
        x0, y0 = int(np.clip(cx - s / 2, 0, max(w - s, 0))), int(np.clip(cy - s / 2, 0, max(h - s, 0)))
        x1, y1 = x0 + s, y0 + s
    crop = img_bgr[y0:y1, x0:x1]
    scale = size / max(x1 - x0, 1)
    box_in_crop = ((x - x0) * scale, (y - y0) * scale, fw * scale, fh * scale)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA), box_in_crop


# ---------------------------------------------------------------- masks
def _ellipse_masks(size=CROP, face_box=None):
    """Interior ellipse, boundary ring, exterior on the canonical crop,
    aligned to the detected face box when available."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    if face_box is not None:
        fx, fy, fw, fh = [float(v) for v in face_box]
        cx, cy = fx + fw / 2.0, fy + fh / 2.0
        ax, ay = max(fw * 0.52, 8.0), max(fh * 0.58, 8.0)
    else:
        cx = cy = size / 2.0
        ax, ay = size * 0.36, size * 0.42
    d = ((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2
    interior = d < 1.0
    ring = (d >= 1.0) & (d < 1.45)            # just outside the face ellipse
    boundary = (d >= 0.92) & (d < 1.12)       # straddling the ellipse edge
    exterior = d >= 1.45
    inner_core = d < 0.55                     # deep interior (avoid boundary)
    return interior, ring, boundary, exterior, inner_core, (cx, cy)


# ---------------------------------------------------------------- features
def _fft_band_ratios(gray_f):
    """Low / mid / high radial FFT energy fractions of the (windowed) patch."""
    h, w = gray_f.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    F = np.abs(np.fft.fftshift(np.fft.fft2((gray_f - gray_f.mean()) * win)))
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (w / 2)
    total = F.sum() + 1e-9
    low = F[r < 0.08].sum() / total
    mid = F[(r >= 0.08) & (r < 0.35)].sum() / total
    high = F[r >= 0.35].sum() / total
    return float(low), float(mid), float(high), F, r


def features_from_crop(crop_bgr, face_box=None):
    """Feature dict from a canonical 256x256 crop (see canonical_crop).
    face_box is in crop coordinates (as returned by canonical_crop)."""
    img = crop_bgr
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    interior, ring, boundary, exterior, core, (fcx, fcy) = _ellipse_masks(
        img.shape[0], face_box)
    eps = 1e-6
    cx_px = int(np.clip(round(fcx), 0, img.shape[1] - 1))
    cy_px = int(np.clip(round(fcy), 0, img.shape[0] - 1))
    c = cx_px  # legacy name below: split column

    # --- frequency domain (128x128 patch centred on the face) --------------
    padded = cv2.copyMakeBorder(gray_f, 64, 64, 64, 64, cv2.BORDER_REFLECT)
    patch = padded[cy_px:cy_px + 128, cx_px:cx_px + 128]
    if patch.size == 0:
        patch = cv2.resize(gray_f, (128, 128))
    elif patch.shape != (128, 128):
        patch = cv2.resize(patch, (128, 128))
    _, mid_r, high_r, F, rgrid = _fft_band_ratios(patch)
    # resampling periodicity: peakiness of the radial spectrum
    radial = np.array([F[(rgrid >= rr) & (rgrid < rr + 0.02)].mean()
                       for rr in np.arange(0.05, 0.95, 0.02)])
    resample_peak = float(radial.max() / (np.median(radial) + eps))

    # --- noise residual (image - median blur) ------------------------------
    med = cv2.medianBlur(gray, 3).astype(np.float32)
    noise = np.abs(gray_f - med)
    noise_in = float(noise[core].mean())
    # local surround (ring just outside face) - NOT far background, whose
    # smoothness (studio backdrop etc.) would confound studio portraits
    surround = ring if ring.any() else exterior
    noise_out = float(noise[surround].mean()) + eps
    yy_grid, xx_grid = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    left_m = core & (xx_grid < cx_px); right_m = core & (xx_grid >= cx_px)
    top_m = core & (yy_grid < cy_px); bot_m = core & (yy_grid >= cy_px)
    lm = float(noise[left_m].mean()) if left_m.any() else noise_in
    rm = float(noise[right_m].mean()) if right_m.any() else noise_in
    tm = float(noise[top_m].mean()) if top_m.any() else noise_in
    bm = float(noise[bot_m].mean()) if bot_m.any() else noise_in
    noise_lr = abs(lm - rm) / (lm + rm + eps) * 2
    noise_tb = abs(tm - bm) / (tm + bm + eps) * 2

    # lower-face ("skin") high-frequency: bottom half of core
    lower = bot_m
    skin_hf = float(noise[lower].mean()) if lower.any() else noise_in

    # --- ELA-style: error after JPEG re-encode at q75 ----------------------
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    ela = np.zeros_like(gray_f)
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        ela = np.abs(gray_f - dec)
    ela_ratio = float(ela[core].mean() / (ela[surround].mean() + eps))

    # --- gradients / sharpness ---------------------------------------------
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    boundary_ratio = float(grad[boundary].mean() / (grad[core].mean() + eps))
    lap = cv2.Laplacian(gray_f, cv2.CV_32F)
    lap_in = float(np.var(lap[core])) + eps
    lap_out = float(np.var(lap[surround])) + eps
    # gradient orientation entropy (texture richness)
    ang = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)
    hist, _ = np.histogram(ang[core], bins=12, range=(0, 1), density=True)
    p = hist / (hist.sum() + eps)
    grad_entropy = float(-(p * np.log(p + eps)).sum())

    # --- JPEG blockiness: 8px boundary jumps vs in-block jumps -------------
    dx = np.abs(np.diff(gray_f, axis=1))
    at_boundary = dx[:, 7::8].mean() if dx.shape[1] > 8 else 0.0
    in_block = np.concatenate([dx[:, j::8].ravel() for j in (2, 4, 6)]).mean()
    blockiness = float(at_boundary / (in_block + eps))

    # --- colour ------------------------------------------------------------
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    in_mean = lab[core].mean(axis=0)
    ring_mean = lab[ring].mean(axis=0) if ring.any() else in_mean
    color_diff = float(np.linalg.norm(in_mean - ring_mean))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    chroma_std = float(lab[core][:, 1:].std())
    sat_mean = float(hsv[core][:, 1].mean())

    feats = {
        "hf_energy_ratio": high_r,
        "fft_mid_ratio": mid_r,
        "noise_std_interior": noise_in,
        "noise_ratio_in_out": noise_in / noise_out,
        "ela_ratio_in_out": ela_ratio,
        "boundary_grad_ratio": boundary_ratio,
        "blockiness_ratio": blockiness,
        "color_diff_ring": color_diff,
        "chroma_std_interior": chroma_std,
        "saturation_mean": sat_mean,
        "lap_ratio_in_out": lap_in / lap_out,
        "noise_lr_asym": float(noise_lr),
        "noise_tb_asym": float(noise_tb),
        "resample_peak": resample_peak,
        "grad_entropy": grad_entropy,
        "skin_hf_lower": skin_hf,
    }
    return {k: float(feats[k]) for k in FEATURE_NAMES}


def extract_features(img_bgr):
    """Detect face -> canonical crop -> features. Returns (feats, crop, found)."""
    face = detect_face(img_bgr)
    crop, box_in_crop = canonical_crop(img_bgr, face)
    return features_from_crop(crop, box_in_crop), crop, face is not None
