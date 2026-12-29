"""
Extract face crops from FaceForensics++ / Celeb-DF videos.

FaceForensics++ ships as videos (and Celeb-DF as videos): frame-level
training needs faces extracted first. This tool:
  * samples every Nth frame (default 10),
  * detects the face (features.detect_face) and saves the canonical crop,
  * names files  <video_stem>_<frame>.jpg  so train_deep.group_of() can
    keep every frame of one video/identity in a single split
    (the anti-leakage rule - see train_deep.py).

Usage:
  python src/extract_frames.py --videos path/to/original_sequences/youtube \
      --label real --out data/ffpp_pool/real
  python src/extract_frames.py --videos path/to/manipulated_sequences/Deepfakes \
      --label fake --out data/ffpp_pool/fake
  python -m src.train_deep --prepare-only ...   # see train_deep.prepare_data

For production quality, swap the Haar detector in features.py for a modern
face detector (RetinaFace / MediaPipe Face Detection) - the interface
(detect_face -> (x,y,w,h)) is intentionally tiny.
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import canonical_crop, detect_face  # noqa: E402


def extract_video(path, out_dir, stride=10, max_frames=None):
    stem = os.path.splitext(os.path.basename(path))[0]
    cap = cv2.VideoCapture(path)
    n_saved, idx = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            face = detect_face(frame)
            if face is not None:
                crop, _ = canonical_crop(frame, face)
                cv2.imwrite(os.path.join(out_dir, f"{stem}_{idx:06d}.jpg"), crop,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                n_saved += 1
                if max_frames and n_saved >= max_frames:
                    break
        idx += 1
    cap.release()
    return n_saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="folder of .mp4 videos")
    ap.add_argument("--label", required=True, choices=["real", "fake"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=None,
                    help="cap crops per video (controls class/identity balance)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    total = 0
    for f in sorted(os.listdir(args.videos)):
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            n = extract_video(os.path.join(args.videos, f), args.out,
                              stride=args.stride, max_frames=args.max_frames)
            total += n
            print(f"{f}: {n} face crops")
    print(f"label={args.label} total={total} -> {args.out}")


if __name__ == "__main__":
    main()
