"""
Fetch a subset of the REAL FaceForensics++ (c23) benchmark and extract
face-crop frames with identity-disjoint official splits.

Provenance (read this before redistributing anything):
  * Videos: HuggingFace mirror `gonnerthetooner/FaceForensics`
    (individual c23 .mp4 files under faceforensics_c23/FaceForensics++_C23/).
    The official distribution requires an access request/form
    (github.com/ondyari/FaceForensics) - for any publication-grade use,
    obtain the dataset through the official channel and re-run this
    script pointed at your local copy; only the download step changes.
  * Splits: the OFFICIAL pair lists (dataset/splits/{train,val,test}.json
    in ondyari/FaceForensics). Each entry is a [target, source] pair, and
    the three splits share ZERO identities (verified at runtime), so a
    model evaluated train->test here has never seen the test people.
  * Selection: the first N official pairs of each split (file order),
    per pair: original/<target>.mp4 plus the same <target>_<source>.mp4
    manipulation from each of Deepfakes / Face2Face / FaceSwap /
    NeuralTextures. c23 = H.264 CRF-23 compression (the "high quality"
    FF++ variant used by most benchmarks).
  * Frames: 5 evenly spaced frames per video, face-detected and saved
    as canonical 256x256 crops (features.canonical_crop).

Use: research only, cite Rössler et al., ICCV 2019 ("FaceForensics++:
Learning to Detect Manipulated Facial Images").

Videos are downloaded to a temp dir and deleted after frame extraction
by default (the frame crops + metadata.csv in --out are the artefact).
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import canonical_crop, detect_face  # noqa: E402

HF_REPO = "gonnerthetooner/FaceForensics"
HF_PREFIX = "faceforensics_c23/FaceForensics%2B%2B_C23"
SPLITS_URL = ("https://raw.githubusercontent.com/ondyari/FaceForensics/"
              "master/dataset/splits/{}.json")
METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def hf_url(cls, filename):
    return (f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"
            f"{HF_PREFIX}/{cls}/{filename}")


def download(url, dest, retries=3):
    if os.path.exists(dest) and os.path.getsize(dest) > 10_000:
        return os.path.getsize(dest)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ffpp-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest + ".part", "wb") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            os.replace(dest + ".part", dest)
            return os.path.getsize(dest)
        except Exception as e:  # noqa: BLE001 - retry then surface
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
            print(f"  retry {attempt+1} for {os.path.basename(dest)}: {e}")
    return 0


def extract_frames(video_path, out_path, fractions=(0.12, 0.29, 0.46, 0.63, 0.82)):
    """Save one face crop at each fraction (with neighbour fallback)."""
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        cap.release(); return False
    saved = False
    for k, frac in enumerate(fractions):
        base = int(frac * (n - 1))
        for off in (0, 5, -5, 15, -15, 30):
            idx = min(max(base + off, 0), n - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            face = detect_face(frame)
            if face is None:
                continue
            crop, _ = canonical_crop(frame, face)
            cv2.imwrite(out_path.replace("__fK__", f"__f{k}"), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved = True
            break
    cap.release()
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pairs", type=int, default=36)
    ap.add_argument("--val-pairs", type=int, default=14)
    ap.add_argument("--test-pairs", type=int, default=20)
    ap.add_argument("--out", default="data/ffpp_subset")
    ap.add_argument("--video-tmp", default="/tmp/ffpp_videos")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keep-videos", action="store_true")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out if os.path.isabs(args.out) else os.path.join(root, args.out)
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    os.makedirs(args.video_tmp, exist_ok=True)
    counts = {"train": args.train_pairs, "val": args.val_pairs, "test": args.test_pairs}

    # official splits + identity-disjointness assertion
    splits, seen_ids = {}, {}
    for name in counts:
        with urllib.request.urlopen(SPLITS_URL.format(name), timeout=60) as r:
            pairs = [tuple(p) for p in json.load(r)][:counts[name]]
        ids = {i for p in pairs for i in p}
        for other, oids in seen_ids.items():
            assert not (ids & oids), f"identity leakage {name} vs {other}"
        seen_ids[name] = ids
        splits[name] = pairs
        print(f"{name}: {len(pairs)} pairs, {len(ids)} identities")

    # build download task list
    tasks = []  # (split, label, method, target, source, filename)
    for split, pairs in splits.items():
        for pi, (target, source) in enumerate(pairs):
            tasks.append((split, 0, "original", target, "", f"{target}.mp4", pi))
            for m in METHODS:
                tasks.append((split, 1, m, target, source, f"{target}_{source}.mp4", pi))
    print(f"videos to fetch: {len(tasks)}")

    def dest_for(t):
        split, label, method, target, source, fn, pi = t
        return os.path.join(args.video_tmp, f"{split}_{method}_{fn}")

    # ---- parallel download --------------------------------------------------
    t0 = time.time(); total_bytes = 0; done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download, hf_url(t[2], t[5]), dest_for(t)): t for t in tasks}
        for fut in as_completed(futs):
            total_bytes += fut.result()
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  downloaded {done}/{len(tasks)} "
                      f"({total_bytes/1e6:.0f} MB, {time.time()-t0:.0f}s)")
    print(f"download complete: {total_bytes/1e6:.0f} MB in {time.time()-t0:.0f}s")

    # ---- extract frames -------------------------------------------------------
    rows = []
    for i, t in enumerate(tasks):
        split, label, method, target, source, fn, pi = t
        stem = f"{method}__{target}_{source}" if source else f"original__{target}"
        label_name = "fake" if label else "real"
        out_dir = os.path.join(out, "frames", split, label_name)
        os.makedirs(out_dir, exist_ok=True)
        template = os.path.join(out_dir, stem + "__fK__.jpg")
        ok = extract_frames(dest_for(t), template)
        if ok:
            for k in range(5):
                fpath = os.path.join(out_dir, f"{stem}__f{k}.jpg")
                if os.path.exists(fpath):
                    rows.append({
                        "file": f"frames/{split}/{label_name}/{stem}__f{k}.jpg",
                        "split": split, "label": label, "method": method,
                        "target": target, "source": source, "pair_index": pi,
                        "video": fn})
        else:
            print(f"  WARNING no face frame extracted: {t}")
        if not args.keep_videos:
            try: os.remove(dest_for(t))
            except OSError: pass
        if (i + 1) % 50 == 0:
            print(f"  extracted {i+1}/{len(tasks)} videos, {len(rows)} frames")

    with open(os.path.join(out, "metadata.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(out, "PROVENANCE.txt"), "w") as fh:
        fh.write(
            "FaceForensics++ (c23) subset — see src/fetch_ffpp_subset.py docstring.\n"
            f"Video mirror: https://huggingface.co/datasets/{HF_REPO}\n"
            "Splits: official ondyari/FaceForensics dataset/splits/*.json (identity-disjoint).\n"
            f"Pairs per split: {counts}; methods: original + {METHODS}; "
            "5 evenly spaced face-crop frames per video.\n"
            "Research use only. Cite: Rosessler et al., ICCV 2019.\n")
    from collections import Counter
    print("frames:", len(rows), dict(Counter((r['split'], r['label']) for r in rows)))
    print(f"saved -> {out} (metadata.csv, frames/, PROVENANCE.txt)")


if __name__ == "__main__":
    main()
