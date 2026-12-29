"""
Production training pipeline: EfficientNet / ViT on FaceForensics++ or
Celeb-DF, with identity-disjoint splits and conformal calibration.

Expected data layout (frames extracted with extract_frames.py logic in
prepare_data(), or your own frame dumps - anything matching this works):

  <root>/train/real/*.jpg   <root>/train/fake/*.jpg
  <root>/val/real/*.jpg     <root>/val/fake/*.jpg
  <root>/cal/real/*.jpg     <root>/cal/fake/*.jpg     (conformal calibration)
  <root>/test/real/*.jpg    <root>/test/fake/*.jpg

CRITICAL anti-leakage rule: frames from one source video/identity must not
straddle splits. `prepare_data` enforces this by splitting on the video/
identity token in each filename (e.g. FaceForensics++ frame
`000_003.jpg` from video `000` stays in one split). If you prepare data
yourself, keep the same discipline - frame-level random splits inflate AUC
by memorising identities, the classic pitfall in this literature.

Pipeline: train (with corruption augmentation) -> select best epoch by
validation AUC -> calibrate probabilities' uncertainty with Mondrian split
conformal on the cal split -> report test AUC/ECE/coverage/set-size/review
rate. The conformal thresholds are saved next to the checkpoint so that
inference refuses to output a bare verdict without a prediction set.

Requires PyTorch:  pip install -r requirements-deep.txt
Only then run:
  python -m src.train_deep --root data/ffpp_frames --backbone efficientnet_b0 --epochs 12
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def group_of(filename):
    """Identity/video token for leakage-safe grouping."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    m = re.match(r"([A-Za-z0-9]+)", stem)
    return m.group(1) if m else stem


def prepare_data(src_root, dst_root, val_frac=0.15, cal_frac=0.15, seed=0):
    """Split an unlabelled-by-split pool {real/,fake/} by identity group."""
    import random
    rng = random.Random(seed)
    for label in ("real", "fake"):
        files = sorted(os.listdir(os.path.join(src_root, label)))
        groups = {}
        for f in files:
            groups.setdefault(group_of(f), []).append(f)
        gids = list(groups); rng.shuffle(gids)
        n_val = int(len(gids) * val_frac); n_cal = int(len(gids) * cal_frac)
        assignment = {}
        for i, g in enumerate(gids):
            assignment[g] = "val" if i < n_val else ("cal" if i < n_val + n_cal else "train")
        for g, fs in groups.items():
            out = os.path.join(dst_root, assignment[g], label)
            os.makedirs(out, exist_ok=True)
            for f in fs:
                src = os.path.join(src_root, label, f)
                dst = os.path.join(out, f)
                if not os.path.exists(dst):
                    os.link(src, dst) if _same_fs(src, dst) else _copy(src, dst)
    print(f"prepared identity-disjoint splits under {dst_root}")


def _same_fs(a, b):
    try:
        os.link(a, b + ".tmp"); os.remove(b + ".tmp"); return True
    except OSError:
        return False


def _copy(a, b):
    import shutil; shutil.copy2(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with train/val/cal/test splits")
    ap.add_argument("--backbone", default="efficientnet_b0",
                    choices=["efficientnet_b0", "efficientnet_b4", "vit_b16"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--alpha", type=float, default=0.10, help="conformal miscoverage rate")
    ap.add_argument("--out", default="models/deep")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import numpy as np

    try:
        import torch
        from torch.utils.data import DataLoader
        from torchvision.datasets import ImageFolder
        import model_deep
    except ImportError as e:
        raise SystemExit(
            "PyTorch is not installed in this environment.\n"
            "Install the deep-learning stack (CPU or GPU):\n"
            "    pip install -r requirements-deep.txt\n"
            f"(import error: {e})")

    from conformal import MondrianConformal, evaluate_sets, expected_calibration_error
    from sklearn.metrics import roc_auc_score
    import torch.nn as nn

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} backbone={args.backbone}")

    def loader(split, train=False):
        ds = ImageFolder(os.path.join(args.root, split),
                         transform=model_deep.get_transforms(train=train))
        # ImageFolder sorts classes alphabetically: fake=0, real=1 -> flip mapping
        return DataLoader(ds, batch_size=args.batch_size, shuffle=train,
                          num_workers=2, pin_memory=(device == "cuda")), ds

    # NOTE on label order: ImageFolder gives fake=0 / real=1, while our
    # conformal module uses REAL=0 / FAKE=1. We therefore train with a head
    # whose index 1 = fake by remapping labels (1-y) in the loop below, and
    # read p_fake straight from class 1. Keep this mapping in ONE place.
    train_dl, _ = loader("train", train=True)
    val_dl, _ = loader("val")
    cal_dl, _ = loader("cal")
    test_dl, _ = loader("test")

    model, target_layer, kind = model_deep.build_model(args.backbone)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    flip = lambda y: 1 - y  # ImageFolder fake=0 -> our FAKE=1

    def predict_probs(dl):
        model.eval(); probs, ys = [], []
        with torch.no_grad():
            for x, y in dl:
                p = torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu().numpy()
                probs.append(p); ys.append(flip(y).numpy())
        return np.concatenate(probs), np.concatenate(ys)

    best_auc, best_state = -1.0, None
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), flip(y.to(device))
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward(); opt.step()
        sched.step()
        p_val, y_val = predict_probs(val_dl)
        auc = float(roc_auc_score(y_val, p_val))
        print(f"epoch {epoch+1}/{args.epochs}  val AUC={auc:.4f}")
        if auc > best_auc:
            best_auc, best_state = auc, {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"state_dict": best_state, "backbone": args.backbone,
                "kind": kind, "val_auc": best_auc},
               os.path.join(args.out, "checkpoint.pt"))

    # ---- conformal calibration on held-out cal split, then test -----------
    p_cal, y_cal = predict_probs(cal_dl)
    conf = MondrianConformal(alpha=args.alpha).fit(
        np.column_stack([1 - p_cal, p_cal]), y_cal)
    p_te, y_te = predict_probs(test_dl)
    sets = conf.predict_sets(np.column_stack([1 - p_te, p_te]))
    diag = evaluate_sets(sets, y_te)
    metrics = {
        "backbone": args.backbone, "best_val_auc": best_auc,
        "test_auc": float(roc_auc_score(y_te, p_te)),
        "test_ece": float(expected_calibration_error(p_te, y_te)),
        "conformal_alpha": args.alpha, "conformal_thresholds": conf.thresholds,
        "test_conformal": diag,
        "note": "Sets {REAL,FAKE} are routed to human review, not guessed.",
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open(os.path.join(args.out, "conformal.json"), "w") as fh:
        json.dump(conf.to_dict(), fh, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"saved -> {args.out}/{{checkpoint.pt, conformal.json, metrics.json}}")


if __name__ == "__main__":
    main()
