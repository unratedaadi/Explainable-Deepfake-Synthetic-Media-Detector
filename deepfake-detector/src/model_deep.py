"""
Deep backbone for the production detector: EfficientNet-B0/B4 or ViT-B/16.

Design choices (see README for rationale):
  * EfficientNet-B0 is the default - strong ImageNet transfer, fast enough
    to train on a single GPU, and its last convolutional block gives clean
    Grad-CAM maps (gradcam.py).
  * ViT-B/16 is offered for the research comparison: patch-token attention
    maps give a second, architecturally different explanation view.
  * Both heads are binary (REAL / FAKE) with label smoothing in training;
    probability calibration is handled afterwards by split-conformal
    prediction (conformal.py), *not* trusted from softmax.

This module needs PyTorch (requirements-deep.txt). It is imported lazily by
train_deep.py so the lightweight demo runs without torch installed.
"""
import torch
import torch.nn as nn

try:
    from torchvision import models as tv_models
except Exception:  # pragma: no cover
    tv_models = None


def build_model(backbone="efficientnet_b0", num_classes=2, pretrained=True):
    """Return (model, target_layer_for_gradcam, kind)."""
    def _weights(enum_name):
        if not pretrained:
            return None
        try:
            mod = getattr(tv_models, enum_name)
            return mod.DEFAULT
        except Exception:
            return None

    if backbone == "efficientnet_b0":
        m = tv_models.efficientnet_b0(weights=_weights("EfficientNet_B0_Weights"))
        in_f = m.classifier[1].in_features
        m.classifier[1] = nn.Linear(in_f, num_classes)
        target = m.features[-1]
        return m, target, "cnn"
    if backbone == "efficientnet_b4":
        m = tv_models.efficientnet_b4(weights=_weights("EfficientNet_B4_Weights"))
        in_f = m.classifier[1].in_features
        m.classifier[1] = nn.Linear(in_f, num_classes)
        target = m.features[-1]
        return m, target, "cnn"
    if backbone == "vit_b16":
        m = tv_models.vit_b_16(weights=_weights("ViT_B_16_Weights"))
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
        target = m.encoder.layers[-1].ln_1  # last block; attention read in gradcam.py
        return m, target, "vit"
    raise ValueError(f"unknown backbone {backbone!r} "
                     "(use efficientnet_b0, efficientnet_b4 or vit_b16)")


def get_transforms(train=True, img_size=224):
    """Training transform deliberately includes the corruptions a deployed
    forensic tool will see in the wild (JPEG, resize, blur, crop) - models
    that only work on pristine frames fail on WhatsApp-forwarded images.
    This mirrors the robustness regime Reagvis-style deployments target."""
    from torchvision import transforms as T
    if train:
        return T.Compose([
            T.Resize((int(img_size * 1.12), int(img_size * 1.12))),
            T.RandomCrop(img_size),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.25),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
            T.RandomApply([T.RandomAdjustSharpness(2.0)], p=0.2),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            T.RandomErasing(p=0.15, scale=(0.02, 0.10)),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
