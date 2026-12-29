"""
Visual explanations for the deep model.

CNN backbone (EfficientNet): classic Grad-CAM - gradient of the FAKE logit
w.r.t. the last convolutional feature maps, global-average-pooled into
channel weights, weighted sum + ReLU, upsampled to image size. Regions that
light up are the facial areas whose features most increased the fake score
(blending seam, eye/mouth boundary, unnatural skin texture, ...).

ViT backbone: mean attention of the last block (CLS token -> patch tokens),
reshaped to the patch grid. Attention is a *view* of where the model looked,
not a faithful explanation by itself - we therefore also provide occlusion
sensitivity (model-agnostic, works for both backbones) and recommend
reporting agreement/disagreement between the three views in any write-up.

In the demo UI the lightweight model uses the same occlusion interface
(predictor.py), so the user-facing contract is identical whichever
backbone is underneath.
"""
import cv2
import numpy as np
import torch


class GradCAM:
    def __init__(self, model, target_layer, device="cpu"):
        self.model = model.to(device).eval()
        self.target_layer = target_layer
        self.device = device
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._fwd_hook)
        target_layer.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, module, inp, out):
        self.activations = out.detach()

    def _bwd_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, tensor, class_idx=1):
        """tensor: (1,C,H,W) normalised image. Returns heatmap (H,W) in [0,1]."""
        self.model.zero_grad(set_to_none=True)
        out = self.model(tensor.to(self.device))
        score = out[0, class_idx]
        score.backward()
        acts = self.activations[0]       # (K, h, w)
        grads = self.gradients[0]        # (K, h, w)
        weights = grads.mean(dim=(1, 2)) # (K,)
        cam = torch.relu((weights[:, None, None] * acts).sum(dim=0))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-9)
        return cam.cpu().numpy()


def vit_attention_map(model, tensor, device="cpu"):
    """Mean last-block CLS attention -> (14,14) patch grid for ViT-B/16@224."""
    model = model.to(device).eval()
    captured = {}

    # torchvision ViT uses nn.MultiheadAttention in encoder.layers[-1].self_attention
    attn_module = model.encoder.layers[-1].self_attention

    orig_forward = attn_module.forward

    def patched(*args, **kwargs):
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = False
        out, weights = orig_forward(*args, **kwargs)
        captured["attn"] = weights.detach()  # (1, heads, tokens, tokens)
        return out, weights

    attn_module.forward = patched
    try:
        with torch.no_grad():
            _ = model(tensor.to(device))
    finally:
        attn_module.forward = orig_forward
    attn = captured["attn"][0].mean(dim=0)  # (tokens, tokens)
    cls_attn = attn[0, 1:]                  # CLS -> patches
    grid = int(np.sqrt(cls_attn.shape[0]))
    m = cls_attn.reshape(grid, grid).cpu().numpy()
    return (m - m.min()) / (m.max() - m.min() + 1e-9)


def occlusion_sensitivity(model, tensor, class_idx=1, grid=7, fill="blur"):
    """Model-agnostic heatmap for ANY backbone (also used for ViT sanity)."""
    model = model.to(device := tensor.device).eval()
    base = float(torch.softmax(model(tensor.to(device)), dim=1)[0, class_idx])
    _, _, h, w = tensor.shape
    ph, pw = h // grid, w // grid
    score = np.zeros((grid, grid), dtype=np.float32)
    with torch.no_grad():
        for i in range(grid):
            for j in range(grid):
                occ = tensor.clone()
                # blur-fill: local average approximates 'removing' the patch
                patch = occ[:, :, i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
                occ[:, :, i * ph:(i + 1) * ph, j * pw:(j + 1) * pw] = patch.mean(dim=(2, 3), keepdim=True)
                p = float(torch.softmax(model(occ.to(device)), dim=1)[0, class_idx])
                score[i, j] = base - p
    lo, hi = float(score.min()), float(score.max())
    return (score - lo) / (hi - lo + 1e-9) if hi > lo else np.zeros_like(score)


def overlay_heatmap(img_bgr, heat01, alpha=0.45):
    """Blend a [0,1] heatmap (any resolution) onto a BGR image."""
    h, w = img_bgr.shape[:2]
    heat = cv2.resize(np.clip(heat01, 0, 1).astype(np.float32), (w, h),
                      interpolation=cv2.INTER_CUBIC)
    colored = cv2.applyColorMap(np.uint8(heat * 255), cv2.COLORMAP_JET)
    return cv2.addWeighted(img_bgr, 1 - alpha, colored, alpha, 0)
