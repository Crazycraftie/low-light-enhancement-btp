"""
Edge-conditioned SNR weighting and gradient preservation for Retinexformer fine-tuning.

This module ADDS to scripts/losses.py; it does not change the existing SNR loss.

Hypothesis being tested (no novelty claim):
    The existing SNR weight upweights pixels with a large local residual. Clean structural edges
    also produce a large residual, so the extra weight can land on detail worth keeping. This module
    reduces the extra SNR weight at edges that are confidently present in the PAIRED CLEAN TARGET,
    and optionally adds an L1 term on Sobel gradients of prediction vs target.

The target-derived edge map is a TRAINING-ONLY supervisory signal. It is never used by the model,
by validation, or at inference. At beta=0 the weighting is numerically identical to `snr_weights`
from scripts/losses.py; at lambda_grad=0 the gradient term is disabled.

All maps are detached. Only the prediction carries gradients in the gradient-preservation term.

Usage:
    from edge_snr_loss import total_loss, loss_components
    out = loss_components("edge_snr_grad", pred, gt, low,
                          alpha=1.0, beta=0.5, lambda_grad=0.05)
    loss = out["total"]           # backpropagate this
    # out also has 'recon', 'grad', 'w_mean', 'w_min', 'w_max', 'edge_mean' for logging
"""

import torch
import torch.nn.functional as F

from losses import l1_loss, snr_map, snr_weighted_l1, fft_loss  # noqa: E402

# Standard 3x3 Sobel kernels, divided by 8 so a fully lit ramp has unit-scale gradients.
_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
_SOBEL_Y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]) / 8.0

# A map whose dynamic range is below this is treated as flat/constant.
_FLAT_EPS = 1e-6


def sobel_grads(gray):
    """Sobel gradients of a single-channel tensor (B,1,H,W).

    Padding: explicit reflection padding by 1 pixel on each side, then a valid 3x3 convolution.
    The gradient kernels are divided by 8. Input and output dtype/device are preserved.
    """
    assert gray.dim() == 4 and gray.shape[1] == 1, f"expected (B,1,H,W), got {tuple(gray.shape)}"
    kx = _SOBEL_X.to(device=gray.device, dtype=gray.dtype).view(1, 1, 3, 3)
    ky = _SOBEL_Y.to(device=gray.device, dtype=gray.dtype).view(1, 1, 3, 3)
    padded = F.pad(gray, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(padded, kx, padding=0), F.conv2d(padded, ky, padding=0)


@torch.no_grad()
def tie_aware_rank(x):
    """Per-image tie-aware rank in [0,1]. Equal values receive equal rank (midrank).

    A constant/flat map returns all zeros, so it cannot create fake edge importance in flat regions.
    Ranking is computed independently for every image in the batch.
    """
    b = x.shape[0]
    flat = x.reshape(b, -1)
    out = torch.zeros_like(flat)
    n = flat.shape[1]
    for i in range(b):
        row = flat[i]
        if float((row.max() - row.min()).item()) <= _FLAT_EPS:
            continue                              # constant map -> zero everywhere
        s = torch.sort(row).values
        lo = torch.searchsorted(s, row, right=False).float()   # count strictly smaller
        hi = torch.searchsorted(s, row, right=True).float()    # count smaller or equal
        mid = (lo + hi - 1.0) * 0.5                            # midrank for ties
        if n > 1:
            out[i] = mid / (n - 1)
    return out.reshape_as(x).clamp(0.0, 1.0)


@torch.no_grad()
def edge_score(target):
    """Structural/edge score in [0,1] from the PAIRED CLEAN TARGET (training only).

    Grayscale luminance = mean of R,G,B (same convention as the existing SNR map).
    Edge magnitude = sqrt(gx^2 + gy^2) of normalised Sobel gradients on that grayscale image,
    then a per-image tie-aware rank. Constant maps produce zeros.
    """
    gray = target.mean(dim=1, keepdim=True)               # (B,1,H,W), [0,1]
    gx, gy = sobel_grads(gray)
    mag = torch.sqrt(gx * gx + gy * gy)
    return tie_aware_rank(mag)


@torch.no_grad()
def edge_protected_weights(low, target, alpha=1.0, beta=0.5):
    """Edge-conditioned SNR weights, mean-normalised per image to 1.

        w_raw = 1 + alpha * (1 - snr_rank) * (1 - beta * edge_rank)
        w     = w_raw / mean_spatial(w_raw)

    snr_rank comes from the UNCHANGED existing snr_map (rank normalised, no gradients).
    edge_rank is the tie-aware structural score from the clean target (no gradients).
    At beta=0 this equals losses.snr_weights(low, alpha) exactly.
    """
    snr_rank = snr_map(low, normalize="rank")             # (B,1,H,W), detached by decorator
    e = edge_score(target)                                # (B,1,H,W), detached
    w_raw = 1.0 + alpha * (1.0 - snr_rank) * (1.0 - beta * e)
    return w_raw / w_raw.mean(dim=(1, 2, 3), keepdim=True)


def gradient_loss(pred, target):
    """L1 on Sobel gradients of grayscale prediction vs grayscale clean target.

        L_grad = mean(|gx(pred)-gx(target)| + |gy(pred)-gy(target)|)

    Grayscale luminance for both terms (same convention as the weight maps). Gradients flow
    through `pred` only; `target` is a fixed reference.
    """
    gp_x, gp_y = sobel_grads(pred.mean(dim=1, keepdim=True))
    with torch.no_grad():
        gt_x, gt_y = sobel_grads(target.mean(dim=1, keepdim=True))
    return (gp_x - gt_x).abs().mean() + (gp_y - gt_y).abs().mean()


_VALID = {"l1", "snr", "fft", "snr_fft", "snr_grad", "edge_snr", "edge_snr_grad"}


def loss_components(name, pred, gt, low, alpha=1.0, beta=0.0, lambda_grad=0.0, fft_weight=0.05):
    """Return total loss plus separately logged components and weight-map statistics."""
    if name not in _VALID:
        raise ValueError(f"unknown loss {name}; choose from {sorted(_VALID)}")

    grad_term = torch.zeros((), device=pred.device, dtype=pred.dtype)
    stats = {"w_mean": 0.0, "w_min": 0.0, "w_max": 0.0, "edge_mean": 0.0}

    if name == "l1":
        recon = l1_loss(pred, gt)
    elif name == "snr":
        recon = snr_weighted_l1(pred, gt, low, alpha)
    elif name == "fft":
        recon = l1_loss(pred, gt) + fft_weight * fft_loss(pred, gt)
    elif name == "snr_fft":
        recon = snr_weighted_l1(pred, gt, low, alpha) + fft_weight * fft_loss(pred, gt)
    elif name in ("edge_snr", "edge_snr_grad"):
        w = edge_protected_weights(low, gt, alpha=alpha, beta=beta)
        recon = (w * (pred - gt).abs()).mean()
        stats.update({
            "w_mean": float(w.mean().item()),
            "w_min": float(w.min().item()),
            "w_max": float(w.max().item()),
            "edge_mean": float(edge_score(gt).mean().item()),
        })
        if name == "edge_snr_grad":
            grad_term = gradient_loss(pred, gt)
    elif name == "snr_grad":
        recon = snr_weighted_l1(pred, gt, low, alpha)
        grad_term = gradient_loss(pred, gt)

    total = recon + lambda_grad * grad_term
    return {"total": total, "recon": recon, "grad": grad_term, **stats}


def total_loss(name, pred, gt, low, alpha=1.0, beta=0.0, lambda_grad=0.0, fft_weight=0.05):
    """Convenience wrapper returning only the scalar to backpropagate."""
    return loss_components(name, pred, gt, low, alpha, beta, lambda_grad, fft_weight)["total"]


if __name__ == "__main__":
    # Small self-test; no GPU required.
    torch.manual_seed(0)
    low = torch.rand(2, 3, 64, 64) * 0.2
    gt = torch.rand(2, 3, 64, 64)
    pred = gt + 0.05 * torch.randn_like(gt)
    for n in sorted(_VALID):
        out = loss_components(n, pred, gt, low, beta=0.5, lambda_grad=0.05)
        print(f"{n:14s} total={float(out['total']):.5f} recon={float(out['recon']):.5f} "
              f"grad={float(out['grad']):.5f} wmean={out['w_mean']:.3f}")
