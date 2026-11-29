"""
Visualise the edge-conditioned SNR weighting used during fine-tuning.

This is a QUALITATIVE DIAGNOSTIC, NOT AN EVALUATION. It does not compute PSNR,
SSIM or mAP and must not be used to report results. It runs the model exactly
like scripts/retinexformer_infer.py (it imports that module's build_model and
enhance, so the checkpoint format, yml network_g/window_size handling, padding
and optional 8-way self-ensemble are identical) and lays out a grid of panels
for a handful of images so you can inspect where the training weights go.

IMPORTANT -- training-only signals:
    The edge score is computed from the PAIRED CLEAN TARGET, and the resulting
    "final weight map" depends on it when beta > 0. Both are TRAINING-TIME
    diagnostics only. They are NOT used at inference and the model never sees
    them. With --gt omitted, all GT-dependent panels are skipped and the weight
    map falls back to the plain input-SNR weights (beta has no effect then).

The zoom row uses a fixed centre crop covering the middle CROP_FRAC (50%) of
each dimension, cut at identical coordinates from Input / GT / Output.

Usage (Mac; exact example):
    python scripts/visualize_edge_snr.py --repo baselines/Retinexformer \
        --opt baselines/Retinexformer/Options/RetinexFormer_LOL_v1.yml \
        --weights runs/edge_snr/final.pth \
        --input data/LOLv1/Test/Low --gt data/LOLv1/Test/Normal \
        --output results/diagnostics/edge_snr --alpha 1.0 --beta 0.5 \
        --device cpu --limit 6

    # Without ground truth (unpaired data): GT panels are skipped automatically.
    python scripts/visualize_edge_snr.py --repo baselines/Retinexformer \
        --opt baselines/Retinexformer/Options/RetinexFormer_LOL_v1.yml \
        --weights runs/edge_snr/final.pth \
        --input data/unpaired/LIME --output results/diagnostics/edge_snr_lime
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import matplotlib
matplotlib.use("Agg")               # headless: no GUI, safe on the Mac / Kaggle
import matplotlib.pyplot as plt     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

# Same sys.path setup as retinexformer_infer.py / finetune.py: the model class
# lives in the cloned Retinexformer repo selected by --repo.
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--repo", default=str(ROOT / "baselines" / "Retinexformer"))
_repo = Path(_pre.parse_known_args()[0].repo).resolve()
sys.path.insert(0, str(_repo))

# Reuse the inference module verbatim: no model/architecture changes here.
from retinexformer_infer import build_model, enhance  # noqa: E402
from edge_snr_loss import edge_protected_weights, edge_score  # noqa: E402
from losses import snr_map, snr_weights  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CROP_FRAC = 0.5                     # middle 50% of height/width, same box for all panels


def to_tensor(rgb, device):
    """HxWx3 uint8 RGB -> 1x3xHxW float tensor in [0,1] on `device`."""
    return torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)


def crop_box(h, w):
    """Fixed centre crop: (top, left, crop_h, crop_w)."""
    ch, cw = max(1, int(round(h * CROP_FRAC))), max(1, int(round(w * CROP_FRAC)))
    return (h - ch) // 2, (w - cw) // 2, ch, cw


def slug(text):
    """Short filesystem-safe name from a panel label."""
    return "_".join("".join(c if c.isalnum() else "_" for c in text.lower()).split("_"))


def heatmap_uint8(arr, cmap="viridis"):
    """Scale a float map to its own [min,max] and colourise with OpenCV, for components/."""
    a = np.nan_to_num(np.asarray(arr, dtype=np.float32))
    lo, hi = float(a.min()), float(a.max())
    scaled = ((a - lo) / (hi - lo + 1e-8) * 255.0).clip(0, 255).astype(np.uint8)
    table = {"viridis": cv2.COLORMAP_VIRIDIS, "inferno": cv2.COLORMAP_INFERNO}
    return cv2.applyColorMap(scaled, table.get(cmap, cv2.COLORMAP_VIRIDIS))


def save_component(path, data, cmap):
    """Save one panel as its own PNG (RGB as-is, scalar maps colourised)."""
    if cmap is None:
        Image.fromarray(np.asarray(data, dtype=np.uint8)).save(path)
    else:
        cv2.imwrite(str(path), heatmap_uint8(data, cmap))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="baselines/Retinexformer", help="cloned Retinexformer repo")
    ap.add_argument("--opt", required=True, help="Retinexformer yml (network_g + val.window_size)")
    ap.add_argument("--weights", required=True, help="checkpoint with weights under 'params'")
    ap.add_argument("--input", required=True, help="folder of low-light images")
    ap.add_argument("--gt", default=None, help="optional folder of paired normal-light targets (training-only signals)")
    ap.add_argument("--output", required=True, help="folder for composite PNGs + components/ + summary.csv")
    ap.add_argument("--alpha", type=float, default=1.0, help="SNR weighting strength")
    ap.add_argument("--beta", type=float, default=0.5, help="reduce extra weight at clean-target edges; 0 = plain SNR")
    ap.add_argument("--device", default="cpu", help="cpu / mps / cuda (default cpu)")
    ap.add_argument("--limit", type=int, default=6, help="only the first N images (0 = all)")
    ap.add_argument("--self-ensemble", action="store_true", help="official 8-way geometric TTA, as in inference")
    args = ap.parse_args()

    if not 0.0 <= args.beta <= 1.0:
        raise ValueError("--beta must be in [0, 1]")

    device = torch.device(args.device)
    model, factor, n_params = build_model(args.opt, args.weights, device)

    out_dir = Path(args.output)
    comp_dir = out_dir / "components"
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in Path(args.input).iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if args.limit > 0:
        images = images[:args.limit]
    if not images:
        raise ValueError(f"No images found in {args.input}")

    # Match targets by exact filename first, then by stem (extension may differ).
    gt_files = {}
    if args.gt:
        for f in Path(args.gt).iterdir():
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                gt_files.setdefault(f.name, f)
                gt_files.setdefault(f.stem, f)

    print(f"{len(images)} images | device={device} | params={n_params / 1e6:.2f}M | "
          f"pad x{factor} | alpha={args.alpha:g} beta={args.beta:g} | "
          f"{'with GT' if args.gt else 'no GT'} | {'8-way TTA' if args.self_ensemble else 'single pass'}")

    fields = ["image", "has_gt", "w_mean", "w_min", "w_max",
              "edge_mean", "edge_min", "edge_max"]
    with (out_dir / "summary.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(fields)

        for path in images:
            low_rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
            with torch.inference_mode():
                out_rgb = enhance(model, low_rgb, device, factor, args.self_ensemble)
            h, w = low_rgb.shape[:2]

            gt_path = gt_files.get(path.name) or gt_files.get(path.stem)
            gt_rgb = np.asarray(Image.open(gt_path).convert("RGB"), dtype=np.uint8) if gt_path else None
            if gt_rgb is not None and gt_rgb.shape != low_rgb.shape:
                print(f"  {path.stem}: GT size {gt_rgb.shape} != input {low_rgb.shape}; skipping GT panels")
                gt_rgb = None
            has_gt = gt_rgb is not None

            low_t = to_tensor(low_rgb, device)
            snr_rank = snr_map(low_t, normalize="rank")[0, 0].detach().cpu().numpy()

            if has_gt:
                gt_t = to_tensor(gt_rgb, device)
                edge = edge_score(gt_t)[0, 0].detach().cpu().numpy()
                wmap = edge_protected_weights(low_t, gt_t, alpha=args.alpha,
                                              beta=args.beta)[0, 0].detach().cpu().numpy()
                err = np.abs(out_rgb.astype(np.float32) - gt_rgb.astype(np.float32)).mean(axis=2) / 255.0
            else:
                edge = None
                # No target -> no edge signal: exactly the plain input-SNR weights (beta ignored).
                wmap = snr_weights(low_t, alpha=args.alpha)[0, 0].detach().cpu().numpy()
                err = None

            # ---- panel list: (label, data, cmap) with cmap=None meaning RGB ----
            panels = [("Input", low_rgb, None)]
            if has_gt:
                panels.append(("Ground truth", gt_rgb, None))
            panels.append(("Enhanced output", out_rgb, None))
            if has_gt:
                panels.append(("|Error| (output vs GT)", err, "inferno"))
            panels.append(("SNR rank map (input)", snr_rank, "viridis"))
            if has_gt:
                panels.append(("Edge score from GT (training-only signal)", edge, "viridis"))
            panels.append(("Final weight map" if has_gt else
                           "Final weight map (plain SNR; no GT)", wmap, "viridis"))

            top, left, ch, cw = crop_box(h, w)
            zooms = [("Zoom: Input", low_rgb[top:top + ch, left:left + cw])]
            if has_gt:
                zooms.append(("Zoom: GT", gt_rgb[top:top + ch, left:left + cw]))
            zooms.append(("Zoom: Output", out_rgb[top:top + ch, left:left + cw]))

            # ---- composite grid ----
            n_cols = 3
            main_rows = math.ceil(len(panels) / n_cols)
            fig, axes = plt.subplots(main_rows + 1, n_cols, figsize=(4.0 * n_cols, 3.8 * (main_rows + 1)))
            flat = list(np.asarray(axes).reshape(-1))
            for ax in flat:
                ax.axis("off")

            for idx, (label, data, cmap) in enumerate(panels):
                ax = flat[idx]
                if cmap is None:
                    ax.imshow(data)
                    ax.set_title(label, fontsize=9)
                else:
                    hi = float(np.nanmax(data)) if np.nanmax(data) > 0 else 1e-6
                    ax.imshow(data, cmap=cmap, vmin=0.0, vmax=hi)
                    ax.set_title(f"{label}\n[{float(np.nanmin(data)):.3f}, {hi:.3f}]", fontsize=8)
                ax.axis("off")

            zrow = np.asarray(axes).reshape(main_rows + 1, n_cols)[main_rows]
            for j, (label, data) in enumerate(zooms):
                zrow[j].imshow(data)
                zrow[j].set_title(label, fontsize=9)
                zrow[j].axis("off")
            for idx in range(len(panels), main_rows * n_cols):
                flat[idx].set_visible(False)
            for j in range(len(zooms), n_cols):
                zrow[j].set_visible(False)

            title = (f"{path.stem} | edge-conditioned SNR diagnostic | "
                     f"alpha={args.alpha:g}, beta={args.beta:g}"
                     + (" | 8-way TTA" if args.self_ensemble else "")
                     + (" | with GT" if has_gt else " | no GT"))
            fig.suptitle(title, fontsize=11)
            fig.text(0.5, 0.01,
                     "Diagnostic only, not an evaluation. GT-derived edge / weight maps are "
                     "training-time signals and are not used at inference.",
                     ha="center", fontsize=8, color="gray")
            fig.tight_layout(rect=[0, 0.03, 1, 0.95])
            fig.savefig(out_dir / f"{path.stem}.png", dpi=130)
            plt.close(fig)

            # ---- individual component PNGs ----
            for idx, (label, data, cmap) in enumerate(panels):
                save_component(comp_dir / f"{path.stem}_{idx:02d}_{slug(label)}.png", data, cmap)
            for idx, (label, data) in enumerate(zooms):
                Image.fromarray(data).save(comp_dir / f"{path.stem}_zoom{idx}_{slug(label)}.png")

            # ---- per-image CSV summary row ----
            writer.writerow([
                path.stem, int(has_gt),
                f"{float(np.nanmean(wmap)):.6f}", f"{float(np.nanmin(wmap)):.6f}",
                f"{float(np.nanmax(wmap)):.6f}",
                "" if edge is None else f"{float(np.nanmean(edge)):.6f}",
                "" if edge is None else f"{float(np.nanmin(edge)):.6f}",
                "" if edge is None else f"{float(np.nanmax(edge)):.6f}",
            ])
            print(f"  {path.stem}: panels={len(panels)} zoom={ch}x{cw} has_gt={has_gt}")

            if device.type == "mps":
                torch.mps.empty_cache()
            elif device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"Saved composites to {out_dir} (components in {comp_dir}, stats in {out_dir / 'summary.csv'})")


if __name__ == "__main__":
    main()
