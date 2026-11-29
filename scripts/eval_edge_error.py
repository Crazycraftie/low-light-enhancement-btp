"""
Per-image Sobel gradient error between enhanced predictions and clean targets.

Diagnostic metric for the edge-protection experiment. Uses the SAME normalised Sobel kernels and
grayscale-luminance convention as scripts/edge_snr_loss.py, so the logged training gradient term
and this evaluation metric are directly comparable.

Usage:
    python scripts/eval_edge_error.py --pred results/edge_snr/E/LOLv2-syn-val \
        --gt data/val_external/LOLv2_syn/Normal --method E --dataset LOLv2-syn-val
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from edge_snr_loss import gradient_loss  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-root", default="results")
    args = ap.parse_args()

    pred_dir, gt_dir = Path(args.pred), Path(args.gt)
    preds = {p.name: p for p in pred_dir.iterdir() if p.suffix.lower() in EXTS}
    gts = {p.name: p for p in gt_dir.iterdir() if p.suffix.lower() in EXTS}
    names = sorted(set(preds) & set(gts))
    if not names:
        raise SystemExit("no matching prediction/target images")
    rows = []
    for n in names:
        p = torch.from_numpy(np.array(Image.open(preds[n]).convert("RGB"), copy=True)) \
            .permute(2, 0, 1).float().div(255).unsqueeze(0)
        g = torch.from_numpy(np.array(Image.open(gts[n]).convert("RGB"), copy=True)) \
            .permute(2, 0, 1).float().div(255).unsqueeze(0)
        rows.append({"image": Path(n).stem, "edge_error": round(float(gradient_loss(p, g)), 6)})
    out = Path(args.out_root) / "per_image_edge" / f"{args.method}_{args.dataset}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "edge_error"]); w.writeheader(); w.writerows(rows)
    mean = sum(r["edge_error"] for r in rows) / len(rows)
    print(f"{args.method} / {args.dataset}: mean edge error {mean:.6f} over {len(rows)} images")
    print("per-image ->", out)


if __name__ == "__main__":
    main()
