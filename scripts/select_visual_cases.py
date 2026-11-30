"""
Pick illustrative images for the qualitative diagnostic grid with fixed, pre-registered rules.

This is a *selection of examples for illustration*, not evidence: the quantitative claims come
from the paired per-image statistics in results/edge_snr/VALIDATION.md. Selecting the most
extreme cases and then judging them visually would otherwise invite cherry-picking, so the rules
and the chosen filenames are written to disk before any images are inspected.

Usage:
    python scripts/select_visual_cases.py --dataset LOLv2-syn-val

Writes results/edge_snr/visual_cases.json: {category: [image names]}.
"""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

CATEGORIES = [
    # (name, folder, column, reference, method, want_improvement, k)
    ("edge_best_C_over_B", "per_image_edge", "edge_error", "B", "C", True, 3),
    ("edge_worst_D_over_B", "per_image_edge", "edge_error", "B", "D", False, 3),
    ("psnr_biggest_gain_E_over_A", "per_image", "psnr", "A", "E", True, 3),
    ("psnr_biggest_loss_E_over_A", "per_image", "psnr", "A", "E", False, 3),
]


def load(folder, method, dataset, col):
    path = RES / folder / f"{method}-{dataset}_{dataset}.csv"
    return {r["image"]: float(r[col]) for r in csv.DictReader(open(path))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="LOLv2-syn-val")
    ap.add_argument("--k", type=int, default=3, help="images per category")
    ap.add_argument("--out", default="results/edge_snr/visual_cases.json")
    args = ap.parse_args()

    chosen = {}
    for name, folder, col, ref, method, want_better, k in CATEGORIES:
        a = load(folder, ref, args.dataset, col)
        b = load(folder, method, args.dataset, col)
        keys = sorted(set(a) & set(b))
        diff = {key: b[key] - a[key] for key in keys}
        # edge_error is lower-better; psnr is higher-better.
        signed = {key: (-d if (col in ("edge_error", "lpips")) else d)
                  for key, d in diff.items()}
        ordered = sorted(keys, key=lambda key: signed[key], reverse=want_better)
        chosen[name] = ordered[:args.k]
        print(f"{name}: " + ", ".join(f"{key} ({diff[key]:+.5f})" for key in chosen[name]))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(chosen, indent=2) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
