"""
Paired comparison of edge-conditioned SNR variants on the external validation set.

Reads per-image CSVs produced by evaluate.py / eval_dark_regions.py / eval_edge_error.py and
reports mean/median differences, wins/ties/losses and paired tests against a reference variant.

Usage:
    python scripts/snr_loss_compare.py --dataset LOLv2-syn-val \
        --methods A B C D E --reference A

Outputs: results/edge_snr_validation_summary.csv (one row per method vs reference, per metric).
"""

import argparse
import csv
import itertools
from pathlib import Path

from scipy.stats import binomtest, ttest_rel

R = Path(__file__).resolve().parent.parent / "results"


def load(folder, method, dataset, col):
    p = R / folder / f"{method}-{dataset}_{dataset}.csv"
    if not p.exists():
        return {}
    return {r["image"]: float(r[col]) for r in csv.DictReader(open(p))}


def compare(a, b):
    """b minus a on their common images."""
    common = sorted(set(a) & set(b))
    if not common:
        return None
    d = [b[i] - a[i] for i in common]
    wins = sum(1 for x in d if x > 0)
    losses = sum(1 for x in d if x < 0)
    ties = len(d) - wins - losses
    return {
        "n": len(d),
        "mean_diff": sum(d) / len(d),
        "median_diff": sorted(d)[len(d) // 2],
        "wins": wins, "losses": losses, "ties": ties,
        "p_sign": binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue
        if wins + losses else 1.0,
        "p_ttest": ttest_rel([b[i] for i in common], [a[i] for i in common]).pvalue,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="LOLv2-syn-val")
    ap.add_argument("--methods", nargs="+", default=list("ABCDE"))
    ap.add_argument("--reference", default="A")
    args = ap.parse_args()

    metrics = {
        "psnr": ("per_image", "psnr"),
        "ssim": ("per_image", "ssim"),
        "lpips": ("per_image", "lpips"),
        "dark_psnr": ("per_image_dark", "dark_psnr"),
        "edge_error": ("per_image_edge", "edge_error"),
    }
    rows = []
    for method in args.methods:
        for metric, (folder, col) in metrics.items():
            ref = load(folder, args.reference, args.dataset, col)
            new = load(folder, method, args.dataset, col)
            if not ref or not new:
                continue
            res = compare(ref, new)
            if res is None:
                continue
            rows.append({"method": method, "reference": args.reference, "metric": metric,
                         **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()}})
            if method != args.reference:
                print(f"{method} vs {args.reference} | {metric:10s} | "
                      f"mean {res['mean_diff']:+.5f} median {res['median_diff']:+.5f} | "
                      f"W/T/L {res['wins']}/{res['ties']}/{res['losses']} | "
                      f"p_sign={res['p_sign']:.4g} p_t={res['p_ttest']:.4g}")
    out = R / "edge_snr_validation_summary.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["method"])
        w.writeheader(); w.writerows(rows)
    print("summary ->", out)


if __name__ == "__main__":
    main()
