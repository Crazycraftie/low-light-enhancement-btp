"""
Validation report for the edge-protected SNR fine-tuning study.

Builds the tables used in results/edge_snr/VALIDATION.md from the per-image CSVs:
  * absolute means per variant
  * paired differences vs a reference, with a bootstrap 95% CI for the mean difference
  * the 2x2 factorial contrasts that isolate each loss component
  * convergence check from the validation curves in log.csv

Everything is computed from files on disk, so every number in the write-up is reproducible.

Usage:
    python scripts/edge_snr_report.py --dataset LOLv2-syn-val
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, ttest_rel

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

METRICS = [
    ("psnr", "per_image", "psnr", "higher"),
    ("ssim", "per_image", "ssim", "higher"),
    ("lpips", "per_image", "lpips", "lower"),
    ("dark_psnr", "per_image_dark", "dark_psnr", "higher"),
    ("dark_ssim", "per_image_dark", "dark_ssim", "higher"),
    ("edge_error", "per_image_edge", "edge_error", "lower"),
]

# Contrast pairs, chosen to answer one question each.
CONTRASTS = [
    ("A", "B", "SNR weighting replaces L1"),
    ("A", "C", "SNR weighting + gradient term"),
    ("A", "D", "edge-protected SNR weighting"),
    ("A", "E", "edge-protected SNR + gradient (full)"),
    ("B", "C", "gradient term alone, on top of SNR"),
    ("B", "D", "edge protection alone, on top of SNR"),
    ("D", "E", "gradient term on top of edge-protected SNR"),
    ("C", "E", "edge protection on top of SNR+gradient"),
]


def load(folder, method, dataset, col):
    path = RES / folder / f"{method}-{dataset}_{dataset}.csv"
    if not path.exists():
        return {}
    return {r["image"]: float(r[col]) for r in csv.DictReader(open(path))}


def paired(a, b, n_boot=10000, seed=42):
    """b - a on the shared images, with a bootstrap CI for the mean difference."""
    keys = sorted(set(a) & set(b))
    d = np.array([b[k] - a[k] for k in keys])
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    wins = int((d > 1e-9).sum())
    losses = int((d < -1e-9).sum())
    return {
        "n": len(d),
        "mean": float(d.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "median": float(np.median(d)),
        "wins": wins,
        "ties": len(d) - wins - losses,
        "losses": losses,
        "p_sign": float(binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else 1.0,
        "p_ttest": float(ttest_rel([b[k] for k in keys], [a[k] for k in keys]).pvalue),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="LOLv2-syn-val")
    ap.add_argument("--methods", nargs="+", default=list("ABCDE"))
    ap.add_argument("--outdir", default="results/edge_snr")
    args = ap.parse_args()

    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    # 1. Absolute per-variant means.
    abs_rows = []
    for m in args.methods:
        row = {"method": m}
        for name, folder, col, _ in METRICS:
            vals = load(folder, m, args.dataset, col)
            row[name] = round(float(np.mean(list(vals.values()))), 5) if vals else ""
        abs_rows.append(row)
    with open(outdir / "validation_absolute.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(abs_rows[0]))
        w.writeheader()
        w.writerows(abs_rows)

    # 2. Paired contrasts.
    pair_rows = []
    for ref, new, question in CONTRASTS:
        for name, folder, col, better in METRICS:
            a = load(folder, ref, args.dataset, col)
            b = load(folder, new, args.dataset, col)
            if not a or not b:
                continue
            s = paired(a, b)
            pair_rows.append({"contrast": f"{new}-{ref}", "question": question, "metric": name,
                              "better": better, **{k: (round(v, 6) if isinstance(v, float) else v)
                                                    for k, v in s.items()}})
    with open(outdir / "validation_contrasts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0]))
        w.writeheader()
        w.writerows(pair_rows)

    # 3. Validation curves (is the comparison at convergence?).
    curves = {}
    for m in args.methods:
        log = RES / "edge_snr" / "logs" / f"{m}_seed42" / "log.csv"
        if log.exists():
            rows = list(csv.DictReader(open(log)))
            curves[m] = [[int(r["iter"]), round(float(r["val_psnr"]), 4)]
                         for r in rows if r.get("val_psnr")]
    (outdir / "validation_curves.json").write_text(json.dumps(curves, indent=1) + "\n")

    # Console summary.
    print(f"dataset = {args.dataset}  n = {pair_rows[0]['n']} images\n")
    for ref, new, _ in CONTRASTS:
        print(f"--- {new} vs {ref} ---")
        for row in pair_rows:
            if row["contrast"] != f"{new}-{ref}":
                continue
            star = "*" if (row["ci_lo"] > 0 or row["ci_hi"] < 0) else " "
            print(f"  {row['metric']:11s} {row['mean']:+9.5f} "
                  f"[{row['ci_lo']:+.5f},{row['ci_hi']:+.5f}]{star} "
                  f"median {row['median']:+9.5f}  W/T/L {row['wins']}/{row['ties']}/{row['losses']}  "
                  f"p_sign={row['p_sign']:.3g}")
    print("\n('*' = bootstrap 95% CI of the mean difference excludes 0; uncorrected for multiplicity)")
    print("tables ->", outdir)


if __name__ == "__main__":
    main()
