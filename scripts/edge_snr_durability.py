"""
Durability analysis: does the 10k advantage of E over A survive a 20k budget?

Adds the missing zero-fine-tuning control P (official LOL_v1.pth) and compares:
    A, B, C, D, E  (10k)
    A-20k, E-20k  (fresh 20k)
on the same 100 images, with paired bootstrap CIs.

Usage:
    python scripts/edge_snr_durability.py --dataset LOLv2-syn-val
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from edge_snr_report import METRICS, load, paired

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="LOLv2-syn-val")
    ap.add_argument("--outdir", default="results/edge_snr")
    args = ap.parse_args()
    outdir = ROOT / args.outdir

    methods = ["P", "A", "B", "C", "D", "E", "A-20k", "E-20k"]
    present = [m for m in methods
               if (RES / "per_image" / f"{m}-{args.dataset}_{args.dataset}.csv").exists()]
    print("methods found:", ", ".join(present), "\n")

    # Absolute table.
    rows = []
    for m in present:
        row = {"method": m}
        for name, folder, col, _ in METRICS:
            vals = load(folder, m, args.dataset, col)
            row[name] = round(float(np.mean(list(vals.values()))), 5) if vals else ""
        rows.append(row)
    with open(outdir / "durability_absolute.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f'{"method":8s} ' + " ".join(f"{n:>10s}" for n, _, _, _ in METRICS))
    for r in rows:
        print(f'{r["method"]:8s} ' + " ".join(f'{r[n]:>10}' for n, _, _, _ in METRICS))
    print()

    contrasts = [
        ("A", "P", "pretrained vs L1 fine-tune (10k)"),
        ("A", "E", "10k: full loss vs L1"),
        ("A-20k", "E-20k", "20k: full loss vs L1"),
        ("A", "A-20k", "effect of 2x budget on control"),
        ("E", "E-20k", "effect of 2x budget on full loss"),
    ]
    outrows = []
    print("contrast                        metric        mean [95% CI]                  median    W/T/L    p_sign")
    for ref, new, question in contrasts:
        if ref not in present or new not in present:
            continue
        for name, folder, col, _ in METRICS:
            a = load(folder, ref, args.dataset, col)
            b = load(folder, new, args.dataset, col)
            if not a or not b:
                continue
            s = paired(a, b)
            outrows.append({"contrast": f"{new}-{ref}", "question": question, "metric": name,
                            **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()}})
            star = "*" if s["ci_lo"] > 0 or s["ci_hi"] < 0 else " "
            print(f'{new+"-"+ref:10s} {name:11s} {s["mean"]:+9.5f} '
                  f'[{s["ci_lo"]:+.5f},{s["ci_hi"]:+.5f}]{star} {s["median"]:+9.5f} '
                  f' {s["wins"]}/{s["ties"]}/{s["losses"]}  {s["p_sign"]:.3g}')
        print()
    with open(outdir / "durability_contrasts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(outrows[0]))
        w.writeheader(); w.writerows(outrows)

    # Interaction: how much of the loss advantage is left at 20k?
    if {"A", "E", "A-20k", "E-20k"}.issubset(set(present)):
        for name, folder, col, _ in METRICS:
            v = {m: np.mean(list(load(folder, m, args.dataset, col).values())) for m in
                 ("A", "E", "A-20k", "E-20k")}
            g10, g20 = v["E"] - v["A"], v["E-20k"] - v["A-20k"]
            print(f'INTERACTION {name:11s}: gap10={g10:+.5f}  gap20={g20:+.5f}  '
                  f'change={g20-g10:+.5f}')

    print("\ntables ->", outdir)


if __name__ == "__main__":
    main()
