"""
Single-shot held-out test report, written BEFORE the test run (see TEST_PROTOCOL.md).

Usage:
    python scripts/edge_snr_test_report.py

Reads results/per_image*/<method>-<dataset>_<dataset>.csv for the frozen methods and datasets,
prints absolute means and the pre-registered contrasts with bootstrap CIs, and applies Holm
correction to the 5 secondary metrics of the single confirmatory contrast (E vs A).
"""

import csv
from pathlib import Path

from edge_snr_report import METRICS, load, paired

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DATASETS = ["LOLv2-syn-test", "LOLv1-test"]
METHODS = ["P", "A", "E", "A-20k", "E-20k"]
CONTRASTS = [("A", "P", "fine-tuning effect (descriptive)"),
             ("E", "A", "PRIMARY confirmatory: E vs A at 10k"),
             ("E-20k", "A-20k", "descriptive: E vs A at 20k")]


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out = [0.0] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        val = (len(pvals) - rank) * pvals[i]
        running = max(running, min(1.0, val))
        out[i] = running
    return out


def main():
    for ds in DATASETS:
        print(f"\n========== {ds} ==========")
        present = [m for m in METHODS
                   if (RES / "per_image" / f"{m}-{ds}_{ds}.csv").exists()]
        if not present:
            print("  (no test results yet)")
            continue
        print("method   " + " ".join(f"{n:>10s}" for n, _, _, _ in METRICS))
        for m in present:
            vals = {n: load(folder, m, ds, col) for n, folder, col, _ in METRICS}
            print(f"{m:8s} " + " ".join(f"{sum(v.values())/len(v):10.5f}" for v in vals.values()))

        primary_pvals = []
        for ref, new, question in CONTRASTS:
            print(f"\n--- {new} - {ref}: {question} ---")
            for name, folder, col, _ in METRICS:
                a, b = load(folder, ref, ds, col), load(folder, new, ds, col)
                if not a or not b:
                    continue
                s = paired(a, b)
                star = "*" if s["ci_lo"] > 0 or s["ci_hi"] < 0 else " "
                print(f"  {name:11s} {s['mean']:+9.5f} [{s['ci_lo']:+.5f},{s['ci_hi']:+.5f}]{star} "
                      f"median {s['median']:+9.5f} W/L {s['wins']}/{s['losses']} "
                      f"p_t={s['p_ttest']:.3g}")
                if (ref, new) == ("A", "E"):
                    primary_pvals.append(s["p_ttest"])
        if primary_pvals:
            adj = holm(primary_pvals)
            print("\n  Holm-adjusted p (E vs A, 5 metrics): " +
                  ", ".join(f"{n}={p:.3g}" for (n, _, _, _), p in zip(METRICS, adj)))
            print("  Superiority requires CI excluding 0 AND >50/100 (or >8/15) image wins "
                  "AND Holm p < 0.05; otherwise report 'no detectable difference'.")


if __name__ == "__main__":
    main()
