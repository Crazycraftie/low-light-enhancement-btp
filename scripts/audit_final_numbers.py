"""
Final statistics audit for the held-out edge-SNR study.

Nothing here runs inference. It recomputes every paired statistic from the committed per-image
CSVs using the SAME bootstrap helper as scripts/edge_snr_report.py and the SAME Holm routine as
scripts/edge_snr_test_report.py, then writes results/edge_snr/final_audit.json.

Usage:
    python scripts/audit_final_numbers.py
"""

import csv
import json
from pathlib import Path

from edge_snr_report import METRICS, load, paired
from edge_snr_test_report import holm

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "results" / "edge_snr" / "final_audit.json"

TEST = ["LOLv2-syn-test", "LOLv1-test"]
VAL = "LOLv2-syn-val"


def stats(ref, new, ds, metric, folder, col):
    a, b = load(folder, ref, ds, col), load(folder, new, ds, col)
    keys = sorted(set(a) & set(b))
    assert set(a) == set(b), f"image-id mismatch: {ref} vs {new} on {ds} ({folder})"
    s = paired(a, b)
    return {
        "dataset": ds, "metric": metric, "contrast": f"{new}-{ref}",
        "n": s["n"], "mean_ref": sum(a.values()) / len(a), "mean_new": sum(b.values()) / len(b),
        "mean_diff": s["mean"], "median_diff": s["median"],
        "min_diff": min(b[k] - a[k] for k in keys), "max_diff": max(b[k] - a[k] for k in keys),
        "ci95": [s["ci_lo"], s["ci_hi"]], "wins": s["wins"], "losses": s["losses"],
        "ties": s["ties"], "p_sign": s["p_sign"], "p_ttest": s["p_ttest"],
    }


def family(cases):
    """Holm over the six pre-registered metrics for one contrast."""
    p = [c["p_ttest"] for c in cases]
    adj = holm(p)
    for c, a in zip(cases, adj):
        c["p_holm"] = a
    return cases


def main():
    audit = {"primary": {}, "secondary": {}, "durability": {}, "domains": {}, "validation": {}}
    by_metric = {name: (folder, col) for name, folder, col, _ in METRICS}

    # 1-4. Primary 10k E vs A on both test sets, Holm over the six-metric family.
    for ds in TEST:
        cases = [stats("A", "E", ds, m, *by_metric[m]) for m, _, _, _ in METRICS]
        family(cases)
        audit["primary"][ds] = cases

    # 5-6. Secondary diagnostics.
    audit["secondary"]["edge_error_LOLv1_test"] = family(
        [stats("A", "E", "LOLv1-test", "edge_error", *by_metric["edge_error"])] )[0]
    audit["secondary"]["dark_ssim_syn_test"] = family(
        [stats("A", "E", "LOLv2-syn-test", "dark_ssim", *by_metric["dark_ssim"])] )[0]
    audit["secondary"]["dark_psnr_syn_test"] = stats(
        "A", "E", "LOLv2-syn-test", "dark_psnr", *by_metric["dark_psnr"])

    # 7. 20k A/E durability, including the LPIPS discrepancy. Holm family listed explicitly.
    for ds in TEST:
        cases = [stats("A-20k", "E-20k", ds, m, *by_metric[m]) for m, _, _, _ in METRICS]
        family(cases)
        audit["durability"][ds] = cases

    # 8. Fine-tuning shift P -> A (descriptive).
    for ds in TEST:
        audit["domains"][ds] = stats("P", "A", ds, "psnr", *by_metric["psnr"])

    # Reconciliation of validation median/max figures from the project update.
    v = stats("A", "E", VAL, "psnr", *by_metric["psnr"])
    audit["validation"]["E_minus_A_10k_psnr"] = v

    OUT.write_text(json.dumps(audit, indent=1) + "\n")

    def show(c):
        print(f"  {c['contrast']:12s} {c['metric']:11s} n={c['n']:3d} "
              f"mean {c['mean_diff']:+.5f} median {c['median_diff']:+.5f} "
              f"range [{c['min_diff']:+.4f},{c['max_diff']:+.4f}] "
              f"CI [{c['ci95'][0]:+.5f},{c['ci95'][1]:+.5f}] "
              f"W/L {c['wins']}/{c['losses']} p_t={c['p_ttest']:.3g} "
              + (f"p_H={c['p_holm']:.3g}" if "p_holm" in c else ""))

    for ds in TEST:
        print(f"\n=== PRIMARY 10k E-A, {ds} (Holm over 6 metrics) ===")
        for c in audit["primary"][ds]:
            show(c)
    print("\n=== SECONDARY ===")
    for k, c in audit["secondary"].items():
        print(k); show(c)
    for ds in TEST:
        print(f"\n=== DURABILITY 20k E-A, {ds} (Holm over 6 descriptive metrics) ===")
        for c in audit["durability"][ds]:
            show(c)
    print("\n=== FINE-TUNING SHIFT A-P ===")
    for ds, c in audit["domains"].items():
        print(ds, f"mean_ref={c['mean_ref']:.4f} mean_new={c['mean_new']:.4f} "
              f"diff={c['mean_diff']:+.4f} W/L={c['wins']}/{c['losses']}")
    print("\n=== VALIDATION RECONCILIATION ===")
    show(audit["validation"]["E_minus_A_10k_psnr"])
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
