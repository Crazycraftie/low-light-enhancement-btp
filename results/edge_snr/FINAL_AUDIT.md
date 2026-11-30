# Final statistics audit (no new experiments)

Reproduced by `python scripts/audit_final_numbers.py`; raw output in `results/edge_snr/final_audit.json`.
All paired joins use exact image filenames and assert identical ID sets. The confidence interval is the
project's bootstrap over paired per-image differences (10,000 resamples, seed 42,
`scripts/edge_snr_report.py::paired`); Holm correction follows `scripts/edge_snr_test_report.py::holm`
over the **six** pre-registered metrics of the 10k E−A contrast.

## 1. Primary 10k E − A (held-out)

| Dataset | n | A PSNR | E PSNR | E−A mean | median | max | 95% CI | E wins | Holm p (PSNR) | Rule |
|---|---|---|---|---|---|---|---|---|---|---|
| LOL-v2-syn Test | 100 | 16.608965 | 16.625493 | +0.016528 | **−0.001562** | **+0.425775** | [+0.00435,+0.03112] | 46/100 | **0.0861** | fails |
| LOL-v1 Test | 15 | 24.311991 | 24.317484 | +0.005493 | +0.00078 | +0.0515 | [−0.00949,+0.01995] | 9/15 | **0.494** | fails |

**Reconciliation of the median/max discrepancy.** The project update's "median ≈ −0.0001 dB,
max ≈ +0.49 dB" are **validation-set** figures (LOL-v2-syn Train, 100 images: median −0.00011,
max +0.4878). The held-out **test-set** figures are median −0.00156 and max +0.4258. Both are
reported; neither is used to select a method or checkpoint.

## 2. Secondary diagnostics

| Diagnostic | A | E | Paired result | Holm p (within 10k six-metric family) |
|---|---|---|---|---|
| LOL-v1 Test Sobel edge error (custom) | 0.011661 | 0.011614 | mean −0.000047; 95% CI [−0.00006,−0.00003]; E lower on **15/15** | **0.000186** |
| LOL-v2-syn Test dark SSIM | 0.715454 | 0.714357 | mean −0.001097; E worse on **79/100** | **1.35e−08** |
| LOL-v2-syn Test dark PSNR | 20.35057 | 20.34127 | mean −0.00930; CI [−0.01877,−0.00033]; E worse on 71/100 | 0.157 |

The edge-error metric is a custom Sobel diagnostic closely related to the optimised gradient term,
on only 15 images; it is not a standard perceptual benchmark.

## 3. 20k A/E durability (descriptive, not a pre-registered confirmatory family)

| Dataset | A PSNR | E PSNR | E−A | LPIPS A→E | dark SSIM A→E |
|---|---|---|---|---|---|
| LOL-v2-syn Test | 16.66467 | 16.65938 | −0.00528 (CI [−0.01343,+0.00200]) | 0.243099 → 0.243684, +0.00058, 78/100 worse, p_t=4.84e−08, Holm (6 descriptive)=2.9e−07 | −0.00064, 67/100 worse, Holm=0.0087 |
| LOL-v1 Test | 24.42477 | 24.42233 | −0.00244 (CI [−0.02329,+0.01734]) | 0.13205 → 0.13162, −0.00043 (not significant) | +0.00016 (not significant) |

**LPIPS discrepancy resolved.** The raw 20k syn-test LPIPS means are A=0.243099, E=0.243684:
E is significantly **worse** under an unadjusted paired test and under a Holm correction applied
to the six *descriptive* 20k metrics. The frozen confirmatory family covered only the 10k E−A
contrast, so this is reported as a descriptive durability finding, not omitted. Earlier prose
saying "everything else showed no detectable difference" was too broad and has been corrected.

## 4. Fine-tuning versus untouched checkpoint (descriptive)

| Dataset | P (no fine-tuning) | A (10k L1) | Change | W/L |
|---|---|---|---|---|
| LOL-v2-syn Test | 16.1900 | 16.6090 | +0.4190 | 71/29 |
| LOL-v1 Test | 25.1532 | 24.3120 | −0.8412 | 4/11 (11/15 worse) |

Same image IDs and metrics on both sides of each comparison. This is a dataset-dependent shift,
not evidence of a general adaptation method.

## 5. Conventions checked

- PSNR/SSIM higher is better; LPIPS and custom edge error lower is better; dark metrics restricted
  to the darkest 30% of the **input** by BT.601 luminance.
- Bootstrap CI is not a t interval; the method is stated wherever a CI appears.
- Small p-values are given in scientific notation; PSNR in tables is rounded to 4 decimals.
- Every custom metric (Sobel edge error, dark-region PSNR/SSIM) is labelled as a diagnostic.
