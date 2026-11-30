# Frozen held-out test protocol

Frozen on branch `edge-protected-snr` at analysis HEAD `333a0d1` (validation and durability
complete); committed as part of `1bf36dc`. No test image had been evaluated before this file
was written.

## Motivation

Validation showed:
- fine-tuning from the official checkpoint gives **+0.4934 dB** on the same 100 images — this is
  the dominant effect;
- the loss variants differ by ≤0.021 dB at 10k and by ~0 at 20k;
- the only consistent component effect is a small reduction of our Sobel edge-error diagnostic
  from the gradient term at 10k.

The single test evaluation is therefore a **confirmatory check of a small/possibly null effect**,
not a search for the best method.

## Endpoints (fixed in advance)

Datasets, untouched until now:
1. `LOLv2-syn-test` — 100 pairs, `data/LOLv2/Synthetic/Test/{Low,Normal}` (primary; audited to be
   distinct from the external validation subset).
2. `LOLv1-test` — 15 pairs, `data/LOLv1/Test/{input,target}` (secondary, small).

Methods, fixed in advance: **P** (official checkpoint, no fine-tuning), **A** and **E** (10k),
**A-20k** and **E-20k** (fresh 20k). No other checkpoints, no TTA, no self-ensemble, no weight
averaging, no other datasets.

Metrics, fixed in advance: PSNR (primary), SSIM, LPIPS, dark-30% PSNR, Sobel edge error
(secondary, diagnostic). Same scripts and settings as validation.

## Decision rule (fixed in advance)

- Report means with paired bootstrap 95% CIs and per-image wins/ties/losses.
- A superiority claim requires the CI of the mean difference to exclude zero **and** a majority
  (>50 of 100, or >8 of 15) of images favouring the same method, after Holm correction over the
  6 metrics within each dataset (PSNR, SSIM, LPIPS, dark PSNR, dark SSIM, Sobel edge error).
- Otherwise the result is reported as **no detectable difference**; no subset, metric or method is
  selected after seeing test numbers.
- The 10k A-vs-E contrast is the single confirmatory test. The 20k contrast and P-vs-A are
  descriptive context, not additional confirmatory tests.

## Execution

In the notebook: `STAGE = 'test'`, `EVAL_TEST = True`, Save & Run All once. Download the state zip.
Analysis is produced by `scripts/edge_snr_test_report.py` (written before the run).

## Post-run note (transparency, no decision change)

The pre-written report script (`scripts/edge_snr_test_report.py`) uses **six** metrics; the
protocol draft said "five" by mistake. Re-running Holm with five does not change any decision:
primary PSNR E−A p_Holm = 0.069 (five) or 0.086 (six), both > 0.05; LOLv1-test edge error
p_Holm = 1.6e-4 (five) or 1.9e-4 (six), both < 0.05.
