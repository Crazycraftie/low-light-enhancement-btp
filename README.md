# Noise-Aware Transformer-Based Low-Light Image Enhancement with Downstream Object Detection Evaluation

B.Tech Project — Dhirendra Pratap Singh (2301EE49), supervisor Dr. Rajib Kumar Jha, IIT Patna.

Reproduction of Retinexformer (ICCV 2023) and eight baselines under one evaluation protocol, a
noise-aware SNR-weighted loss with a controlled dark-region study, and a downstream object-detection
study on ExDark. Final deliverables: `report/report.pdf` and the deck
`presentation/presentation_final_v3.pptx` (editable) + `.pdf`; earlier deck versions are kept for reference.

## Main results

- Retinexformer (released) matches the paper: **25.15 dB** on LOL-v1 (paper 25.16), **25.67 dB** on LOL-v2-syn.
- Earlier exploratory SNR-weighted loss run (15 LOL-v1 test images): dark-region gain on **13/15** images,
  one-sided sign test **p=0.004**, 0.01–0.05 dB in the darkest 30%, global fidelity preserved. Small-sample
  result only; the larger extension below did not reproduce a general dark-region or PSNR gain.
- Official 8-way self-ensemble: **25.6693 → 25.8269 dB** on LOL-v2-syn (+0.1576 dB, **64/100** images,
  sign test **p=0.0066**, paired t-test p=0.0015).
- Protocol findings: GSAD's published numbers rely on a ground-truth brightness correction; **91/100**
  LOL-v2-real test images occur in LOL-v1 training; raw ExDark images detect best (mAP50 **0.662**).

Full numbers, tables and figures are in `results/`.

## Extension study (negative result)

A pre-registered extension investigates target-edge-conditioned SNR weighting and gradient preservation
under audited external validation, a 20k durability check and one held-out test evaluation. The 10k PSNR
advantage does not survive longer training or the held-out test: the primary contrast returns **no detectable
PSNR difference**. The only result passing the frozen rule is a small Sobel edge-error reduction on all
15 LOL-v1 test images; dark-region SSIM is significantly worse on 79/100 LOL-v2-syn test images. The dominant
effect is fine-tuning itself: **+0.4190 dB** on LOL-v2-syn test but **−0.8412 dB** on LOL-v1 test relative to
the untouched checkpoint. Full analysis: `results/edge_snr/VALIDATION.md`, `DURABILITY.md`, `TEST_PROTOCOL.md`
and `TEST_RESULTS.md`; the same findings are in Section VI of `report/main.tex`.

## Repository layout

```
scripts/       enhancement, losses, evaluation, tables, slides, plotting
notebooks/     GPU experiment notebooks (Retinexformer training, SNR-loss fine-tuning, GSAD, speed/detection)
results/       results.csv, dark_region.csv, detection.csv, per-image scores, figures, tables
report/        IEEE LaTeX source, PDF, bibliography, Overleaf copy
notes/         experiment log, findings, submission/plagiarism-AI check notes (not submitted)
presentation/  final deck v3 (pptx + pdf), speaker notes (viva_prep_v3.md), build assets
baselines/     cloned baseline code (gitignored)
data/          datasets (gitignored)
notes/         experiment log, findings, background
```

`scripts/check_numbers.py` verifies that every decimal number in the report, slides and this file is
traceable to `results/*.csv`. All reported numbers are reproducible from the scripts and CSVs in the repo.
