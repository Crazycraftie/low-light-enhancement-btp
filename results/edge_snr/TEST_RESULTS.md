# Held-out test results — single frozen evaluation

Executed once under `TEST_PROTOCOL.md` (HEAD `e7df144`). Reproduce the tables with:

```
python scripts/edge_snr_test_report.py
```

## Absolute results

### LOLv2-syn-test (100 pairs, primary)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | dark PSNR ↑ | dark SSIM ↑ | edge error ↓ |
|---|---|---|---|---|---|---|
| P (no fine-tuning) | 16.1900 | 0.7649 | 0.2516 | 20.1517 | 0.7075 | 0.02147 |
| A (10k L1) | 16.6090 | 0.7717 | 0.2455 | 20.3506 | 0.7155 | 0.02162 |
| E (10k proposed) | 16.6255 | 0.7721 | 0.2452 | 20.3413 | 0.7144 | 0.02157 |
| A-20k | **16.6647** | **0.7741** | **0.2431** | 20.2840 | **0.7146** | **0.02148** |
| E-20k | 16.6594 | 0.7741 | 0.2437 | 20.2898 | 0.7139 | 0.02148 |

### LOLv1-test (15 pairs, secondary)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | dark PSNR ↑ | dark SSIM ↑ | edge error ↓ |
|---|---|---|---|---|---|---|
| **P (no fine-tuning)** | **25.1532** | **0.8434** | 0.1314 | **25.3051** | **0.7791** | 0.01168 |
| A (10k L1) | 24.3120 | 0.8421 | 0.1316 | 24.8947 | 0.7769 | 0.01166 |
| E (10k proposed) | 24.3175 | 0.8423 | **0.1311** | 24.9074 | 0.7771 | **0.01161** |
| A-20k | 24.4248 | 0.8425 | 0.1321 | 24.9641 | 0.7783 | 0.01170 |
| E-20k | 24.4223 | 0.8426 | 0.1316 | 24.9707 | 0.7784 | 0.01164 |

P's 25.1532 dB on LOLv1-test exactly matches the released Retinexformer number already in the
project — an independent consistency check of the inference pipeline.

## Pre-registered decision rule applied

Superiority requires: bootstrap CI of the mean difference excludes 0 **and** >50/100 (or >8/15)
images favour the same method **and** Holm p < 0.05 over six metrics. Otherwise: *no detectable
difference*.

### Primary confirmatory contrast: E − A at 10k

| Dataset | PSNR | SSIM | LPIPS | dark PSNR | dark SSIM | edge error |
|---|---|---|---|---|---|---|
| LOLv2-syn-test | +0.0165 [+0.004,+0.031], W/L 46/54, p_H=0.086 | +0.00035, p_H=0.44 | −0.00022, p_H=0.44 | −0.0093, p_H=0.16 | −0.00110, p_H=1.4e-8 (**E worse**) | −0.00005, p_H=0.12 |
| LOLv1-test | +0.0055 [−0.009,+0.020], p_H=0.49 | +0.00018, p_H=0.35 | −0.00041, p_H=0.49 | +0.0127, p_H=0.13 | +0.00024, p_H=0.40 | −0.00005, p_H=1.9e-4 (**E better**) |

**PSNR decision:** *no detectable difference* on both test sets. On syn-test the CI excludes zero
but E wins only 46/100 images and Holm p = 0.086; on LOLv1-test the CI includes zero.

**Other decisions (all pre-registered metrics):**
- **Sobel edge error on LOLv1-test: E better on 15/15 images**, CI [−0.00006, −0.00003],
  Holm p = 1.9e-4 → the only metric that satisfies the full rule. Small in absolute terms
  (0.01166 → 0.01161, −0.4% relative) and on only 15 images; it is our own diagnostic, not a
  standard benchmark.
- Dark SSIM on LOLv2-syn-test: E **worse** on 79/100 images, Holm p = 1.4e-8 → a significant
  regression in the dark-region structural metric, consistent with the validation result.
- Everything else: no detectable difference.

### Descriptive context (not confirmatory)

- Fine-tuning effect A − P: **+0.419 dB** on syn-test (71/100 better), but **−0.841 dB** on
  LOLv1-test (11/15 worse). Fine-tuning adapts to the target domain at a measurable cost on the
  source domain. This is much larger than any loss-variant difference.
- 20k: E-20k − A-20k = −0.0053 dB on syn-test, −0.0024 dB on LOLv1-test — both CIs include zero.
  No PSNR advantage for the proposed loss at the longer budget, matching validation.

## Honest conclusion

The held-out evaluation **does not confirm a PSNR advantage** for edge-protected SNR weighting.
The only pre-registered result that survives correction is a small, consistent reduction in our
Sobel gradient-error diagnostic on the 15-image LOLv1 test set; on the 100-image syn test the
same direction is present but does not meet the rule. Dark-region structure is significantly
worse on syn-test. The practical recommendation is to keep the released Retinexformer checkpoint
for in-domain LOL-v1 use, and treat the loss variants as a marginal domain-adaptation choice with
no demonstrated PSNR benefit.
