# Durability check — 20k vs 10k

Reproduce with `python scripts/edge_snr_durability.py --dataset LOLv2-syn-val`.
Same 100 external-validation images, same metrics. A-20k and E-20k are **fresh runs** from the
verified `LOL_v1.pth` at 20k (not resumed), with the same schedule shape as the 10k runs.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | dark PSNR ↑ | edge error ↓ |
|---|---|---|---|---|---|
| A (10k) | 15.9108 | 0.7642 | 0.2394 | 18.8611 | 0.02222 |
| E (10k) | 15.9317 | 0.7651 | 0.2388 | 18.8519 | 0.02210 |
| A-20k | **16.0103** | 0.7677 | **0.2377** | 18.9650 | 0.02212 |
| E-20k | 16.0102 | **0.7679** | 0.2380 | **18.9778** | **0.02207** |

Paired results (bootstrap 95% CI of the mean difference; `*` = CI excludes zero):

| Contrast | PSNR | SSIM | LPIPS | dark PSNR | edge error |
|---|---|---|---|---|---|
| E−A (10k) | **+0.0209 [+0.005,+0.039]\*** | +0.00085\* | −0.00058\* | −0.0092 | **−0.00012\*** |
| E-20k − A-20k | −0.0001 [−0.016,+0.023] | +0.00021 | **+0.00030\*** | +0.0128 | **−0.00004\*** |
| A-20k − A | **+0.0994 [+0.016,+0.186]\*** | +0.00345\* | −0.00171\* | +0.1039 | −0.00011 |
| E-20k − E | **+0.0785 [+0.004,+0.153]\*** | +0.00281\* | −0.00083 | +0.1259 | −0.00003 |

Interaction (how much of the 10k loss advantage survives doubling the budget):

| Metric | gap at 10k | gap at 20k | change |
|---|---|---|---|
| PSNR | +0.02088 | −0.00010 | **−0.02098** |
| SSIM | +0.00085 | +0.00021 | −0.00064 |
| LPIPS | −0.00058 | +0.00030 | +0.00088 |
| dark PSNR | −0.00920 | +0.01284 | +0.02204 |
| edge error | −0.00012 | −0.00004 | +0.00008 |

## Interpretation

1. **The 10k PSNR advantage does not survive longer training.** At 20k A and E are essentially
   tied (16.0103 vs 16.0102 dB; mean pair difference −0.0001 dB, CI [−0.016, +0.023], 42 wins /
   58 losses). The entire +0.0209 dB gap seen at 10k is a **training-budget effect**: A gains
   +0.0994 dB from 10k→20k while E gains +0.0785 dB. Claiming E is a better loss based on the
   10k result would be wrong.
2. **The gradient term's edge effect survives, but shrinks.** E-20k still beats A-20k on our
   Sobel edge-error diagnostic by −0.00004 (CI excludes zero), about one third of the 10k effect
   (−0.00012). The sign test is not significant (48/52), so the 20k edge result is weak.
3. **Perceptual metrics reverse.** At 10k E had better LPIPS than A; at 20k E is worse on 77/100
   images (+0.00030, CI excludes zero). SSIM still slightly favours E but without CI support.
4. **Dark-region result remains unstable.** At 10k E was worse than A by −0.0092 dB; at 20k it
   is better by +0.0128 dB, but that CI crosses zero. No dark-region claim is supportable.

## Consequence for the write-up

The honest headline is a **negative result with one small positive diagnostic**: under this
protocol, target-edge-conditioned SNR weighting gives no robust full-image quality gain over an
L1 control once both are trained to a comparable budget; adding the gradient term consistently
reduces the Sobel gradient-error diagnostic at 10k and weakly at 20k. Report the 10k gain as a
fixed-budget observation and the 20k result as the reason not to generalise it. Do not present E
as the recommended loss for deployment.

The zero-fine-tuning control P (official checkpoint before any of our training) has not yet been
evaluated — that row is still missing from these tables.
