# Edge-protected SNR fine-tuning — validation analysis

All numbers below come from the 100-image external validation set (LOL-v2-syn **Train**, audited
for overlap in `results/val_identity_audit.json`) and are reproducible with:

```
python scripts/edge_snr_report.py --dataset LOLv2-syn-val
```

Test sets were **not** touched for this analysis.

## 1. Absolute results

| Variant | loss | β | λ_grad | PSNR ↑ | SSIM ↑ | LPIPS ↓ | dark-30% PSNR ↑ | edge error ↓ |
|---|---|---|---|---|---|---|---|---|
| A | L1 | 0 | 0 | 15.9108 | 0.7642 | 0.2394 | **18.8611** | 0.02222 |
| B | SNR | 0 | 0 | 15.9217 | 0.7650 | **0.2387** | 18.8513 | 0.02220 |
| C | SNR + grad | 0 | 0.10 | 15.9241 | 0.7651 | 0.2387 | 18.8514 | 0.02212 |
| D | edge-SNR | 0.5 | 0 | 15.9252 | 0.7647 | 0.2390 | 18.8515 | 0.02221 |
| **E** | edge-SNR + grad | 0.5 | 0.10 | **15.9317** | **0.7651** | 0.2388 | 18.8519 | **0.02210** |

E is the validation-selected variant (best PSNR, tied-best SSIM, best edge error).

## 2. Paired differences (bootstrap 95% CI of the mean, 100 images, 10k resamples)

`*` means the CI excludes zero. These are **uncorrected** for testing 6 metrics × 8 contrasts.

| Contrast | Question | PSNR | SSIM | LPIPS | dark PSNR | edge error |
|---|---|---|---|---|---|---|
| B−A | SNR weighting | +0.0108 [−0.003,+0.028] | +0.00077* | −0.00064* | −0.0097 | −0.00003 |
| C−B | + gradient term | +0.0025 | +0.00016 | −0.00006 | +0.0001 | **−0.00008*** |
| D−B | + edge protection | +0.0035 | **−0.00029*** | **+0.00029*** | +0.0002 | +0.00001* |
| E−C | + edge protection on grad | **+0.0076*** | −0.00008 | +0.00012 | +0.0004 | −0.00001* |
| E−D | + gradient on edge-SNR | +0.0066 | +0.00036* | −0.00023* | +0.0004 | **−0.00010*** |
| E−A | full loss vs L1 control | **+0.0209*** | +0.00085* | −0.00058* | −0.0092 | **−0.00012*** |

Wins/ties/losses per image (E−A): PSNR 49/0/51, SSIM 58/0/42, LPIPS 45/0/55,
dark-PSNR 35/0/65, edge error 23/2/75.

## 3. Honest reading

1. **The gradient term is the component that actually protects edges.** C beats B on edge error
   on 85/100 images (−0.00008, 0.37% relative); E beats D on 89/100 (−0.00010, 0.45%). The sign
   tests are decisive (p < 1e-10) and the CIs exclude zero. This is the clearest effect in the study.
2. **Edge protection alone (D) is a mixed result.** It adds +0.0035 dB PSNR over B, but *worsens*
   SSIM on 71/100 images and LPIPS on 76/100 (both CIs exclude zero, in the bad direction), and
   does **not** improve edge error. Describing it as "structure preserving" would be wrong: in
   this implementation it buys a small PSNR gain at the cost of perceptual/structural similarity.
3. **E's overall PSNR gain is real but small and not broad.** +0.0209 dB (0.13% relative) with a
   95% CI [+0.005,+0.039], yet the median per-image difference is −0.0001 dB and wins are 49/51.
   The mean gain comes from a handful of images (largest +0.49 dB; only 12 images change by more
   than 0.1 dB). The sign test says no consistent per-image advantage (p=0.92).
4. **The dark-region hypothesis is not supported here.** Every variant is slightly *worse* than
   A on dark-30% PSNR (−0.0092 to −0.0097 dB) and dark SSIM; D's dark-PSNR drop is significant.
   This differs from the earlier LOL-v1 finding. Difference in setting: fine-tuning from an
   already-tuned checkpoint, different domain (LOL-v2-syn), dark mask taken from the input.
5. **The variants have not converged.** Validation PSNR rises monotonically to iteration 10,000
   for all five runs (e.g. A: 15.461 → 15.594 → 15.683 → 15.886 → 15.911). The slope near the
   end is ≈0.02 dB per 2,000 iterations — **the same size as E's entire advantage over A**. E
   leads at every one of the five validation checkpoints (stable ordering), but the absolute gap
   is of the same order as simply training A for ~2k more iterations. Any claim must be phrased as
   "better at a fixed 10k-iteration budget", not "a better loss function".

## 4. Consequences for the write-up

- Report E as the validation winner with the exact uncertainty above; avoid "state of the art",
  "significant improvement" or "novel loss" language.
- Report the gradient-term edge result as the positive finding and the dark-region regression as
  a negative finding. Report D's SSIM/LPIPS regression explicitly — omitting it would be selective.
- Do **not** yet interpret these numbers as held-out test performance. The single-shot test
  evaluation is reserved for after the protocol is frozen.
