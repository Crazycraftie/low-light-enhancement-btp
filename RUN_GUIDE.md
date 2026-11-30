# Edge-conditioned SNR weighting — run guide

Experimental extension on branch `edge-protected-snr` (from `d45bdf9`). This is a hypothesis test,
not a novelty or publication claim. No model architecture change.

## What changed (new files only; existing scripts untouched except minimal trainer edits)

| File | Purpose |
|---|---|
| `scripts/edge_snr_loss.py` | target-edge-conditioned SNR weights + Sobel gradient loss; preserves existing `losses.py` |
| `scripts/finetune.py` (minimal edits) | adds `--beta`, `--lambda_grad`, `--val-data`; component columns in `log.csv`; `manifest.json`; resume-compat defaults |
| `scripts/snr_loss_smoke_test.py` | CPU unit/sanity checks |
| `scripts/audit_val_identity.py` | exact-hash + perceptual identity audit for the validation subset |
| `scripts/make_external_val.py` | builds the fixed validation folder from audited names |
| `scripts/eval_edge_error.py` | per-image Sobel gradient error |
| `scripts/visualize_edge_snr.py` | input/GT/output/error/SNR/edge/weight diagnostic grid |
| `scripts/audit_val_identity.py` output | `results/val_identity_audit.json`, `configs/edge_snr/val_syn_train_100.txt` |
| `configs/edge_snr/{A,B,C,D,E}_seed42.json` | five variants |
| `notebooks/edge_protected_snr_kaggle.ipynb` | staged Kaggle notebook |

Loss variants: `l1` (A), `snr` (B), `snr_grad` (C), `edge_snr` (D), `edge_snr_grad` (E).
Starting values: `beta=0.5`, `lambda_grad=0.05` — **pilot values only**, to be confirmed by the pilot stage.

## Validation protocol

- All 485 LOL-v1 Train pairs stay available for training (the official checkpoint already saw them, so no LOL-v1 holdout is used for checkpoint selection).
- Validation = 100 pairs from LOL-v2-syn Train, screened against LOL-v1 Train/Test and LOL-v2-syn Test by exact SHA1 and 64-bit average-hash Hamming distance ≤ 5. Audit result: 130 conflicts excluded, 770 clean candidates, 100 chosen. Names: `configs/edge_snr/val_syn_train_100.txt`; full report: `results/val_identity_audit.json`.
- LOL-v1 Test and LOL-v2-syn Test are untouched until the protocol is locked (`EVAL_TEST=False` by default).

## Local smoke test (Mac CPU, no training)

```bash
cd ~/Desktop/low-light-enhancement-btp
git checkout edge-protected-snr
source /opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh && conda activate llie
python scripts/snr_loss_smoke_test.py
python scripts/make_external_val.py --source data/LOLv2/Synthetic/Train \
  --names configs/edge_snr/val_syn_train_100.txt --out data/val_external/LOLv2_syn
```

Expected: 28 PASS lines, ending `ALL CHECKS PASSED`. No GPU needed. Do not train on the Mac.

## Kaggle run (stages; run one stage at a time by editing `STAGE` in cell 3)

Upload `notebooks/edge_protected_snr_kaggle.ipynb`; select a CUDA GPU and Internet ON; **Save & Run All**.
The notebook clones the `edge-protected-snr` branch, installs only missing packages, clones Retinexformer,
downloads LOL-v1/LOL-v2 and the official `LOL_v1.pth` (MD5 verified), and builds the external validation folder.

1. `STAGE='smoke'` — 100 iterations × A–E. Confirm every variant prints OK.
2. `STAGE='pilot'` — prints `recon`, `grad`, `grad/recon` per variant. Adjust `lambda_grad` so `lambda*grad` is ~1–10% of `recon` in `configs/edge_snr/*_seed42.json` if needed.
3. Confirm the config (seed 42, 10k iters, batch 8, crop 128, lr 2e-5, same checkpoint). Set `STAGE='full'` and **Save & Run All**. Five runs ≈ 3.9 GPU h at the historical 0.28 s/iter; measure actual time from `log.csv`.
4. `STAGE='eval'`, keep `EVAL_TEST=False`. Evaluate on the external validation subset with PSNR/SSIM/LPIPS, dark-30% PSNR, and edge error. Only after the method/config is frozen, set `EVAL_TEST=True` for the single held-out test evaluation.

The notebook saves `edge_snr_state.zip` in Output. If a session stops, attach it as input and re-run the same stage: finished runs are skipped, unfinished ones resume from `latest_state.pth`.

## Output locations

- Checkpoints/logs/config/manifest: `runs/edge_snr/{A,B,C,D,E}_seed42/`
  - `log.csv` (loss, l1, recon, grad, weight stats, val PSNR), `best.pth`, `final.pth`, `latest_state.pth`, `config.json`, `metrics.json`, `manifest.json`
- Enhanced validation images: `results/edge_snr/<dataset>/<variant>/`
- Metrics: `results/results.csv`, `results/dark_region.csv`, `results/per_image_edge/*.csv`
- Visual diagnostics: `results/figures/edge_snr/` (run `visualize_edge_snr.py` locally after importing outputs)

## Optional (only if time/GPU remains)

- Seeds 43/44 for A, B, E (change `--seed` and `--out` suffix; keep everything else identical).
- Synthetic robustness stress test from held-out clean references only; label as synthetic.
- NIQE on LIME/DICM/MEF; ExDark YOLOv8m rerun. Do not repeat FFT or TTA.

## Honest reporting rules

- Per-image metrics must be saved; report mean difference, median, wins/ties/losses, and sample counts.
- LOL-v1 test has 15 images: do not claim statistical significance from it alone.
- If E does not beat B/D on validation, say so. No fabricated numbers, no novelty claims.

## Validation outcome (100 images, external LOL-v2-syn Train, test sets untouched)

All five variants finished 10k iterations and were evaluated on the audited 100-pair external
validation set. Full analysis: `results/edge_snr/VALIDATION.md`; raw tables:
`results/edge_snr/validation_{absolute,contrasts}.csv`, `validation_curves.json`.

- E (edge-SNR + grad) is best on full-image PSNR (15.9317 vs A 15.9108, +0.0209 dB, 95% CI
  [+0.005,+0.039]), tied-best SSIM and best edge error (0.02210 vs 0.02222).
- The gain is **not broad**: median PSNR difference ≈ 0, wins/losses 49/51. It comes from a
  handful of images. The sign test is not significant.
- The gradient term is the clearest effect: edge error improves on 85/100 images (C vs B) and
  89/100 (E vs D), both with CIs excluding zero.
- Edge protection alone (D) raises PSNR slightly but **worsens SSIM and LPIPS** vs plain SNR
  (71/100 and 76/100 images respectively) and does not improve edge error.
- Dark-30% PSNR is slightly worse than A for all variants (≈ −0.01 dB); the dark-region
  hypothesis is not supported in this setting.
- All runs are still improving at 10k; the validation slope is ≈ 0.02 dB / 2k iterations,
  the same size as E's advantage over A. Do not call this convergence or a large gain.

**Protocol status: validation complete, configuration frozen at A–E as run. The held-out test
evaluation has not been run.** Next decision: a 2-run durability check (A and E continued to
20k) before spending the single test-shot, or a pre-registered A-vs-E test evaluation.

## Durability check (20k) — protocol

The 10k validation gap (E−A = +0.0209 dB) is the same size as ~2k further iterations at the
observed validation slope, so it cannot yet be attributed to the loss. Run a clean comparison:

```
STAGE='dur20k'    # Kaggle cell 2, then Save & Run All
STAGE='eval20k'   # after dur20k finishes; EVAL_TEST stays False
```

- A and E are retrained **from scratch** at 20k from the same `LOL_v1.pth`. No `--resume`:
  resuming into a 20k schedule would load a cosine state with the wrong `T_max` and change the LR.
- Outputs go to `runs/edge_snr/dur20k/{A,E}_seed42/` — the 10k runs are never overwritten.
- Evaluation uses the same 100-pair external validation set, method labels `A-20k-*` / `E-20k-*`.
- Compare `A-20k` vs `E-20k` with `scripts/snr_loss_compare.py --dataset LOLv2-syn-val`,
  then compare the 10k and 20k gaps. Only after this is frozen may the test sets be evaluated.
- Source configs: `configs/edge_snr/dur20k/{A,E}_seed42.json`.

## Cheap additions from the validation review

- **Pretrained control (P)**: `STAGE='eval20k'` now evaluates the untouched official
  `LOL_v1.pth` on the same 100 validation images before evaluating A-20k/E-20k. This answers
  "how much did fine-tuning change anything?" and is the missing zero-fine-tuning control.
  If P already beats the fine-tuned variants, the story must be rewritten as an adaptation
  result, not an improvement result.
- **Illustrative images**: `scripts/select_visual_cases.py` fixes the selection rules in writing
  (extreme edge gains C−B, extreme edge losses D−B, extreme PSNR gains/losses E−A) and stores the
  filenames in `results/edge_snr/visual_cases.json`. `eval20k` copies those images into the state
  zip. They are illustrations only — the statistics are the evidence.
- **Second seed**: not yet added. If run, include **all five** variants at seed 123; comparing
  seed-2 B/C/D/E against seed-1 A would confound seed with loss. Decide after the 20k result.

## After dur20k finishes

1. Re-import the notebook from GitHub (branch `edge-protected-snr`, latest `fe5b37e`).
2. Attach the **dur20k** `edge_snr_state.zip` as a Kaggle input dataset.
3. Cell 2: `STAGE = 'eval20k'`, `EVAL_TEST = False`. Save & Run All.
   This evaluates P (untouched official checkpoint), A-20k and E-20k, and copies the
   fixed-rule illustration images into the state zip.
4. Send the new state zip; run `python scripts/edge_snr_durability.py --dataset LOLv2-syn-val`.

The 10k vs 20k gap comparison decides whether the small PSNR advantage is a budget effect.
`EVAL_TEST` stays False until that decision is written down.

## 20k outcome (see results/edge_snr/DURABILITY.md)

The 10k PSNR gap (+0.0209 dB for E over A) vanished at 20k (−0.0001 dB, CI [−0.016,+0.023]):
A-20k = 16.0103, E-20k = 16.0102. It was a fixed-budget effect, not a robust loss effect.
The gradient term's edge-error benefit survives but shrinks (−0.00004 at 20k vs −0.00012 at 10k).
Do not claim E is the better loss without this caveat. Test sets remain untouched.

The pretrained control P is still missing. It has its own minimal stage:
`STAGE='eval_pre'` (~1 min, no training, no state zip required). Re-import the notebook so
cell 1 prints HEAD `170044c` or newer before running it.
