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
