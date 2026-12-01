# Panel-impact revision changelog (1 December 2026)

Originals left unchanged: `presentation/presentation_final_revised.pptx/pdf` and
`scripts/make_slides_revised.py` remain as previously delivered. New editable source and exports:
`scripts/make_slides_v2.py` → `presentation/presentation_final_v2.pptx/pdf` (26 slides: 23 main + 3 appendix),
with notes in `presentation/viva_prep_v2.md`.

## What changed

- Subtitle → “A Reproducibility Study and Controlled Evaluation of Noise-Aware and Structure-Aware Fine-Tuning”.
- Slide 2 now gives three questions with three evidence-backed answers and a personal-contribution takeaway.
- Slide 3 uses a larger real input/output pair; slide 4 labels ×6 as simple multiplication, with noise/colour/detail callouts.
- Slides 5–6 add author-year citations and exact bibliography numbers. Corrected the earlier wrong range [29]–[34] to
  the actual IEEEtran numbers [24]–[29] (verified in the built report PDF).
- Slide 7 explicitly separates research questions from what the student personally implemented.
- Slide 8 shows a Retinex decomposition diagram with the identifiability caveat.
- Slide 9 numbers the three Retinexformer stages and keeps the verified ≈1.61 M parameter note.
- Slide 10 uses four actual project panels (input, local residual proxy, SNR rank, weights) and clearly scopes the
  earlier 13/15 dark-region result as exploratory and non-generalising.
- Slide 11 uses actual target-edge/weight/prediction maps with a visible training-only boundary.
- Slide 12 shows α/β/λ from the final configs (β=0.5, λ=0.1 only where used), shared schedule and separate 20k check.
- Slide 13 adds the verified audit strip: 900 candidates → 130 conflicts → 770 clean → 100 fixed validation images,
  plus the full frozen decision rule.
- Slide 14 is now “Selected baseline results”, includes more baselines, and renames the from-scratch run precisely.
- Slide 15 shows three transparently selected qualitative cases (largest gain, median, largest loss) with
  Input / Released RF / A / E / Ground truth.
- Slide 16 uses the formal phrase “ground-truth-dependent brightness rescaling” and labels the matched filenames.
- Slide 17 scopes the detector claim, adds Recall, and separates the 200-image subset.
- Slide 18 states that the combined loss failed the frozen rule, with larger paired plots, CI, wins and Holm p.
- Slide 19 separates small positive diagnostic / regression / null with restrained status colours.
- Slide 20 makes 20k E−A explicit and labels the P→A shift as a single-seed, dataset-dependent recipe effect.
- Slide 21 separates a log-scale runtime chart from the clearly unrelated self-ensemble experiment.
- Slide 22 splits supported vs unsupported conclusions; slide 23 uses three numbered takeaways and a closing statement.
- Appendix A: exact settings and short checkpoint/schedule hashes from the final manifests (full values in repo).
  Appendix B: statistical decision rule. Appendix C: detector scope and ExDark→COCO label mapping.

## New figures (generated from project data / CSVs)

`report/figures/decomposition_diagram.png`, `snr_proxy_panels.png`, `ext_map_panels.png`,
`qualitative_ae.png`, `speed_chart.png` — all produced by `scripts/make_panel_figures.py`.
The A/E images used in the qualitative figure were rendered locally from the committed 10k checkpoints; no test
measurement was repeated.

## Checks

- Every number verified against `results/*.csv`, `results/edge_snr/final_audit.json`, `results/val_identity_audit.json`,
  `results/detection.csv`, `results/speed.csv` and the run manifests. `scripts/check_numbers.py`: **868 numbers,
  0 untraceable** (all three decks included).
- PDF exported from editable PPTX, metadata set, rendered all 26 slides and inspected the contact sheet plus every
  critical slide at full size. Static scan found no `??`, `MISSING`, `TODO`, `undefined` or raw LaTeX.

## Caveats

- The new deck is an improved presentation of the same evidence; no result was retuned or re-selected after testing.
- Sobel edge error remains a custom diagnostic; dark-SSIM regression and one-seed limitation remain visible.
- The detector conclusion is limited to the frozen COCO-pretrained YOLOv8m / ExDark protocol.
