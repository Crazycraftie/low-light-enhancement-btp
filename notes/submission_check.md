# Submission checks: plagiarism and AI-use review

This note records what was verified in `report/main.tex` and what to have ready if the
institute runs a similarity check (Turnitin/iThenticate) or an AI-text detector.
It is not part of the submitted report.

## 1. What was checked in this pass

| Check | Result |
|---|---|
| Every decimal number in report, deck and README traceable to `results/*.csv` | `scripts/check_numbers.py`: 996 numbers, 0 untraceable |
| Undefined references / citations | none (`??` count 0 in the built PDF) |
| Cited keys missing from `refs.bib` | none (34 cited, 5 uncited extras kept for future use) |
| Tables and figures actually referenced in the text | all referenced |
| Report vs deck v3 (claims, numbers, terminology) | consistent |
| Spelling variant | standardised to American English (IEEE house style) |
| Unused packages / dead macros | removed (`multirow`, `xcolor`, `url`, `\missing`) |
| 8-word overlap with the Retinexformer paper (ar5iv full text) | **0 shared sequences** over 5,986 prose words |

The last row is the important one for a similarity report: the report describes
Retinexformer's architecture in its own words, so a Turnitin hit on that section would
come from short technical phrases (e.g. "illumination-guided attention"), not from copied
sentences.

## 2. Where the text and figures come from

- **All figures are produced by scripts in this repository**, from our own runs or from
  dataset images:
  - `architecture.pdf`, `pipeline.pdf`, `snr_weights.pdf` — `scripts/diagrams.py`
    (Matplotlib drawings made for this report, not screenshots of the paper).
  - `grid_lolv1.png`, `grid_lime.png`, `detection_examples.png`,
    `failures_lolv1.png` — `scripts/make_grid.py`, `scripts/make_panel_figures.py`
    (LOL / LIME / ExDark images with our own outputs).
  - `training_val_psnr.png`, `finetune_curves.png`, `quality_vs_speed.png` —
    `scripts/plot_training.py`, `scripts/plot_results.py`.
  - `edge_snr_*.png` — `scripts/make_extension_figures.py`,
    `scripts/make_deck_v3_figures.py`.
- The architecture figure caption already says "(our own drawing)". If a reviewer asks,
  the drawing is derived from `basicsr/models/archs/RetinexFormer_arch.py` in the released
  code, which is the honest description.
- Dataset images (LOL, LIME, DICM, MEF, ExDark) are used as experimental inputs; the
  datasets are cited in the text and in `refs.bib`.
- No figure, table or paragraph is copied from another paper. Nothing needs a
  "reproduced from [x]" permission line.

## 3. If the similarity score comes back high

Typical, harmless sources of overlap in a paper like this:

1. **The reference list.** IEEEtran prints full titles and venues; Turnitin counts them.
   Ask for the "exclude bibliography" option — most panels apply it by default.
2. **Standard technical phrasing** ("histogram equalization spreads the intensity
   histogram", "self-attention relates every position to every other one"). Short,
   generic, and cited where it matters.
3. **Method names and dataset descriptions** that cannot be reworded (PSNR, SSIM,
   LOL-v1, YOLOv8m).

What would be a real problem, and is not present: copied sentences, an unattributed
figure, or a results table taken from another paper. If a match is flagged, open the
source and show the two texts side by side; the difference is usually obvious.

## 4. AI-use: what to say, and what backs it up

Institutes differ, so check the department rule first. Two things are safe in any case:

- **Declare tool use factually** if the rule requires a declaration. A short
  acknowledgment is enough; it should describe *what* was assisted (language editing,
  LaTeX layout, figure scripts) and not claim that the analysis was automated.
- **Keep provenance.** This repository is the evidence that the work is yours:
  `git log` with dated commits, `runs/*/metrics.json`, `results/*.csv`, the audit JSONs
  (`results/edge_snr/final_audit.json`, `results/val_identity_audit.json`), and the
  scripts that regenerate every table and figure. If asked "how was this produced?",
  the answer is a command, not an opinion.

Optional acknowledgment paragraph (add before `\bibliography{refs}` only if your
department asks for one):

```latex
\section*{Acknowledgment}
The author thanks Dr.~Rajib Kumar Jha for supervision. Language editing and \LaTeX{}
formatting were assisted by a language model; all experiments, code, data handling,
statistical analysis and conclusions are the author's own, and every reported number is
regenerated from the scripts and result files in the project repository.
```

Do **not** write a declaration that the text is "100% free of AI assistance" unless that
is literally true; an inaccurate declaration is worse than a modest one.

## 5. Viva answers for the two likely questions

**"Is this copied from the Retinexformer paper?"**
No. The architecture is redrawn from the released implementation, and the report's
contribution is the evaluation protocol and the negative result, neither of which is in
the original paper. A shingle check against the paper's full text found no shared
eight-word sequence.

**"Did you use AI to write this?"**
Say what was assisted and what was not, then point at the evidence: the commit history,
the per-image CSVs, and the scripts that rebuild the tables. Offer to re-run any number
live (`python scripts/check_numbers.py`, `python scripts/edge_snr_report.py`).

## 6. Before uploading

1. `cd report && tectonic main.tex` (or the four-pass `pdflatex`/`bibtex` sequence).
2. `python scripts/check_numbers.py` — expect 996 numbers, 0 untraceable.
3. Submit `report/report.pdf` (identical to `report/report_final_revised.pdf`).
4. Keep `report/main.tex`, `refs.bib`, `tables/`, `figures/` and this repository
   available in case the panel asks for sources.
