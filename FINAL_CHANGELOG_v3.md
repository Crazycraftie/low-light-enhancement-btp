# Presentation redesign changelog (v3)

Originals untouched: `presentation/final.pptx`, `presentation_final_revised.pptx` and
`presentation_final_v2.pptx` remain as delivered, and so do `scripts/make_slides*.py` for those decks.
New editable source and exports:

- `scripts/make_slides_v3.py` → `presentation/presentation_final_v3.pptx` and `.pdf` (27 slides: 23 main + 4 backup)
- `scripts/make_deck_v3_figures.py` → `presentation/assets/v3/*.png`
- Speaker notes for every slide are embedded in the PPTX notes pane.

## Why a redesign

The previous deck was accurate but still read as a template: repeated blue header bars, boxed "cards",
and no figure or table conventions. The v3 deck follows an academic-paper layout instead, so it reads
like a research talk rather than a generated slide set.

## Design system

- Georgia for display type (titles, key numbers), Arial for body and data — the pairing a thesis or
  conference deck typically uses. No script fonts, no icons, no emoji.
- One hairline under the header, one short accent rule per divider, letterspaced small-caps section
  kickers. No full-width colour bars, no shadowed boxes, no gradients.
- Figures carry numbered captions in the report's style ("Fig. 3. …", italic text, bold number);
  tables follow the report convention (navy header, banded rows, right-aligned numerals).
- Two dark navy section dividers (I Background and method, II Results) break the talk into parts.
- Footer carries name, project and institute; page numbers; backups numbered B1–B4.

## Content and structure

- 1 Title (official title, name, roll number, supervisor, department, institute, date) with
  input / released Retinexformer / ground-truth strip.
- 2–3 Motivation: what enhancement has to fix, and what a plain ×6 gain does to a dark crop.
- 4 Divider I.
- 5–7 Background: Retinex decomposition (now caption-free inside the PNG; the numbered caption is on
  the slide), Retinexformer's three stages, and a positioning table against related work.
- 8 Research questions vs what was implemented.
- 9–10 The two losses, with maps computed by the real `scripts/losses.py` functions.
- 11–12 Five-way A–E design and the audited validation split with the frozen decision rule.
- 13 Divider II.
- 14 Reproduction and baselines; 15 qualitative cases; 16 the primary PSNR endpoint and why the rule
  failed; 17 all six pre-specified metrics; 18 the regression / diagnostic / null triplet; 19 budget
  check vs the fine-tuning shift; 20 detection; 21 runtime and the separate self-ensemble result.
- 22 Validity threats; 23 conclusion.
- B1 exact settings and manifest hashes; B2 the statistical procedure; B3 detector scope and label
  mapping; B4 selected references in the report's numbering.

## Fixes made while reviewing the rendered slides

- Hairlines were drawn as filled rectangles and LibreOffice rendered the theme effect as a soft grey
  band on short rules; they are now straight connectors, crisp in both PowerPoint and LibreOffice.
- Divider accent rule sat directly under the blurb and read as an underline; it now separates the title
  from the blurb.
- The validation audit trail collided with the frozen-rule divider; spacing corrected.
- The qualitative slide ran into the footer and its caption wrapped onto the footer line; image and
  caption resized.
- Sobel differences (≈5 × 10⁻⁵) were rounding to "0.0000" in the six-metric table; now shown to five
  decimals.
- Paired-bootstrap intervals in the budget table wrapped onto two lines; column widths rebalanced.
- Retinex figure no longer carries its own small caption inside the image (duplicated the slide caption).

## Checks

- `scripts/check_numbers.py` now also scans `presentation_final_v3.pptx`:
  **996 decimal numbers, 0 untraceable** (four decks included).
- PDF exported from the editable PPTX with `soffice`, metadata set, all 27 slides rendered and
  inspected at full size.
- No result was recomputed, retuned or re-selected. The same one-seed A–E study, the same audited
  split, the same frozen rule, and the same scoped detector claim are presented.

## Caveats kept visible

- Target-edge conditioning still shows no reliable overall PSNR gain; the dark-SSIM regression and the
  failed pre-registered rule are on slides 16–18.
- Sobel edge error is labelled a custom gradient-magnitude diagnostic wherever it appears.
- The detection result is scoped to the frozen COCO-pretrained YOLOv8m on ExDark, no detector
  retraining.
- LOL-v2-real stays context-only (91/100 test images occur in LOL-v1 training).
- The 8-way self-ensemble is presented as a separate inference-only experiment, not as a loss result.

## Rebuild

```bash
conda activate llie
python scripts/make_deck_v3_figures.py
python scripts/make_slides_v3.py
soffice --headless --convert-to pdf presentation/presentation_final_v3.pptx --outdir presentation/
```


## Correction: direction-aware win counts (slide 17)

The audit JSON stores `wins` as the number of positive E−A differences. That is the right
count for PSNR/SSIM (higher is better) but inverted for LPIPS and Sobel error (lower is better),
so slide 17 previously showed 48/100 and 0/15 for those two rows. The deck now computes wins
from the per-image CSVs in each metric's favourable direction:

| Metric | LOL-v2-syn (was → now) | LOL-v1 (was → now) |
|---|---|---|
| LPIPS ↓ | 48/100 → **52/100** | 5/15 → **10/15** |
| Sobel error ↓ | 41/100 → **58/100** | 0/15 → **15/15** |

The Sobel row now agrees with slide 18 ("lower on 15/15") and with the report's diagnostic
table. PSNR, SSIM and dark-region rows are unchanged. No result was recomputed or re-selected;
the per-image data are the same CSVs used for the original statistics.

Slide 2's noise-floor sentence is now explicitly a physical motivation, not a measured
quantity: "Dark regions in a night frame sit near the sensor's noise floor — a physical
expectation, not a quantity we measured." The speaker notes say the same.

`presentation/viva_prep_v3.md` was refreshed from the updated PPTX notes; the PPTX and PDF
were rebuilt from `scripts/make_slides_v3.py` and re-inspected at full size.

## Rewrite: the two motivation slides (2 and 3)

Slides 2 and 3 were rewritten for clarity and to remove the overlap between them.

- **Title, slide 2.** "Brightening a photo is not the same as enhancing it" promised a failed
  enhancement but the figure shows a good one (the released Retinexformer output), so a panel could
  reasonably object that the slide contradicts itself. The title is now "What brightening does not
  fix", which the figure does support, and it sequences into slide 3 ("What a plain gain does to a
  dark crop").
- **Signal.** The old sentence ("sit near the sensor's noise floor") used jargon without saying
  what low signal is. It now says it plainly: few photons per pixel, so random sensor noise is a
  large share of the recorded value. The speaker notes keep the caveat that no sensor-noise-floor
  measurement exists in this project.
- **Noise.** Slide 2 and slide 3 made the same point twice. Slide 2 now carries the irreversible
  part (the noise is already in the file, a gain cannot recover light that was never collected);
  slide 3 carries the visible part, as observations of the crop (grain, surviving cast, scaled
  contrast).
- **Bottom line, slide 2.** "A brighter image is not automatically a better image, and it is not
  automatically a better input to a detector" was vague. It is now the commitment the talk keeps:
  "Brightness is not a criterion. Each claim in this talk is a paired, per-image measurement on the
  same images, ending with detection on ExDark."
- **Figure, slide 3.** The caption listed three panels for a four-panel strip, and the input panel
  had no label, so the caption did not line up with the image. The new figure
  (`presentation/assets/v3/noise_strip.png`, drawn by `scripts/make_deck_v3_figures.py`) has four
  labelled panels including "Input, as captured", and the caption sits directly under it and names
  the source ("Our crop from LOL-v1 test frame 79").
- **Column rules, slide 3.** The short hairlines before "Colour" and "Detail" read as underlines on
  the headings; they were removed.
- **New script.** `scripts/export_viva_notes_v3.py` regenerates `presentation/viva_prep_v3.md` from
  the PPTX notes and keeps the hand-written Q&A appendix, so the two can no longer drift apart.

No result, number or claim about the method changed. `python scripts/check_numbers.py` still
reports 996 decimal numbers, 0 untraceable.

## Revision: slides 2 and 3 now carry different jobs

The two motivation slides had drifted into saying the same thing twice ("brighter is not
better"). They were rewritten so that slide 2 states the problem and slide 3 shows why the
simplest fix fails.

- **Slide 2, title back to "Brightening a photo is not the same as enhancing it".** The panel
  likes this title and it is the plain statement of the research problem. The three points are
  now the three challenges that occur together: weak signal, noise amplification, structural
  degradation, each in plain language rather than in metric names. The closing line is the task
  itself: improve visibility without sacrificing image information, and show it by measurement.
- **Slide 3, retitled "A fixed brightness gain cannot restore lost information".** The panels now
  say what role they play: input as captured, input ×6 (fixed brightness gain), Zero-DCE (learned
  enhancement), ground truth (normal-light reference). The three notes underneath are the three
  consequences of a global gain: noise is amplified with the signal, a spatially varying cast
  cannot be corrected, and texture that was not recorded cannot be recovered. The footnote is
  unchanged in substance: ×6 is a diagnostic, not a trained enhancement method.
- **Provenance on the figure.** The caption now says the crop and the Zero-DCE panel come from
  our own runs, so nobody has to ask whose images these are.
- **No sensor-noise-floor claim.** Neither slide asserts a measured noise floor; the only
  mention left is the speaker-note caveat that this project never measures one.
- **Spoken transition.** Slide 3's notes end by handing over to the Retinex section, which is
  the question the panel should be holding at that point.

`presentation/viva_prep_v3.md` was regenerated from the PPTX. `python scripts/check_numbers.py`
still reports 996 decimal numbers, 0 untraceable.

## Spacing pass

Measured from the exported PDF rather than by eye: every text block and image on every slide
was checked against the margins (0.75in left, 12.58in right) and the footer band (7.10in).

- **Title slide.** The three-image strip ended at 12.75in, 0.17in past the right margin. The strip
  is now 6.42in wide starting at 6.42in, ending at 12.54in.
- **Slide 16.** The PSNR table's column widths summed to 12.83in inside an 11.83in table, so the
  table ran off the page and the last column was clipped. Widths now sum to 11.83in.
- **Slide 18.** The status tags ("REGRESSION", "SMALL GAIN", "NOT ESTABLISHED") ended 0.07in past
  the hairline they sit on. They now end on it.
- **Slide 3.** The two-line panel labels were crowded: the italic role line nearly touched the
  panel. The label block now has clear leading between the head, the role and the image, and the
  figure is sized to match.
- **Slide 2.** No change needed: three equal blocks, one baseline rule, one closing line.

No text or number changed in this pass.

## Method section restructure (eight slides → seven)

The background-and-method block was rebuilt so the talk spends its time on the loss study rather than on
the literature and the architecture. Nothing about the experiment changed: same five runs, same numbers,
same figures. The literature table moved to backup B5.

| Now | Was | Change |
|---|---|---|
| 5 Retinex | 5 Retinex | Three-point equation row instead of bullets; one key-takeaway line |
| 6 Retinexformer | 6 Retinexformer | Same published figure, now captioned "baseline network, unchanged"; three stages in large type |
| 7 Contribution | 7 Related work + 8 Questions | Two slides merged into one capability → limitation → investigation table |
| 8 SNR loss | 9 SNR | Unchanged maps; the residual-as-proxy limitation is now the takeaway |
| 9 Training framework | 10 Extension | New `train_flow.png`: where the two signals enter the loss, and the inference path |
| 10 A–E matrix | 11 A–E | Table kept; the ✓/– marks became ● / — so they cannot be read as a radical sign |
| 11 Protocol | 12 Protocol | Same content, grouped as fine-tuning data / external validation / held-out tests |
| B5 Literature | (main deck) | Moved to backup, unchanged in substance |

Also in this pass:

- **New figure** `presentation/assets/v3/train_flow.png`, drawn by `scripts/make_deck_v3_figures.py`. It shows
  the input feeding the unchanged network and, separately, the SNR rank; the clean target feeding the Sobel
  edge score and the reconstruction reference; both setting loss weights; and the inference path with no
  target and no edge map. No layer, parameter or input is added.
- **Key-takeaway cue** added to slides 5–11: a small label plus one sentence, so each method slide carries its
  own speaking hint.
- **Vertical rhythm** fixed on 7, 10 and 11, where the takeaway line sat 0.05 in above the footer. All three
  now clear it by 0.22–0.27 in.
- Speaker notes rewritten for every changed slide; `presentation/viva_prep_v3.md` regenerated from the PPTX.

## Backup slides trimmed to references, and results copy tightened

The deck is 23 slides: 22 main plus one reference slide.

- **Backups removed:** the settings/manifests slide, the decision-rule slide, the detector-scope slide and the
  literature table. Their content stays in the report and in the speaker notes; nothing on the main slides
  depended on them except two pointers, which are gone (slide 7 no longer says "full comparison in backup B5",
  slide 11's notes now give the bootstrap details directly).
- **References kept** and moved to the last position, badge B1, with the closing line
  "Thank you.  Questions welcome." — the only visible thank-you in the deck.

Results copy, from the slide-by-slide review:

| Slide | Change |
|---|---|
| 13 | Title is "Reproduction, and where the other methods stand" — "baselines" was ambiguous with the Retinexformer baseline. The two notes now have labels (PAPER MATCH / CHECKPOINT NOTE) and the checkpoint note is body text, not grey small print |
| 17 | The closing line no longer implies a same-dataset trade-off: "the two significant findings sit on different datasets and point in opposite directions" |
| 18 | Title is "Longer training did not establish a loss advantage"; the paragraph below no longer credits the budget with an effect it does not have |
| 19 | Title scopes the claim: "Enhanced images did not help the tested frozen detector" |
| 21 | Title is "Limitations and the scope of the conclusions" |
| 22 | Closing claim is direct: enhancement has to be judged beyond brightness and pixel error |

Win counts were re-verified against the per-image CSVs, metric by metric, and already matched the
direction-aware table (syn 46/41/52/29/20/58, v1 9/11/10/12/13/15). No number changed in this pass.

## Two slides cut: protocol and runtime

The deck is now 21 slides: 20 main plus the reference slide.

- **Protocol slide removed.** Its two load-bearing facts moved to the pre-registered-rule slide as a two-line
  footer: the rule ("interval above zero, a majority of per-image wins, Holm p < 0.05, fixed before the test
  sets were read") and the audited split ("130 of 900 pairs removed as test matches, 100 fixed before any
  run"). The figure and table were resized slightly to make room, and the slide notes now carry the full
  audit trail, including the LOL-v2-real overlap, for the Q&A.
- **Runtime slide removed.** The timings and the eight-way self-ensemble are no longer shown. They stay in
  the conclusion's speaker notes and in the viva appendix, where the self-ensemble question now reads
  "not in the deck; notes only" with the numbers: 25.6693 → 25.8269 dB, +0.1576 dB, eight forward passes.

Nothing else moved: the results argument is unchanged, and no number on a remaining slide changed.
`scripts/export_viva_notes_v3.py` now takes the slide count from the file instead of hard-coding 27.

## Correction: the rule panel was right, the speaker notes were not

Re-reading slide 14 against `results/edge_snr/final_audit.json` showed that the three-condition panel
was already correct: LOL-v2-syn meets condition 1 only, and LOL-v1 meets condition 2 only
(9 of 15 wins is a strict majority). The error was in the speaker notes, which said "LOL-v1 fails
all three" and "none of the three is met". The notes now say that LOL-v1 meets the majority condition
at 9 of 15 and fails the other two, and add the reason that does not count as a gain: the sign test on
LOL-v1 gives p = 0.607, which is what a coin flip produces at n = 15.

Because all three conditions had to hold, the rule still fails on both sets, and the slide title and
table are unchanged. `presentation/viva_prep_v3.md` was regenerated from the corrected notes.
`scripts/check_numbers.py`: 984 decimal numbers, 0 untraceable.

The PDF was rebuilt on the Mac, so it now embeds Georgia and Arial rather than the Liberation
substitutes used by the earlier Linux export. All 21 pages were rendered and checked for overflow;
no text block crosses the margins, and no number changed.

## Repository cleanup

The final submission keeps one deck and one set of sources. Removed from the working tree (all still
recoverable from git history):

- `presentation/final.pptx` / `.pdf`, `presentation_final_revised.pptx` / `.pdf`,
  `presentation_final_v2.pptx` / `.pdf`, and the matching `viva_prep.md`, `viva_prep_revised.md`,
  `viva_prep_v2.md` (39 MB with assets).
- `scripts/make_slides.py`, `make_slides_revised.py`, `make_slides_v2.py`, `export_viva_notes.py`,
  `export_viva_notes_v2.py`.
- `presentation/assets/v2/` and six slide images used only by the old decks (`before_after.png` is
  kept because the v3 deck still uses it).

`scripts/check_numbers.py` now scans only `presentation_final_v3.pptx` (558 decimal numbers,
0 untraceable), and the README no longer claims that earlier decks are kept for reference.
The report, its figures, the results CSVs, the configs and the v3 deck and notes are unchanged.
