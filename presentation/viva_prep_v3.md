# Viva preparation — v3 deck (27 slides)

Generated from the speaker notes embedded in `presentation_final_v3.pptx`.
Open `presentation_final_v3.pdf` alongside this file and read one slide at a time.
Every number is traceable to `results/*.csv`; `python scripts/check_numbers.py` verifies this.

## Slide 1 — Noise-Aware Transformer-Based Low-Light Image Enhancement with Downstream Object Detection Evaluation

Good morning. I will start with the short version, then show how the protocol supports it.

The released Retinexformer checkpoint reproduces the published PSNR under my evaluation script. The training-loss change I investigated, target-edge-conditioned SNR weighting with a gradient term, does not give a reliable overall PSNR gain. And on ExDark, enhancement did not help the frozen detector I tested.

The value of the work is the controlled comparison behind those three statements: a matched five-way loss study, an audited validation split, a decision rule fixed before the test sets were read, and per-image statistics.

----------------------------------------------------------------------------------------------------

## Slide 2 — Brightening a photo is not the same as enhancing it

Left: a real low-light test frame and the released model's output. The output is brighter, but brightness is not the question this project asks.

Low-light images suffer from three problems that occur together. The captured signal is weak, so detail is hard to recover. Brightening makes the noise that is already there more visible, especially where the signal is weak. And enhancement can alter edges, texture and colour, not only brightness.

So the objective is not to make the image brighter. It is to improve visibility without losing image information, and then to show that it improved by measurement on the same images.

The signal point is physical motivation, not a measurement: there is no sensor-noise-floor measurement anywhere in this project.

----------------------------------------------------------------------------------------------------

## Slide 3 — A fixed brightness gain cannot restore lost information

One crop, four panels, labels on the panels, and the same display range in all of them. The first panel is the input as captured, so the panel next to it is the same pixels multiplied by six.

The gain improves visibility, but it does nothing selective. It amplifies the noise along with the signal, it cannot correct a colour cast that varies across the frame, and it cannot recover texture that was never recorded. Zero-DCE, a learned method, is smoother, but the surface is still mottled against the reference.

So ×6 is a diagnostic, not a trained enhancement method. That is why the rest of the project works on a learned model and on its loss, not on a brightness curve.

One honest caveat: the gain is applied to the stored 8-bit image, not to raw sensor data, because that is what the dataset provides.

That motivates learning a model that estimates illumination and restores corrupted structure. The next section starts with the Retinex principle behind the model I use.

----------------------------------------------------------------------------------------------------

## Slide 4 — Background and method

SAY: The first part is the method. I keep it short because the interesting decisions are in the experimental design:
what is held fixed, what is varied, and what was fixed before the test sets were opened.

----------------------------------------------------------------------------------------------------

## Slide 5 — Retinex: separating illumination and reflectance

Retinex is the model behind the baseline. Three symbols: the observed image I, the reflectance R we want, and the illumination L.

The illustration is a textbook decomposition of a real test frame, not the network's internal maps. The point to carry forward is the division: if the estimated illumination is small, dividing by it amplifies whatever noise is already in the observed image.

If asked about the illumination map: it is a Gaussian-smoothed max-RGB estimate I computed to illustrate the equation. It is labelled as such and is not used anywhere in the experiments.

----------------------------------------------------------------------------------------------------

## Slide 6 — Retinexformer: the baseline network, unchanged

Stage one estimates illumination, stage two produces the first bright image, stage three restores it with an illumination-guided transformer. Channel-wise attention keeps the cost linear in the number of pixels.

I did not redesign this network and I do not present a new architecture. Everything in the second half of the talk changes the loss and keeps these weights and layers.

The sentence to remember is the takeaway: the model is illumination-aware, not noise-aware. The loss study adds noise information explicitly.

----------------------------------------------------------------------------------------------------

## Slide 7 — What did we want to investigate beyond the baseline?

This slide replaces the literature table in the main talk. The table is in the backup; what matters live is the gap.

Three capabilities, three limits, three things I actually test. Illumination guidance does not use a local SNR term. The SNR residual also fires on edges. Pixel loss ignores gradients.

I do not claim that SNR- or structure-guided losses are new. SG-LLIE, LASGformer, FFTFormer and RemDiNet already combine those ideas with enhancement. What is new here is the controlled question and the evidence.

----------------------------------------------------------------------------------------------------

## Slide 8 — The SNR loss reweights dark, noisy pixels

The mechanism is simple: in a dark frame the residual is large relative to the local mean, so the SNR is low, so the weight is high. The rank normalisation is what makes the map usable across images of different brightness.

Be precise about the residual: it is a proxy. It fires on texture as well as on noise. That limitation is the takeaway, and it is the reason the extension also uses an edge map.

The small footnote is a separate fifteen-image experiment from earlier in the project. It is not part of the A-E result and it did not generalise.

----------------------------------------------------------------------------------------------------

## Slide 9 — Training framework: what actually changed

Read it as two loops that meet at the loss. The forward path is untouched: input, network, prediction. The conditioning path uses the input for the SNR rank and the target for the Sobel edge score.

The weights combine both, and the loss is the weighted reconstruction plus the gradient term. Only the parameters of the existing network are updated.

The bottom strip is the boundary the panel will ask about: at inference the model sees only the low-light input. The clean target is a supervisory signal used to set loss weights during training, exactly like the reconstruction target itself.

----------------------------------------------------------------------------------------------------

## Slide 10 — Five matched objectives, one varied factor at a time

A to E is a two-by-two design plus a control. B is the SNR factor. C adds the gradient to B. D adds edge conditioning to B. E is both.

Why these coefficients: they were chosen in a small pilot and then frozen. I do not claim they are optimal, and I did not retune them after seeing the test results.

The bottom line is the budget check, not a second experiment.

----------------------------------------------------------------------------------------------------

## Slide 11 — Data protocol: audited validation, untouched test sets

Two decisions matter here. First, the validation set is external and audited: 130 of the 900 syn training pairs were removed because they matched a test image, exactly or perceptually. Second, the decision rule was written before the test sets were read.

If asked why LOL-v2-real is not a test set: 91 of its 100 test images are in the LOL-v1 training set, so it is not independent evidence for this study.

The full statistical procedure is in backup B2.

----------------------------------------------------------------------------------------------------

## Slide 12 — Results

SAY: The results are ordered by evidential strength. Reproduction first, because everything else depends on the "
pipeline being correct. Then the pre-registered primary endpoint, then the secondary metrics, and the detector last.

----------------------------------------------------------------------------------------------------

## Slide 13 — Reproduction, and where the baselines stand

Reproduction is the first result because it licenses everything after it. The gap to the paper is 0.01 dB on both sets, which is within normal evaluation noise.

The from-scratch run is in the footnote deliberately. It is much lower than the released checkpoint, and it is not the baseline: the fine-tuning study starts from the released weights.

----------------------------------------------------------------------------------------------------

## Slide 14 — Qualitative output on three fixed cases

The selection is transparent: largest gain, median, largest loss by paired PSNR. That avoids the usual criticism that examples were chosen to flatter the method.

If pushed: E and A look almost identical, and they should, because the average difference is 0.0055 dB on this set. The quantitative result is the evidence; this slide is an illustration.

----------------------------------------------------------------------------------------------------

## Slide 15 — The pre-registered PSNR rule was not met

This is the slide to slow down on. The rule had three conditions: interval above zero, majority of image wins, Holm p below 0.05. LOL-v2-syn meets the first and fails the other two. LOL-v1 fails all three.

Why the majority condition: a positive mean can come from a few images with large gains while the method loses on most images. The left plot shows that pattern directly.

----------------------------------------------------------------------------------------------------

## Slide 16 — All six pre-specified metrics, both test sets

Wins are direction-aware: for LPIPS and Sobel error a win means E is lower, not higher. The audit file's raw positive-difference count is inverted for those two metrics; this table uses the per-image CSVs.

Ask me about any cell. The point of showing both datasets is that the pattern is not uniform: the diagnostic gain is on LOL-v1, the dark-SSIM regression is on LOL-v2-syn.

Dark-region PSNR is a good example of why the rule needs the correction: the interval excludes zero, but after Holm the adjusted p is 0.157. I report it as not established rather than as a win.

----------------------------------------------------------------------------------------------------

## Slide 17 — What changed: one diagnostic gain, one regression

Three outcomes, deliberately kept separate. The regression is the one with the strongest statistics: dark SSIM on LOL-v2-syn.

The Sobel gain is real but narrow. It is a gradient-magnitude diagnostic, and the gradient term is in the objective, so I do not present it as a perceptual win. Dark PSNR is the null: the interval looks interesting, but it does not survive the correction, so it stays as not established.

----------------------------------------------------------------------------------------------------

## Slide 18 — The budget does not change the loss result; fine-tuning does

Two separate questions. Does the budget explain the null? No: at 20k, E and A are within 0.005 dB.

Then why do the two datasets behave so differently? Because plain fine-tuning itself moves PSNR by up to 0.84 dB, and it moves in opposite directions. That is a property of this recipe and this checkpoint. I do not claim a general explanation.

----------------------------------------------------------------------------------------------------

## Slide 19 — Enhancement did not help the tested detector

The setup is deliberately strict: the detector is not adapted to enhanced images, and the labels are identical because enhancement does not move objects.

Raw wins on both metrics. Recall drops as well as precision, which matters: the enhancement is losing objects, not just localising them less precisely.

If asked whether a detector fine-tuned on enhanced images would behave differently: possibly, but that is a different experiment, and this project did not run it.

----------------------------------------------------------------------------------------------------

## Slide 20 — Runtime, and a separate inference-only gain

Two independent facts on one slide, kept apart on purpose. The runtime comparison is about cost. The self-ensemble is about what the released checkpoint can do with more inference compute.

Self-ensemble is not a contribution of the loss study, and I would not present it as one. It is a useful reference point: a training-free 0.16 dB is larger than anything the loss change produced.

----------------------------------------------------------------------------------------------------

## Slide 21 — How far the evidence goes

This is the slide I would use to answer 'what are the limitations' without a list of apologies. Each row is a specific threat and the specific design decision that addresses it.

The two that remain open are the single seed and the single detector. I state both rather than hiding them behind the protocol.

----------------------------------------------------------------------------------------------------

## Slide 22 — Conclusion

Closing. Three statements I am willing to defend: the baseline reproduces; the loss change does not give a reliable overall gain, though it moves one diagnostic; and enhancement did not help the detector I tested.

The contribution is the controlled account, including the negative results. Thank you. I am happy to take questions on the protocol, the statistics or the detector setup.

----------------------------------------------------------------------------------------------------

## Slide B1 — Exact settings and shared manifests

SAY: These are the settings from the final run manifests. All five runs share the initialisation hash and the sampling
schedule hash, so the only difference between them is the loss. The 20k pair shares the initialisation but has its own
schedule because it runs twice as long.

----------------------------------------------------------------------------------------------------

## Slide B2 — The decision rule, step by step

SAY: Pairing is by exact filename, so the two methods are compared on the same image. The interval is a percentile
bootstrap over the per-image differences, with ten thousand resamples and a fixed seed. Wins are counted per image, and
Holm is applied across the six metrics within each dataset.

A positive mean is not enough on its own. The interval has to exclude zero, the method has to win a majority of
images, and the adjusted p has to be below 0.05.

----------------------------------------------------------------------------------------------------

## Slide B3 — Detector scope and label mapping

SAY: The detector is a COCO-pretrained YOLOv8m with frozen weights. ExDark's twelve classes are mapped to the COCO
categories the detector can predict, for example People to person and Motorbike to motorcycle. Predictions in the other
COCO classes are ignored. Because enhancement does not move objects, the labels are identical for every input.

----------------------------------------------------------------------------------------------------

## Slide B4 — Selected references

SAY: These are the entries cited on the slides, in the report's numbering. The full bibliography is in the report.

----------------------------------------------------------------------------------------------------

## Slide B5 — Where this sits in the literature

Read this as a map, not a scoreboard. The work starts from Retinexformer, which is a transformer in the Retinex line.

The bottom row is the honest positioning. SG-LLIE, LASGformer, FFTFormer and RemDiNet already combine structure or SNR guidance with enhancement, so I do not claim that idea as new. What is new here is the controlled question and the evidence, not the architecture.

----------------------------------------------------------------------------------------------------

# Anticipated questions

**Q: If the loss did not win, what is the contribution?**
A: A controlled, reproducible evaluation. The baseline is reproduced under one script, the validation
split is audited, the decision rule was fixed before the test sets were read, and the negative result
is reported with per-image statistics rather than a single mean. That is a defensible empirical
answer to a question the literature states but rarely isolates.

**Q: Why start from the released checkpoint instead of training from scratch?**
A: The released weights are the published result, so they are the correct reference for a reproduction
claim. A from-scratch run under the official recipe reached 23.10 dB on LOL-v1 in a separate
experiment; it is reported in the footnote, not used as the baseline.

**Q: What exactly is "noise-aware" about the loss?**
A: The weight uses a local residual proxy, n = |g − b|, where b is a 5×5 mean of the grey image. Low
SNR means a large residual relative to the local mean, so the weight is higher there. It is a proxy
computed from the input, not a sensor-noise measurement, and it also responds to texture.

**Q: Is the clean target used at inference?**
A: No. The Sobel edge score e_target is computed from the clean target only to set training weights.
At inference the model receives the low-light input alone; the architecture and parameter count are
unchanged.

**Q: Why rank-normalise the SNR map?**
A: A raw SNR value depends on the global brightness of the frame, so the same weight would mean
different things in a dim and a bright image. Converting to a per-image rank makes the weighting
invariant to global brightness, and the weights are then normalised to mean one so the overall loss
scale does not change.

**Q: Why does the decision rule need a majority of per-image wins?**
A: A positive mean can come from a few images with large gains while the method loses on most images.
The LOL-v2-syn result is exactly that pattern: +0.0165 dB mean, 46/100 wins. Requiring a majority
prevents a mean driven by outliers from being read as an improvement.

**Q: Where do β = 0.5 and λ_grad = 0.1 come from?**
A: A small pilot, after which they were frozen. They are experimental settings, not tuned optima, and
they were not re-selected after the test sets were read.

**Q: What does the Sobel diagnostic measure, and why is it not a perceptual metric?**
A: It measures agreement between gradient magnitudes of the prediction and the target. It is a custom
diagnostic closely related to the gradient term in E, so it cannot establish perceptual quality. That
is why PSNR, SSIM, LPIPS and the dark-region metrics are reported separately.

**Q: Why did enhancement not help the detector?**
A: With a frozen COCO-pretrained YOLOv8m on ExDark, raw images scored 0.662 mAP50 and 0.611 recall,
above every enhancer tested. Recall drops as well as precision, so objects are being lost, not only
localised less precisely. This is a statement about this detector and this zero-shot protocol.

**Q: Why is LOL-v2-real not an independent test set?**
A: 91 of its 100 test images also occur in LOL-v1 training, so it cannot provide independent evidence
for a model fine-tuned on LOL-v1. It is shown for context only.

**Q: One seed — how much does that limit the conclusion?**
A: It limits any claim about run-to-run variance, so none is made. What the single seed does support is
a paired comparison: all five runs start from the same checkpoint and follow the same sampling
schedule, so the difference between them is the loss. Multi-seed replication is stated as future work.

**Q: Why is the self-ensemble result on a separate slide?**
A: It changes inference only, not training, and it is not evidence for the loss study. It is included
because it is a useful reference point: a training-free +0.1576 dB is larger than anything the loss
change produced.

**Q: Which numbers should I be ready to defend without the slides?**
A: Reproduction 25.15 vs 25.16 dB (LOL-v1) and 25.67 vs 25.67 dB (LOL-v2-syn); primary E−A +0.0165 dB,
46/100 wins, Holm 0.086; dark-SSIM regression 0.7155 → 0.7144, Holm 1.4 × 10⁻⁸; detection raw 0.662 vs
Retinexformer 0.603 mAP50.
