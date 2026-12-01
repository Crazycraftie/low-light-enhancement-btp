# Viva preparation — revised 22-slide deck

Generated from the speaker notes embedded in `presentation_final_v2.pptx`.
Open `presentation_final_v2.pdf` alongside this file and read one slide at a time.
All numbers are traceable to `results/*.csv`; `python scripts/check_numbers.py` verifies this.

## Slide 1 — Noise-Aware Transformer-Based Low-Light Image Enhancement with Downstream Object Detection Evaluation

SAY: Low-light enhancement is usually judged by how bright the output looks. I asked three questions: can the baseline be trusted, does a new structure-aware loss really improve image quality, and does enhancement help a vision system? The answers are: yes, no reliable overall gain, and no for the tested frozen detector. The value is the controlled process behind those answers.

----------------------------------------------------------------------------------------------------

## Slide 2 — OVERVIEW

SAY: First, can the baseline be trusted? The released Retinexformer checkpoint reproduces the published PSNR under
my common evaluation script. Second, did the new edge-conditioned objective improve overall enhancement? No reliable
overall PSNR advantage was established; a small custom edge diagnostic improved but dark-region SSIM regressed.
Third, does enhancement help a detector? For the tested frozen COCO-pretrained YOLOv8m on ExDark, raw images were best.

Q: What is the contribution if the method did not win? A: A controlled, reproducible evaluation with personal
implementations, an audited protocol, a frozen decision rule and honest positive/negative findings.

----------------------------------------------------------------------------------------------------

## Slide 3 — MOTIVATION

SAY: Low illumination reduces the visible signal. The sensor noise is then large relative to that signal, so
brightening amplifies noise as well. Enhancement also changes edges, texture and colour, not just brightness.

Q: Why not just apply a gain? A: The darkest pixels have the lowest signal-to-noise ratio, so a gain makes them the
noisiest part of the output.

----------------------------------------------------------------------------------------------------

## Slide 4 — MOTIVATION

SAY: The same crop is shown three ways with identical crop boundaries and display range. The first panel is a simple
six-times multiplication of the raw pixels, not a trained method. It amplifies noise and leaves a colour cast. Zero-DCE
and the ground truth show what a learned method and the reference look like. The local residual used later as a noise
proxy responds to both corruption and real texture.

Q: Is ×6 a baseline method? A: No. It is a diagnostic showing what naive amplification does.

----------------------------------------------------------------------------------------------------

## Slide 5 — CONTEXT

SAY: Classical histogram and Retinex methods, supervised CNNs, zero-shot methods, transformers and diffusion models
each made a different trade-off. This is a map of the field, not a claim that any family has only one limitation.
Author-year and reference numbers are on the slide and full entries are in the report.

Q: Where does this project sit? A: In the transformer line, testing a training-loss modification rather than a new
architecture.

----------------------------------------------------------------------------------------------------

## Slide 6 — CONTEXT

SAY: These papers are literature context, not methods I reproduce or outperform. Architecture-level guidance includes
Dong et al.'s SG-LLIE, Zhou et al.'s dual-stream transformer and Pei et al.'s FFTFormer. Loss/feature-level guidance
includes Fan et al.'s LASGformer, Ul Abideen et al.'s RemDiNet and Huang et al.'s DePDiff. Because SNR plus structure
or content guidance already exists, this project does not claim broad novelty. It asks a narrower question about a
target-edge-conditioned training weight in an unchanged Retinexformer pipeline.

Q: Are these compared numerically? A: No. They bound the novelty claim only.

----------------------------------------------------------------------------------------------------

## Slide 7 — CONTRIBUTION

SAY: On the left are the three research questions. On the right is what I personally implemented. I reproduced the
released Retinexformer evaluation pipeline, compared baseline families, implemented the SNR and target-edge-conditioned
loss variants without changing the architecture, built the overlap-audited external validation and matched A–E runs,
and wrote the per-image evaluation and diagnostic visualisation code. I use 'implemented' and 'investigated', not
'invented' or 'novel architecture'.

Q: Did you change the model? A: No. The architecture and parameter count are unchanged; only the training loss differs.

----------------------------------------------------------------------------------------------------

## Slide 8 — BACKGROUND

SAY: Retinex models the observed image as reflectance times illumination. Reflectance is the true surface colour,
illumination is the light falling on the scene. This decomposition is useful for designing enhancement methods but
is not a perfectly identifiable physical separation in every real image.

Q: Why is division risky? A: A small illumination estimate amplifies both signal and noise when dividing.

----------------------------------------------------------------------------------------------------

## Slide 9 — BACKGROUND

SAY: Stage one estimates illumination. Stage two produces an initial light-up image that can still be noisy. Stage
three uses an illumination-guided transformer to restore the corruption. Channel-wise attention keeps computation
practical. Illumination awareness is not the same as explicit noise estimation; that gap motivated the SNR study.

Q: Why channel attention? A: Pixel-wise attention would build an N by N matrix; channel attention scales linearly
with the number of pixels.

----------------------------------------------------------------------------------------------------

## Slide 10 — METHOD

SAY: These are actual maps from one project image. The grayscale value g is compared with a five-by-five local mean;
the absolute residual n is a proxy for local corruption, not a measured sensor-noise map. SNR rank is computed inside
each image and the weights are normalized to mean one. The residual also responds to genuine edges and texture.
The earlier dark-region result was a separate 15-image exploratory experiment and did not generalise in the extension.

Q: Is the noise map ground truth? A: No. It is a proxy computed from the input without gradients.

----------------------------------------------------------------------------------------------------

## Slide 11 — METHOD

SAY: The clean target provides a Sobel edge score during training only. It reduces the extra SNR weight at confident
clean edges through beta, and the gradient term compares prediction and target gradients. The dashed boundary marks
training-only signals: the edge map and weight map are never inputs to Retinexformer at inference. We call this
target-edge-conditioned SNR weighting, not an improved input-noise estimator.

Q: Is this data leakage? A: No. The target is a supervised training signal, as in any reconstruction loss; it is
absent from the inference graph.

----------------------------------------------------------------------------------------------------

## Slide 12 — METHOD

SAY: A is L1, B is SNR-weighted L1, C adds gradient preservation, D is target-edge-conditioned SNR, and E combines the
two factors. The settings come from the final run configs: alpha 1, beta 0.5 for D/E, lambda 0.1 for C/E, 10k
iterations from the same released checkpoint. A separate fresh 20k A/E check uses the same recipe with a longer budget.

Q: Are beta and lambda optimal? A: No. They are experimental settings fixed after a pilot, not optima.

----------------------------------------------------------------------------------------------------

## Slide 13 — PROTOCOL

SAY: All 485 LOL-v1 training pairs were retained; I did not take a holdout from them because the starting checkpoint
had already seen that set. External validation came from the 900-pair LOL-v2-syn training pool: 130 conflicted with
test sets under exact-hash or perceptual-hash auditing, leaving 770 clean candidates, from which 100 were fixed.
The two held-out test sets were used only once after the rule was frozen.

Q: Why not use LOL-v2-real as a test? A: 91 of its 100 test images also occur in LOL-v1 training.

----------------------------------------------------------------------------------------------------

## Slide 14 — RESULTS

SAY: These are the released Retinexformer and selected baselines under the common script. The released checkpoint
matches the paper closely, which is the trust anchor for the rest of the study. The complete baseline comparison is
in the report. 'Retinexformer retrained from scratch' is a separate experiment from the A–E fine-tuning study.

Q: Why show only selected rows? A: The full eight-baseline comparison is in the report; these rows establish the
reproduction and the range of baselines.

----------------------------------------------------------------------------------------------------

## Slide 15 — RESULTS

SAY: I selected these three LOL-v1 images by the paired per-image PSNR difference: the largest E−A gain, the median
case and the largest E−A loss. They were not chosen because they look good. Columns are input, released Retinexformer,
A (L1 fine-tuned), E (edge-conditioned + gradient) and ground truth, with identical crop boundaries and display
range. This is qualitative illustration; the per-image statistics are the evidence.

Q: Does E look better? A: The images are very similar. That matches the small metric differences.

----------------------------------------------------------------------------------------------------

## Slide 16 — RESULTS

SAY: The released checkpoint reproduces the published result under my pipeline. I also found that GSAD's released
evaluation script applies a ground-truth-dependent brightness rescaling using reference-image statistics, which is
not available at deployment time; the raw output is the valid inference-time result. Finally, 91 of the 100 LOL-v2-real
test images are identical to LOL-v1 training images. These are evaluation-protocol findings, not accusations about
author intent.

Q: What is the fair GSAD number? A: The raw output under our protocol; the corrected number is the authors' protocol only.

----------------------------------------------------------------------------------------------------

## Slide 17 — RESULTS

SAY: The detector is a COCO-pretrained YOLOv8m with frozen weights; ExDark's twelve classes are mapped to supported
COCO categories and the other classes are ignored. Raw images score the highest mAP50, and recall drops after
enhancement. The 200-image diffusion subset is labelled separately. This conclusion is specific to this detector and
this zero-shot protocol, not all vision models.

Q: Why include recall? A: Much of the degradation appeared through recall, not just precision.

----------------------------------------------------------------------------------------------------

## Slide 18 — EXTENSION

SAY: On LOL-v2-syn test E's mean PSNR is +0.0165 dB higher and the bootstrap interval is above zero, but E wins only
46 of 100 images and the Holm-adjusted p is 0.086, so the rule fails. On LOL-v1 test the interval includes zero and
Holm p is 0.49. The paired plots show most images close to zero with a few large positive changes lifting the mean.
This is why a positive mean alone is not a win.

Q: Why require a majority as well as a CI? A: We pre-registered it to avoid a mean driven by a few images being
presented as a general improvement.

----------------------------------------------------------------------------------------------------

## Slide 19 — EXTENSION

SAY: First, a small positive diagnostic: the custom Sobel edge error is lower for E on all 15 LOL-v1 test images,
about 0.01166 to 0.01161, Holm p 0.00019. It is related to the gradient loss and is not a standard perceptual
benchmark. Second, a regression: dark-region SSIM is worse for E on 79 of 100 LOL-v2-syn test images, Holm p 1.4e−8.
Third, dark-region PSNR difference is small and does not pass the adjusted test. These outcomes do not rank the
methods the same way.

Q: Does better edge error prove perceptual improvement? A: No. It is a diagnostic tied to the objective.

----------------------------------------------------------------------------------------------------

## Slide 20 — EXTENSION

SAY: The fresh 20k A/E check shows no meaningful PSNR advantage for E on either test set. The larger effect in the
study is the fine-tuning recipe itself: relative to the released checkpoint, L1 fine-tuning gains 0.4190 dB on
LOL-v2-syn test but loses 0.8412 dB on LOL-v1 test. This is a single-seed observation for a particular checkpoint,
optimizer and schedule, not a universal domain-adaptation claim.

Q: Did E win anything at 20k? A: Its Sobel edge error stayed lower on all 15 LOL-v1 images; the same small custom
diagnostic, not an overall gain.

----------------------------------------------------------------------------------------------------

## Slide 21 — RESULTS

SAY: The runtime chart uses a log scale because diffusion takes seconds per image while CNN and transformer methods
take milliseconds. The side box is a separate experiment: the official 8-way self-ensemble on the unchanged released
checkpoint raises LOL-v2-syn PSNR by 0.1576 dB at eight forward passes. It is unrelated to the A–E loss study and is
not evidence for the new loss.

Q: Is self-ensemble free? A: No. It costs about eight times inference time and adds no parameters or training.

----------------------------------------------------------------------------------------------------

## Slide 22 — DISCUSSION

SAY: On the left are conclusions the experiments support. On the right are claims they do not support. The custom
edge diagnostic is related to the gradient objective; A–E used one seed; the detector was frozen and COCO-pretrained;
and fine-tuning effects differed by evaluation dataset. LOL-v2-real is excluded from independent claims because of
the 91/100 overlap.

Q: What would you do with more time? A: Several seeds, larger real-paired validation, better noise models, independent
structural metrics and joint detector adaptation as a separate question.

----------------------------------------------------------------------------------------------------

## Slide 23 — CONCLUSION

SAY: Three takeaways. One, the released Retinexformer checkpoint closely matches the paper under my pipeline. Two,
the controlled loss study found no overall PSNR advantage for target-edge conditioning; gradient loss improved a
related edge diagnostic while dark-region SSIM regressed. Three, enhancement did not improve the tested frozen
YOLOv8m detector, and fine-tuning effects varied by evaluation dataset. The value of the study is the controlled,
reproducible account of where these measures agree and where they do not.

Q: What is the original contribution? A: The controlled investigation and its honest negative result, not a winning
architecture.

----------------------------------------------------------------------------------------------------

## Slide 24 — APPENDIX

SAY: These are the settings from the final run manifests. All A–E runs share the same initialization hash and the
same deterministic sampling schedule hash; the 20k A/E check shares the initialization but has its own schedule.
Full manifest files are in the repository, not in the slides.

----------------------------------------------------------------------------------------------------

## Slide 25 — APPENDIX

SAY: For each metric we paired images by filename and computed the per-image difference E minus A. The confidence
interval is a bootstrap over those paired differences with 10,000 resamples. We counted per-image wins and applied
Holm correction across the six pre-specified metrics. A positive mean alone was insufficient: the interval had to be
above zero, E had to win a strict majority, and the adjusted p had to be below 0.05. The rule failed on both test sets.

Q: Why bootstrap rather than a t interval? A: It follows the project's pre-written analysis script and makes no
normality assumption.

----------------------------------------------------------------------------------------------------

## Slide 26 — APPENDIX

SAY: The detector is a COCO-pretrained YOLOv8m with frozen weights. ExDark's twelve classes are mapped to supported
COCO categories: People to person, Motorbike to motorcycle, Table to dining table, and so on. Predictions in the other
COCO classes are ignored. Labels are identical across raw and enhanced inputs because enhancement does not move
objects. The conclusion is limited to this detector, this dataset and this zero-shot protocol.

Q: Would a detector fine-tuned on enhanced images behave differently? A: Possibly, but that is a different experiment
that this project did not run.

----------------------------------------------------------------------------------------------------

