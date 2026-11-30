# Viva preparation — revised 22-slide deck

Generated from the speaker notes embedded in `presentation_final_revised.pptx`.
Open `presentation_final_revised.pdf` alongside this file and read one slide at a time.
All numbers are traceable to `results/*.csv`; `python scripts/check_numbers.py` verifies this.

## Slide 1 — Noise-Aware Transformer-Based Low-Light Image Enhancement with Downstream Object Detection Evaluation

SAY: This is a reproducibility-oriented project. I reproduced Retinexformer, tested noise-aware and structure-preserving fine-tuning under matched ablations, and evaluated the result with a frozen held-out protocol. The honest outcome is a negative overall result plus one small structural diagnostic.

Q: Why this topic? A: Dark images affect photography, surveillance and driving; enhancement should help both people and machines, and protocol artefacts can make published numbers misleading.

----------------------------------------------------------------------------------------------------

## Slide 2 — OVERVIEW

SAY: Part one is reproduction and benchmarking: Retinexformer plus classical, zero-shot, transformer and diffusion
baselines under one protocol. Part two is the controlled fine-tuning study: five matched objectives A to E, from L1
through SNR weighting to target-edge-conditioned weighting and gradient preservation. Part three is downstream
evaluation with a frozen YOLOv8m detector on ExDark. The main outcome is that the proposed combined loss did NOT
establish a reliable overall PSNR advantage on held-out tests; a small custom edge-error reduction was observed,
together with a dark-region SSIM regression.

Q: So was the project a failure? A: No. It is an investigation that separated what worked from what did not, exposed
protocol artefacts in published work, and showed that fine-tuning effects dominate loss effects.

----------------------------------------------------------------------------------------------------

## Slide 3 — MOTIVATION

SAY: Low-light capture reduces visibility and contrast. As the signal weakens, sensor noise becomes prominent, and
colour shifts and loss of local detail affect both viewers and vision systems. Enhancement should improve visibility
without damaging useful structure.

Q: Is this only about aesthetics? A: No, surveillance and driving depend on machines reading the image; slide 16 shows
that an off-the-shelf detector actually prefers raw images.

----------------------------------------------------------------------------------------------------

## Slide 4 — MOTIVATION

SAY: The same crop is shown three ways: a six-times brightness gain on the raw input, Zero-DCE and the ground truth.
Simply multiplying pixels amplifies noise as well as signal. Local residuals between a pixel and its neighbourhood
respond to both noise and real edges, so a noise proxy can be confused by texture. A training objective therefore has
to balance reconstruction, noise suppression and structural fidelity.

Q: Why not just brighten? A: The darkest pixels have the lowest signal-to-noise ratio, so amplification makes them
the noisiest part of the output.

----------------------------------------------------------------------------------------------------

## Slide 5 — CONTEXT

SAY: The field moved from classical histogram methods, through supervised CNNs and deep Retinex networks, to
zero-shot methods, transformers and diffusion models. The most recent line of work adds explicit structure, frequency
or semantic cues. Our study sits in the transformer line and tests a narrow training-loss modification, not a new
architecture.

Q: Where does Retinexformer fit? A: It is a one-stage Retinex transformer with illumination-guided channel attention.

----------------------------------------------------------------------------------------------------

## Slide 6 — CONTEXT

SAY: These are literature context, not methods I reproduce or outperform. SG-LLIE uses illumination-invariant edge
priors architecturally. LASGformer uses brightness attention and gradient high-frequency guidance. FFTFormer uses
learned spatial-frequency feature fusion, which is different from a scalar FFT loss. A dual-stream transformer
separates structure processing. RemDiNet combines SNR reliability with saliency, so claiming broad novelty for
'SNR plus content' would be wrong. DePDiff separates realistic detail from reference-faithful detail.

Q: Are these compared numerically? A: No. They motivate the question and bound the novelty claim only.

----------------------------------------------------------------------------------------------------

## Slide 7 — CONTEXT

SAY: The question is narrow: can target-edge information change the spatial weighting of an SNR-based reconstruction
loss, and does an explicit gradient term improve structural diagnostics without harming other quality measures?
The objectives are to reproduce the existing protocol, compare five matched objectives, evaluate overall, dark-region,
perceptual and custom structural metrics, and apply a frozen held-out rule that allows negative findings.

Q: Does this claim a new architecture? A: No. The model is unchanged; only the training loss differs.

----------------------------------------------------------------------------------------------------

## Slide 8 — BACKGROUND

SAY: Retinex theory models the observed image as reflectance times illumination. Reflectance is the true surface
colour, illumination is the light falling on it. Enhancement estimates illumination and replaces it with a brighter
one. Real dark images also contain noise and compression artefacts, which contaminate the estimate.

Q: Why is division dangerous? A: Dividing by a small illumination estimate amplifies both signal and noise.

----------------------------------------------------------------------------------------------------

## Slide 9 — BACKGROUND

SAY: Retinexformer first estimates illumination and produces a light-up map. The initial light-up image can still be
noisy. An Illumination-Guided Transformer then restores the corruption. Channel-wise attention keeps the cost
practical for images, and the configuration used here has about 1.61 million parameters.

Q: Why channel attention? A: Pixel-wise attention would build an N by N matrix; with 600 by 400 pixels that is
hundreds of billions of entries. Channel attention scales linearly with the number of pixels.

----------------------------------------------------------------------------------------------------

## Slide 10 — METHOD

SAY: This is the loss from the earlier part of the project and the starting point of the extension. We convert the
input to grayscale, estimate a local mean with a five-by-five window, take the absolute residual as a noise proxy and
form an SNR ratio. A per-image rank gives normalized weights that emphasize low-SNR pixels. The residual is only a
proxy: it also responds to real edges and texture. That is the motivation for the extension.

Q: Was this loss learned? A: No. It is a fixed function of the input computed without gradients.
Q: Did it work? A: In the earlier 15-image LOL-v1 study it improved dark-region PSNR on 13 of 15 images. That is a
small-sample result, not a general claim, and the later extension tested its scope.

----------------------------------------------------------------------------------------------------

## Slide 11 — METHOD

SAY: The extension adds a clean-target Sobel edge score to the SNR weight. The edge score is tie-aware rank
normalized and detached. With beta it reduces the EXTRA SNR weight at confident clean edges. The gradient term
compares Sobel gradients of prediction and target and back-propagates through the prediction only. Both signals are
training-only supervisory information: the target is unavailable at inference and the model architecture is unchanged.
This is target-edge-conditioned weighting, not a better input-noise estimator.

Q: Does the model see the edge map at test time? A: No. It only sees the low-light input.
Q: What happens at beta = 0 or lambda = 0? A: The weights reduce exactly to plain SNR, and the gradient term vanishes.

----------------------------------------------------------------------------------------------------

## Slide 12 — METHOD

SAY: A is the L1 control. B isolates SNR weighting, C adds the gradient term, D isolates target-edge conditioning,
and E combines both. These labels belong to the extension; the earlier FFT experiment used a different A–D convention.
Settings are fixed: the same released checkpoint, all 485 LOL-v1 pairs, seed 42, batch 8, 128-pixel crops, learning
rate 2e-5 with cosine decay, 10k main iterations. A separate fresh 20k check retrains only A and E. Beta 0.5 and
lambda 0.1 are tested settings, not optima.

Q: Why not resume the 10k checkpoints to 20k? A: The scheduler state was built for 10k; resuming into 20k would reset
the learning rate and confound the comparison.

----------------------------------------------------------------------------------------------------

## Slide 13 — PROTOCOL

SAY: Fine-tuning uses all 485 LOL-v1 training pairs; I did not carve out a holdout because the starting checkpoint
had already been trained on them. External validation is 100 LOL-v2 Synthetic Train pairs chosen after an exact-hash
and perceptual-hash duplicate audit. The two held-out test sets are LOL-v2 Synthetic Test (100) and LOL-v1 Test (15),
used only once after the rule was frozen. LIME, DICM and MEF are no-reference only; ExDark is for detection.
LOL-v2-real is context only because 91 of its 100 test images also occur in LOL-v1 training.

Q: Why an external validation set? A: It is independent of the LOL-v1 training images already seen by the starting model.

----------------------------------------------------------------------------------------------------

## Slide 14 — RESULTS

SAY: Released Retinexformer reproduces the published numbers under our common script. LOL-v2-real is shown only as
benchmark context because of the overlap caveat; it is not independent evidence for models trained on LOL-v1.

Q: Why keep the older baselines? A: They establish that the evaluation pipeline is trustworthy before we interpret
small differences between loss variants.

----------------------------------------------------------------------------------------------------

## Slide 15 — RESULTS

SAY: This is the qualitative grid from the project's evaluation images: the dark input, Zero-DCE, SCI, Retinexformer
and the fine-tuned SNR run on two LOL-v1 test images. Top row is the input and methods; bottom row shows the same
methods on a second image. Values on the previous slide and in the report are the quantitative evidence; this slide
only illustrates what the outputs look like. The detector result on slide 17 is a reminder that looking better does
not automatically help a machine.

Q: Are these cherry-picked? A: They are the fixed examples used throughout the project's qualitative grids, not
selected after seeing the extension test statistics. The extension-specific map examples are in the report, Fig. 11.

----------------------------------------------------------------------------------------------------

## Slide 16 — RESULTS

SAY: Three findings matter more than small PSNR differences. First, released Retinexformer weights reproduce the paper
to within about 0.01 dB on both paired sets. Second, the released GSAD test script rescales outputs to the
ground-truth mean brightness; that correction is worth several dB and is not available at inference. Third, 91 of the
100 LOL-v2-real test images are also LOL-v1 training images. These checks show why dataset identity and evaluation
protocol must be reported.

Q: What is the fair GSAD number? A: The raw output under our protocol; the corrected number is the authors' protocol only.

----------------------------------------------------------------------------------------------------

## Slide 17 — RESULTS

SAY: A COCO-pretrained YOLOv8m is applied without adaptation to raw and enhanced ExDark images. Raw images score the
highest mAP50; every enhancer lowers it, mainly through recall. On the 200-image subset the same pattern holds.
This is a zero-shot setup, not a detector fine-tuned on enhanced images; the conclusion is limited to that setup.

Q: Why does enhancement hurt? A: The detector was trained on normal-light images; enhancement changes texture and
statistics in ways that move inputs away from its training distribution.

----------------------------------------------------------------------------------------------------

## Slide 18 — EXTENSION

SAY: The primary contrast is E versus A at 10k, with a rule frozen before the test: bootstrap interval entirely above
zero, a strict majority of image wins, and Holm-adjusted p below 0.05 over six metrics. On LOL-v2-syn test E is
+0.0165 dB with only 46 of 100 wins and Holm p 0.086. On LOL-v1 test the difference is +0.0055 dB with an interval
including zero and Holm p 0.49. The rule fails on both sets, so the honest statement is no reliable PSNR advantage.
The paired plot shows that a minority of large positive changes lifts the mean while most images are near zero or negative.

Q: Why not report the +0.0165 dB as a win? A: Because the majority and multiplicity conditions of the frozen rule fail.

----------------------------------------------------------------------------------------------------

## Slide 19 — EXTENSION

SAY: Two secondary results pass the frozen rule in opposite directions. On LOL-v1 test the custom Sobel edge-error
metric is lower for E on all 15 images, about 0.01166 to 0.01161, Holm p 0.00019. It is small, custom, related to the
gradient term and based on 15 images, so it is diagnostic evidence only. On LOL-v2-syn test dark-region SSIM is worse
for E on 79 of 100 images, Holm p 1.4e-8, a real regression. Dark-region PSNR also slightly favours A. A lower edge
error therefore does not imply better overall or dark-region image quality.

Q: Is the edge metric a standard benchmark? A: No, it is our Sobel gradient-magnitude diagnostic; we label it as such.

----------------------------------------------------------------------------------------------------

## Slide 20 — EXTENSION

SAY: Fresh 20k runs of A and E show no PSNR advantage for E: 16.6647 versus 16.6594 on LOL-v2-syn test and 24.4248
versus 24.4223 on LOL-v1 test, both intervals including zero. Descriptive 20k secondary metrics actually favour A on
LOL-v2-syn LPIPS (0.243099 versus 0.243684, E worse on 78 of 100) and dark SSIM. The bigger effect in the study is
fine-tuning itself: relative to the untouched checkpoint, L1 fine-tuning gains 0.4190 dB on LOL-v2-syn test but loses
0.8412 dB on LOL-v1 test. This is a dataset-dependent trade-off, not a general adaptation method.

Q: Did E win anything at 20k? A: Its Sobel edge error stayed lower on all 15 LOL-v1 images; that is the same small custom
diagnostic, not an overall quality gain.

----------------------------------------------------------------------------------------------------

## Slide 21 — RESULTS

SAY: Speed was measured on one Tesla T4 at 600 by 400. SCI is fastest but low quality; Retinexformer gives the best
quality per millisecond; GSAD is far slower because it runs one network pass per diffusion step. The earlier 8-way
self-ensemble is a SEPARATE, inference-only experiment on the released checkpoint: it raises LOL-v2-syn PSNR from
25.6693 to 25.8269 dB with no retraining, at eight forward passes. It does not validate the new training loss.

Q: Is TTA free? A: No, it costs about eight times inference time; it adds no parameters or training.

----------------------------------------------------------------------------------------------------

## Slide 22 — DISCUSSION

SAY: The A–E runs use one seed; LOL-v1 test has only 15 images and LOL-v2-syn test 100. The Sobel diagnostic is custom
and tied to the gradient objective, and the target-edge map needs paired clean targets during training. Edge
conditioning alone did not improve all metrics; dark-region SSIM regressed for E; and the 20k check gave no PSNR
advantage. Detection used a frozen COCO-pretrained model, so conclusions apply to that zero-shot setup. Fine-tuning
results depend on the evaluation dataset.

Q: What would you do next? A: Several seeds, larger and more varied test sets, a noise estimate that ignores edges,
and detectors adapted to enhanced inputs. No further runs were needed to settle the present claim.

----------------------------------------------------------------------------------------------------

## Slide 23 — CONCLUSION

SAY: I reproduced Retinexformer and multiple baselines under a shared protocol, exposed benchmark and evaluation
caveats, and showed that visual enhancement does not automatically help a frozen detector. I then tested five matched
fine-tuning objectives, including target-edge-conditioned SNR weighting and gradient preservation. The combined
objective did not meet the frozen criterion for overall PSNR improvement, produced a small custom edge-error
reduction alongside a dark-region SSIM regression, and showed no 20k PSNR advantage. Fine-tuning effects were larger
and dataset-dependent. The contribution is a controlled, reproducible investigation that reports both what improved
and what did not. Thank you.

Q: What is the main contribution? A: Honest evidence: controlled ablations, a frozen test protocol, and negative
results reported with the same clarity as positive diagnostics.

----------------------------------------------------------------------------------------------------

