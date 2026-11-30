"""
Build the revised 22-slide BTP presentation (presentation/presentation_final_revised.pptx).

This script reuses the layout helpers and data loaders of scripts/make_slides.py, but rebuilds the
slide sequence around the final evidence: the edge-conditioned extension is reported as a negative
overall result with a small custom edge-error diagnostic.

Usage:
    python scripts/make_slides_revised.py
    soffice --headless --convert-to pdf presentation/presentation_final_revised.pptx --outdir presentation/
"""

from make_slides import *   # noqa: F403  (helpers, colours, data loaders, prs, N, BLANK)

OUT_FILE = OUT / "presentation_final_revised.pptx"


def build():
    # 1 ---------------------------------------------------------------- title
    s = prs.slides.add_slide(BLANK); N[0] += 1
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(3.9))
    bg.fill.solid(); bg.fill.fore_color.rgb = BLUE; bg.line.fill.background()
    text(s, 0.8, 0.75, 11.7, 2.3, TITLE, 32, RGBColor(0xFF, 0xFF, 0xFF), bold=True)
    text(s, 0.8, 3.0, 11.4, 0.7,
         "A Reproducibility Study and Controlled Investigation of SNR-Weighted and Structure-Preserving Fine-Tuning",
         16, RGBColor(0xDB, 0xE8, 0xF8))
    text(s, 0.8, 4.4, 11.5, 1.9,
         f"{STUDENT}   ({ROLL})\nSupervisor: {SUPERVISOR}\nDepartment of Electrical Engineering, IIT Patna", 18, INK)
    s.notes_slide.notes_text_frame.text = (
        "SAY: This is a reproducibility-oriented project. I reproduced Retinexformer, tested noise-aware and "
        "structure-preserving fine-tuning under matched ablations, and evaluated the result with a frozen held-out "
        "protocol. The honest outcome is a negative overall result plus one small structural diagnostic.\n\n"
        "Q: Why this topic? A: Dark images affect photography, surveillance and driving; enhancement should help "
        "both people and machines, and protocol artefacts can make published numbers misleading.")

    # 2 ---------------------------------------------------------------- overview
    s = slide("Project overview: three connected parts", """
SAY: Part one is reproduction and benchmarking: Retinexformer plus classical, zero-shot, transformer and diffusion
baselines under one protocol. Part two is the controlled fine-tuning study: five matched objectives A to E, from L1
through SNR weighting to target-edge-conditioned weighting and gradient preservation. Part three is downstream
evaluation with a frozen YOLOv8m detector on ExDark. The main outcome is that the proposed combined loss did NOT
establish a reliable overall PSNR advantage on held-out tests; a small custom edge-error reduction was observed,
together with a dark-region SSIM regression.

Q: So was the project a failure? A: No. It is an investigation that separated what worked from what did not, exposed
protocol artefacts in published work, and showed that fine-tuning effects dominate loss effects.""", "Overview")
    cards = [
        ("1. Reproduction & benchmarking", "Retinexformer + 8 baselines",
         "Common fidelity, perceptual, no-reference and speed evaluation.", "Released model reproduces the paper."),
        ("2. Controlled fine-tuning", "A–E objectives",
         "SNR weighting, gradient preservation, target-edge conditioning.", "Audited validation + frozen test rule."),
        ("3. Downstream evaluation", "YOLOv8m on ExDark",
         "Frozen COCO-pretrained detector, no detector adaptation.", f"Raw best (mAP50 {float(DET[('raw',)]['mAP50']):.3f})."),
    ]
    for i, (head, sub, body, status) in enumerate(cards):
        x = 0.6 + i * 4.1
        hd = s.shapes.add_shape(1, Inches(x), Inches(1.7), Inches(3.85), Inches(0.7))
        hd.fill.solid(); hd.fill.fore_color.rgb = BLUE; hd.line.fill.background()
        text(s, x, 1.7, 3.85, 0.7, head, 15, RGBColor(0xFF, 0xFF, 0xFF), True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        bd = s.shapes.add_shape(1, Inches(x), Inches(2.4), Inches(3.85), Inches(2.6))
        bd.fill.solid(); bd.fill.fore_color.rgb = LIGHT; bd.line.fill.background()
        text(s, x + 0.15, 2.55, 3.55, 0.5, sub, 15, INK, True)
        text(s, x + 0.15, 3.15, 3.55, 1.2, body, 14, INK2)
        text(s, x + 0.15, 4.35, 3.55, 0.5, status, 13, BLUE, True)
    text(s, 0.6, 5.4, 12.1, 1.2,
         "Main outcome: no reliable overall PSNR gain for the proposed loss; small custom edge-error improvement; "
         "dark-region SSIM regression; fine-tuning effect larger than loss effect.", 16, BLUE, True)

    # 3 ---------------------------------------------------------------- motivation
    s = slide("Motivation", """
SAY: Low-light capture reduces visibility and contrast. As the signal weakens, sensor noise becomes prominent, and
colour shifts and loss of local detail affect both viewers and vision systems. Enhancement should improve visibility
without damaging useful structure.

Q: Is this only about aesthetics? A: No, surveillance and driving depend on machines reading the image; slide 16 shows
that an off-the-shelf detector actually prefers raw images.""", "Motivation")
    picture(s, ASSETS / "before_after.png", 0.6, 1.7, 8.0, 4.0)
    bullets(s, ["Low light reduces visibility and contrast",
                "Noise grows as signal weakens",
                "Colour shifts and detail loss affect people and models",
                "Enhance without damaging useful structure"], x=8.9, y=1.8, w=4.0, size=16)

    # 4 ---------------------------------------------------------------- problem
    s = slide("Problem: brightness, noise and structure", """
SAY: The same crop is shown three ways: a six-times brightness gain on the raw input, Zero-DCE and the ground truth.
Simply multiplying pixels amplifies noise as well as signal. Local residuals between a pixel and its neighbourhood
respond to both noise and real edges, so a noise proxy can be confused by texture. A training objective therefore has
to balance reconstruction, noise suppression and structural fidelity.

Q: Why not just brighten? A: The darkest pixels have the lowest signal-to-noise ratio, so amplification makes them
the noisiest part of the output.""", "Motivation")
    picture(s, ASSETS / "noise_zoom.png", 0.6, 1.5, 11.0, 4.9)
    text(s, 0.6, 6.4, 12.1, 0.5, "Input ×6  |  Zero-DCE  |  Ground truth — same crop", 13, INK2)

    # 5 ---------------------------------------------------------------- field evolution
    s = slide("How the field evolved", """
SAY: The field moved from classical histogram methods, through supervised CNNs and deep Retinex networks, to
zero-shot methods, transformers and diffusion models. The most recent line of work adds explicit structure, frequency
or semantic cues. Our study sits in the transformer line and tests a narrow training-loss modification, not a new
architecture.

Q: Where does Retinexformer fit? A: It is a one-stage Retinex transformer with illumination-guided channel attention.""", "Context")
    rows = [["Family", "Representative methods", "Idea"],
            ["Classical / Retinex", "HE, CLAHE, gamma, LIME", "Hand-crafted illumination / histogram"],
            ["Supervised CNN", "LLNet, Retinex-Net, KinD, MIRNet", "Learn paired image mapping"],
            ["Zero-shot", "EnlightenGAN, Zero-DCE, RUAS, SCI", "Non-reference or self-supervised losses"],
            ["Transformer", "SNR-Aware, LLFormer, Retinexformer", "Attention and noise/illumination cues"],
            ["Diffusion", "GSAD, Diff-Retinex, DePDiff", "Iterative denoising; realistic detail"],
            ["Recent guidance", "SG-LLIE, LASGformer, FFTFormer, RemDiNet", "Structure, frequency, saliency cues"]]
    table(s, rows, 0.6, 1.5, 12.1, [2.8, 4.6, 4.7], size=13, row_h=0.6)
    text(s, 0.6, 6.3, 12.1, 0.5, "Takeaway: structural/content guidance is active research; we do not claim novelty from combining SNR and structure.",
         13, BLUE, True)

    # 6 ---------------------------------------------------------------- recent work
    s = slide("Recent work relevant to this project", """
SAY: These are literature context, not methods I reproduce or outperform. SG-LLIE uses illumination-invariant edge
priors architecturally. LASGformer uses brightness attention and gradient high-frequency guidance. FFTFormer uses
learned spatial-frequency feature fusion, which is different from a scalar FFT loss. A dual-stream transformer
separates structure processing. RemDiNet combines SNR reliability with saliency, so claiming broad novelty for
'SNR plus content' would be wrong. DePDiff separates realistic detail from reference-faithful detail.

Q: Are these compared numerically? A: No. They motivate the question and bound the novelty claim only.""", "Context")
    rows = [["Paper", "Relevant idea", "Why it matters here"],
            ["SG-LLIE, CVPRW 2025", "Illumination-invariant edge priors", "Structure extraction in dark images"],
            ["LASGformer, CVIU 2025", "Brightness attention + gradient guidance", "Gradient preservation is not new alone"],
            ["FFTFormer, KBS 2025", "Spatial attention + FFT fusion", "Different from our earlier scalar FFT loss"],
            ["Dual-stream, TOMM 2025", "Separate enhancement/structure streams", "Architectural structure guidance"],
            ["RemDiNet, PR 2026", "SNR reliability + class-agnostic saliency", "Do not claim SNR+content is novel"],
            ["DePDiff, TCSVT 2025", "Reference-faithful detail in diffusion", "Detail ≠ perceptual realism"]]
    table(s, rows, 0.6, 1.5, 12.1, [3.3, 4.3, 4.5], size=12, row_h=0.6)
    text(s, 0.6, 6.35, 12.1, 0.4, "Citations [29]–[34] in the report; no direct quantitative comparison is claimed.",
         12, INK2)

    # 7 ---------------------------------------------------------------- gap and objectives
    s = slide("Research gap and objectives", """
SAY: The question is narrow: can target-edge information change the spatial weighting of an SNR-based reconstruction
loss, and does an explicit gradient term improve structural diagnostics without harming other quality measures?
The objectives are to reproduce the existing protocol, compare five matched objectives, evaluate overall, dark-region,
perceptual and custom structural metrics, and apply a frozen held-out rule that allows negative findings.

Q: Does this claim a new architecture? A: No. The model is unchanged; only the training loss differs.""", "Context")
    bullets(s, ["Can target-edge information alter SNR-based reconstruction weighting?",
                "Does a gradient term improve structural diagnostics without harming fidelity?",
                "Reproduce the existing Retinexformer / SNR protocol",
                "Compare matched objectives A–E under one schedule",
                "Evaluate PSNR, SSIM, LPIPS, dark regions and a custom Sobel diagnostic",
                "Freeze the held-out decision rule before touching the test sets"],
            x=0.6, y=1.6, w=12.1, size=17)
    text(s, 0.6, 5.6, 12.1, 1.0, "The study tests a hypothesis; it does not assume that edge conditioning will help.",
         18, BLUE, True)

    # 8 ---------------------------------------------------------------- Retinex background
    s = slide("Background: Retinex model", """
SAY: Retinex theory models the observed image as reflectance times illumination. Reflectance is the true surface
colour, illumination is the light falling on it. Enhancement estimates illumination and replaces it with a brighter
one. Real dark images also contain noise and compression artefacts, which contaminate the estimate.

Q: Why is division dangerous? A: Dividing by a small illumination estimate amplifies both signal and noise.""", "Background")
    text(s, 0.8, 1.7, 11.7, 1.0, "I = R ⊙ L", 38, BLUE, True, PP_ALIGN.CENTER)
    bullets(s, ["I: observed low-light image", "R: reflectance (true colour of objects)",
                "L: illumination (light falling on the scene)", "Noise and artefacts contaminate I, especially in weak light"],
            x=0.8, y=3.0, w=11.7, size=18)

    # 9 ---------------------------------------------------------------- Retinexformer
    s = slide("Main model: Retinexformer (ICCV 2023)", """
SAY: Retinexformer first estimates illumination and produces a light-up map. The initial light-up image can still be
noisy. An Illumination-Guided Transformer then restores the corruption. Channel-wise attention keeps the cost
practical for images, and the configuration used here has about 1.61 million parameters.

Q: Why channel attention? A: Pixel-wise attention would build an N by N matrix; with 600 by 400 pixels that is
hundreds of billions of entries. Channel attention scales linearly with the number of pixels.""", "Background")
    picture(s, FIG / "architecture.png", 0.6, 1.5, 8.0, 4.8)
    bullets(s, ["Illumination estimator → light-up map", "Initial light-up may remain noisy",
                "Illumination-guided transformer restores corruption", "Channel attention: practical cost",
                "≈1.61 M parameters in our configuration"], x=8.9, y=1.7, w=4.0, size=15)

    # 10 ---------------------------------------------------------------- existing SNR loss
    s = slide("Existing SNR-weighted reconstruction", """
SAY: This is the loss from the earlier part of the project and the starting point of the extension. We convert the
input to grayscale, estimate a local mean with a five-by-five window, take the absolute residual as a noise proxy and
form an SNR ratio. A per-image rank gives normalized weights that emphasize low-SNR pixels. The residual is only a
proxy: it also responds to real edges and texture. That is the motivation for the extension.

Q: Was this loss learned? A: No. It is a fixed function of the input computed without gradients.
Q: Did it work? A: In the earlier 15-image LOL-v1 study it improved dark-region PSNR on 13 of 15 images. That is a
small-sample result, not a general claim, and the later extension tested its scope.""", "Method")
    text(s, 0.7, 1.5, 12.0, 2.3,
         "g = Gray(I),   b = 5×5 mean(g),   n = |g − b|,   S = b / (n + ε)\n"
         "r = rank(S),   w = 1 + α(1 − r),   normalize w to mean 1", 20, BLUE, True)
    text(s, 0.7, 4.2, 12.0, 1.6,
         "Earlier exploratory result (separate experiment): dark-30% PSNR 24.89 → 24.91 dB, 13/15 LOL-v1 image wins "
         "(one-sided sign test p = 0.004). Not reproduced as a general effect in the extension.", 16, INK2)
    text(s, 0.7, 6.0, 12.0, 0.5, "Caveat: the local residual marks genuine edges and texture as well as noise.",
         15, BLUE, True)

    # 11 ---------------------------------------------------------------- extension method
    s = slide("Extension: target-conditioned weights + gradient loss", """
SAY: The extension adds a clean-target Sobel edge score to the SNR weight. The edge score is tie-aware rank
normalized and detached. With beta it reduces the EXTRA SNR weight at confident clean edges. The gradient term
compares Sobel gradients of prediction and target and back-propagates through the prediction only. Both signals are
training-only supervisory information: the target is unavailable at inference and the model architecture is unchanged.
This is target-edge-conditioned weighting, not a better input-noise estimator.

Q: Does the model see the edge map at test time? A: No. It only sees the low-light input.
Q: What happens at beta = 0 or lambda = 0? A: The weights reduce exactly to plain SNR, and the gradient term vanishes.""", "Method")
    picture(s, FIG / "edge_snr_objective.png", 0.6, 1.45, 12.1, 4.0)
    text(s, 0.7, 5.5, 12.0, 1.2,
         "w_raw = 1 + α(1 − r_SNR)(1 − β e_target), normalized to mean 1\n"
         "L_total = L_edge-SNR + λ_grad L_grad  —  no new parameters, no inference-time target.", 15, BLUE, True)

    # 12 ---------------------------------------------------------------- A-E matrix
    s = slide("A–E ablation matrix", """
SAY: A is the L1 control. B isolates SNR weighting, C adds the gradient term, D isolates target-edge conditioning,
and E combines both. These labels belong to the extension; the earlier FFT experiment used a different A–D convention.
Settings are fixed: the same released checkpoint, all 485 LOL-v1 pairs, seed 42, batch 8, 128-pixel crops, learning
rate 2e-5 with cosine decay, 10k main iterations. A separate fresh 20k check retrains only A and E. Beta 0.5 and
lambda 0.1 are tested settings, not optima.

Q: Why not resume the 10k checkpoints to 20k? A: The scheduler state was built for 10k; resuming into 20k would reset
the learning rate and confound the comparison.""", "Method")
    rows = [["ID", "Objective", "What it isolates"],
            ["A", "L1", "Matched control"],
            ["B", "SNR-weighted L1", "Noise-aware weighting"],
            ["C", "SNR-weighted L1 + gradient", "Gradient preservation"],
            ["D", "Target-edge-conditioned SNR-weighted L1", "Target-edge conditioning"],
            ["E", "Target-edge-conditioned SNR + gradient", "Combined objective"]]
    table(s, rows, 0.6, 1.5, 12.1, [1.0, 6.2, 4.9], size=14, row_h=0.55)
    text(s, 0.6, 5.4, 12.1, 1.1, "Official LOL_v1.pth · 485 pairs · seed 42 · batch 8 · crop 128 · LR 2e-5 · 10k main runs; separate fresh 20k A/E check.",
         14, INK2)

    # 13 ---------------------------------------------------------------- data/protocol
    s = slide("Data and evaluation protocol", """
SAY: Fine-tuning uses all 485 LOL-v1 training pairs; I did not carve out a holdout because the starting checkpoint
had already been trained on them. External validation is 100 LOL-v2 Synthetic Train pairs chosen after an exact-hash
and perceptual-hash duplicate audit. The two held-out test sets are LOL-v2 Synthetic Test (100) and LOL-v1 Test (15),
used only once after the rule was frozen. LIME, DICM and MEF are no-reference only; ExDark is for detection.
LOL-v2-real is context only because 91 of its 100 test images also occur in LOL-v1 training.

Q: Why an external validation set? A: It is independent of the LOL-v1 training images already seen by the starting model.""", "Protocol")
    rows = [["Split", "Use", "Images", "Note"],
            ["LOL-v1 Train", "Fine-tuning", "485", "All pairs; no post-hoc holdout"],
            ["LOL-v2 Syn Train", "External validation", "100", "Audited for exact / near duplicates"],
            ["LOL-v2 Syn Test", "Held-out", "100", "Used once after freeze"],
            ["LOL-v1 Test", "Held-out", "15", "Used once after freeze"],
            ["LOL-v2 Real", "Context only", "100", "91/100 overlap with LOL-v1 Train"],
            ["LIME / DICM / MEF", "No-reference", "10/69/17", "NIQE where computed"],
            ["ExDark", "Detection", "1200", "Frozen COCO-pretrained YOLOv8m"]]
    table(s, rows, 0.6, 1.45, 12.1, [3.0, 2.9, 1.8, 4.4], size=12, row_h=0.5)
    text(s, 0.6, 6.2, 12.1, 0.5, "Frozen rule: CI above zero AND majority of images AND Holm p < 0.05 (six metrics).", 14, BLUE, True)

    # 14 ---------------------------------------------------------------- baseline results
    s = slide("Baseline benchmark results", """
SAY: Released Retinexformer reproduces the published numbers under our common script. LOL-v2-real is shown only as
benchmark context because of the overlap caveat; it is not independent evidence for models trained on LOL-v1.

Q: Why keep the older baselines? A: They establish that the evaluation pipeline is trustworthy before we interpret
small differences between loss variants.""", "Results")
    rows = [["Method", "LOL-v1 PSNR", "LOL-v2-syn PSNR", "Note"],
            ["Retinexformer (released)", v("Retinexformer", "LOLv1", "psnr", 2),
             v("Retinexformer", "LOLv2-syn", "psnr", 2), "Matches paper (25.16 / 25.67)"],
            ["Retinexformer (my training)", v("Retinexformer (my training)", "LOLv1", "psnr", 2),
             v("Retinexformer (my training)", "LOLv2-syn", "psnr", 2), "Official config, from scratch"],
            ["SCI", v("SCI", "LOLv1", "psnr", 2), v("SCI", "LOLv2-syn", "psnr", 2), "Fast zero-shot"],
            ["Zero-DCE", v("Zero-DCE", "LOLv1", "psnr", 2), v("Zero-DCE", "LOLv2-syn", "psnr", 2), "Non-reference"]]
    table(s, rows, 0.6, 1.6, 12.1, [4.1, 2.4, 2.6, 3.0], size=13, row_h=0.6)
    text(s, 0.6, 5.0, 12.1, 1.0, "LOL-v2-real is excluded from independent interpretation: 91/100 test images occur in LOL-v1 Train.",
         15, BLUE, True)
    text(s, 0.6, 5.55, 12.1, 0.6, "Full qualitative grids and all baselines are in the report tables (Section V).", 14, INK2)

    # 15 ---------------------------------------------------------------- qualitative results
    s = slide("Qualitative results: LOL-v1 examples", """
SAY: This is the qualitative grid from the project's evaluation images: the dark input, Zero-DCE, SCI, Retinexformer
and the fine-tuned SNR run on two LOL-v1 test images. Top row is the input and methods; bottom row shows the same
methods on a second image. Values on the previous slide and in the report are the quantitative evidence; this slide
only illustrates what the outputs look like. The detector result on slide 17 is a reminder that looking better does
not automatically help a machine.

Q: Are these cherry-picked? A: They are the fixed examples used throughout the project's qualitative grids, not
selected after seeing the extension test statistics. The extension-specific map examples are in the report, Fig. 11.""", "Results")
    picture(s, ASSETS / "grid_slides.png", 0.6, 1.4, 12.1, 5.2)
    text(s, 0.6, 6.65, 12.1, 0.3, "Input · Zero-DCE · SCI · Retinexformer · FT SNR-L1 — qualitative illustration, not an evaluation.",
         11, INK2)

    # 15 ---------------------------------------------------------------- protocol findings
    s = slide("Reproducibility and protocol findings", """
SAY: Three findings matter more than small PSNR differences. First, released Retinexformer weights reproduce the paper
to within about 0.01 dB on both paired sets. Second, the released GSAD test script rescales outputs to the
ground-truth mean brightness; that correction is worth several dB and is not available at inference. Third, 91 of the
100 LOL-v2-real test images are also LOL-v1 training images. These checks show why dataset identity and evaluation
protocol must be reported.

Q: What is the fair GSAD number? A: The raw output under our protocol; the corrected number is the authors' protocol only.""", "Results")
    bullets(s, [f"Retinexformer reproduces paper: {v('Retinexformer','LOLv1','psnr',2)} dB LOL-v1, "
                f"{v('Retinexformer','LOLv2-syn','psnr',2)} dB LOL-v2-syn",
                f"GSAD GT-mean correction: {v('GSAD','LOLv1','psnr',2)} → "
                f"{v('GSAD (GT-mean, authors protocol)','LOLv1','psnr',2)} dB on LOL-v1",
                "91/100 LOL-v2-real test images overlap LOL-v1 training images",
                "Common script, no ground truth at test time"], x=0.6, y=1.7, w=7.0, size=16)
    pic = picture(s, ASSETS / "overlap_pair.png", 7.9, 1.7, 4.8, 3.0)
    caption(s, 7.9, 0, 4.8, "LOL-v2-real test (left) = LOL-v1 train (right)", size=11, under=pic)

    # 16 ---------------------------------------------------------------- detection
    s = slide("Downstream object detection (ExDark)", """
SAY: A COCO-pretrained YOLOv8m is applied without adaptation to raw and enhanced ExDark images. Raw images score the
highest mAP50; every enhancer lowers it, mainly through recall. On the 200-image subset the same pattern holds.
This is a zero-shot setup, not a detector fine-tuned on enhanced images; the conclusion is limited to that setup.

Q: Why does enhancement hurt? A: The detector was trained on normal-light images; enhancement changes texture and
statistics in ways that move inputs away from its training distribution.""", "Results")
    rows = [["Input", "mAP50 (1200)", "Input", "mAP50 (200)"],
            ["Raw", f"{float(DET[('raw',)]['mAP50']):.3f}", "Raw", f"{float(DET[('raw_200',)]['mAP50']):.3f}"],
            ["Retinexformer", f"{float(DET[('retinexformer',)]['mAP50']):.3f}", "Retinexformer", f"{float(DET[('retinexformer_200',)]['mAP50']):.3f}"],
            ["SCI", f"{float(DET[('sci',)]['mAP50']):.3f}", "GSAD", f"{float(DET[('gsad_200',)]['mAP50']):.3f}"],
            ["Zero-DCE", f"{float(DET[('zerodce',)]['mAP50']):.3f}", "SCI", f"{float(DET[('sci_200',)]['mAP50']):.3f}"]]
    table(s, rows, 0.6, 1.6, 12.1, [3.0, 3.0, 3.0, 3.1], size=15, row_h=0.6)
    text(s, 0.6, 5.1, 12.1, 1.0, "Frozen COCO-pretrained YOLOv8m; no detector adaptation. Looking better ≠ detecting better.",
         17, BLUE, True)

    # 17 ---------------------------------------------------------------- held-out PSNR
    s = slide("Held-out test: no reliable overall PSNR advantage", """
SAY: The primary contrast is E versus A at 10k, with a rule frozen before the test: bootstrap interval entirely above
zero, a strict majority of image wins, and Holm-adjusted p below 0.05 over six metrics. On LOL-v2-syn test E is
+0.0165 dB with only 46 of 100 wins and Holm p 0.086. On LOL-v1 test the difference is +0.0055 dB with an interval
including zero and Holm p 0.49. The rule fails on both sets, so the honest statement is no reliable PSNR advantage.
The paired plot shows that a minority of large positive changes lifts the mean while most images are near zero or negative.

Q: Why not report the +0.0165 dB as a win? A: Because the majority and multiplicity conditions of the frozen rule fail.""", "Extension")
    picture(s, FIG / "edge_snr_psnr_pairs.png", 0.6, 1.45, 12.1, 3.4)
    rows = [["Dataset", "A PSNR", "E PSNR", "E−A", "Wins", "Holm p"],
            ["LOL-v2-syn test (100)", "16.6090", "16.6255", "+0.0165", "46/100", "0.086"],
            ["LOL-v1 test (15)", "24.3120", "24.3175", "+0.0055", "9/15", "0.49"]]
    table(s, rows, 0.6, 4.9, 12.1, [4.0, 1.7, 1.7, 1.6, 1.6, 1.5], size=12, row_h=0.45)
    text(s, 0.6, 6.45, 12.1, 0.4, "Headline: no reliable overall PSNR advantage for E.", 14, BLUE, True)

    # 18 ---------------------------------------------------------------- diagnostics
    s = slide("What survived, and what regressed", """
SAY: Two secondary results pass the frozen rule in opposite directions. On LOL-v1 test the custom Sobel edge-error
metric is lower for E on all 15 images, about 0.01166 to 0.01161, Holm p 0.00019. It is small, custom, related to the
gradient term and based on 15 images, so it is diagnostic evidence only. On LOL-v2-syn test dark-region SSIM is worse
for E on 79 of 100 images, Holm p 1.4e-8, a real regression. Dark-region PSNR also slightly favours A. A lower edge
error therefore does not imply better overall or dark-region image quality.

Q: Is the edge metric a standard benchmark? A: No, it is our Sobel gradient-magnitude diagnostic; we label it as such.""", "Extension")
    picture(s, FIG / "edge_snr_diag_pairs.png", 0.6, 1.45, 12.1, 3.2)
    rows = [["Diagnostic", "A", "E", "Result", "Holm p"],
            ["LOL-v1 Sobel edge error", "0.01166", "0.01161", "E lower on 15/15", "0.00019"],
            ["LOL-v2-syn dark SSIM", "0.71545", "0.71436", "E worse on 79/100", "1.4e−8"],
            ["LOL-v2-syn dark PSNR", "20.3506", "20.3413", "E worse on 71/100", "0.16"]]
    table(s, rows, 0.6, 4.65, 12.1, [4.2, 1.9, 1.9, 2.6, 1.5], size=12, row_h=0.45)
    text(s, 0.6, 6.35, 12.1, 0.4, "Headline: a better edge-error diagnostic does not imply better overall or dark-region quality.",
         14, BLUE, True)

    # 19 ---------------------------------------------------------------- durability + domain
    s = slide("20k durability and dataset-dependent fine-tuning", """
SAY: Fresh 20k runs of A and E show no PSNR advantage for E: 16.6647 versus 16.6594 on LOL-v2-syn test and 24.4248
versus 24.4223 on LOL-v1 test, both intervals including zero. Descriptive 20k secondary metrics actually favour A on
LOL-v2-syn LPIPS (0.243099 versus 0.243684, E worse on 78 of 100) and dark SSIM. The bigger effect in the study is
fine-tuning itself: relative to the untouched checkpoint, L1 fine-tuning gains 0.4190 dB on LOL-v2-syn test but loses
0.8412 dB on LOL-v1 test. This is a dataset-dependent trade-off, not a general adaptation method.

Q: Did E win anything at 20k? A: Its Sobel edge error stayed lower on all 15 LOL-v1 images; that is the same small custom
diagnostic, not an overall quality gain.""", "Extension")
    picture(s, FIG / "edge_snr_domain_shift.png", 0.6, 1.45, 12.1, 2.9)
    rows = [["View", "LOL-v2-syn test", "LOL-v1 test"],
            ["A / E at 20k", "16.6647 / 16.6594", "24.4248 / 24.4223"],
            ["P → A at 10k", "16.1900 → 16.6090 (+0.4190)", "25.1532 → 24.3120 (−0.8412)"]]
    table(s, rows, 0.6, 4.45, 12.1, [3.2, 4.5, 4.4], size=13, row_h=0.5)
    text(s, 0.6, 6.15, 12.1, 0.6, "Headline: fine-tuning's dataset-dependent shift is much larger than differences among loss variants.",
         14, BLUE, True)

    # 20 ---------------------------------------------------------------- efficiency + TTA
    s = slide("Efficiency and the separate self-ensemble experiment", """
SAY: Speed was measured on one Tesla T4 at 600 by 400. SCI is fastest but low quality; Retinexformer gives the best
quality per millisecond; GSAD is far slower because it runs one network pass per diffusion step. The earlier 8-way
self-ensemble is a SEPARATE, inference-only experiment on the released checkpoint: it raises LOL-v2-syn PSNR from
25.6693 to 25.8269 dB with no retraining, at eight forward passes. It does not validate the new training loss.

Q: Is TTA free? A: No, it costs about eight times inference time; it adds no parameters or training.""", "Results")
    rows = [["Method", "ms / image", "Method", "ms / image"],
            ["SCI", f"{float(SPEED[('SCI (medium)',)]['ms_per_image']):.1f}",
             "LLFormer", f"{float(SPEED[('LLFormer',)]['ms_per_image']):.1f}"],
            ["Zero-DCE", f"{float(SPEED[('Zero-DCE',)]['ms_per_image']):.1f}",
             "GSAD 10 steps", f"{float(SPEED[('GSAD (LOLv2-real weights, 10 sampling steps)',)]['ms_per_image'])/1000:.2f} s"],
            ["Retinexformer", f"{float(SPEED[('Retinexformer',)]['ms_per_image']):.1f}",
             "GSAD 20 steps", f"{float(SPEED[('GSAD (LOLv1 weights, 20 sampling steps)',)]['ms_per_image'])/1000:.2f} s"]]
    table(s, rows, 0.6, 1.55, 12.1, [3.0, 3.0, 3.0, 3.1], size=14, row_h=0.5)
    text(s, 0.6, 4.3, 12.1, 1.0,
         "Separate inference-only result: released Retinexformer 25.6693 → 25.8269 dB on LOL-v2-syn with official 8-way self-ensemble.",
         15, BLUE, True)
    text(s, 0.6, 5.5, 12.1, 0.8, "No retraining, no new parameters; eight geometric passes at test time. Not evidence for the new loss.",
         14, INK2)

    # 21 ---------------------------------------------------------------- limitations
    s = slide("Limitations and lessons", """
SAY: The A–E runs use one seed; LOL-v1 test has only 15 images and LOL-v2-syn test 100. The Sobel diagnostic is custom
and tied to the gradient objective, and the target-edge map needs paired clean targets during training. Edge
conditioning alone did not improve all metrics; dark-region SSIM regressed for E; and the 20k check gave no PSNR
advantage. Detection used a frozen COCO-pretrained model, so conclusions apply to that zero-shot setup. Fine-tuning
results depend on the evaluation dataset.

Q: What would you do next? A: Several seeds, larger and more varied test sets, a noise estimate that ignores edges,
and detectors adapted to enhanced inputs. No further runs were needed to settle the present claim.""", "Discussion")
    bullets(s, ["One seed for A–E; no seed-robustness claim", "LOL-v1 Test: 15 images; LOL-v2-syn Test: 100",
                "Sobel edge error is a custom diagnostic related to the gradient loss",
                "Clean target available during training only",
                "Edge conditioning alone mixed; dark-region SSIM regression; no 20k PSNR gain",
                "Frozen COCO-pretrained detector; zero-shot conclusion only",
                "Fine-tuning interpretation depends on evaluation domain"], x=0.6, y=1.6, w=12.1, size=16)

    # 22 ---------------------------------------------------------------- conclusion
    s = slide("Conclusion / questions", """
SAY: I reproduced Retinexformer and multiple baselines under a shared protocol, exposed benchmark and evaluation
caveats, and showed that visual enhancement does not automatically help a frozen detector. I then tested five matched
fine-tuning objectives, including target-edge-conditioned SNR weighting and gradient preservation. The combined
objective did not meet the frozen criterion for overall PSNR improvement, produced a small custom edge-error
reduction alongside a dark-region SSIM regression, and showed no 20k PSNR advantage. Fine-tuning effects were larger
and dataset-dependent. The contribution is a controlled, reproducible investigation that reports both what improved
and what did not. Thank you.

Q: What is the main contribution? A: Honest evidence: controlled ablations, a frozen test protocol, and negative
results reported with the same clarity as positive diagnostics.""", "Conclusion")
    bullets(s, ["Reproduced Retinexformer + baselines under one protocol",
                "Found GSAD GT-brightness trick and 91/100 LOL-v2-real / LOL-v1 overlap",
                "Raw images best for frozen YOLOv8m on ExDark (mAP50 0.662)",
                "Five matched objectives A–E; frozen held-out test rule",
                "No reliable overall PSNR advantage; small Sobel edge-error gain; dark-SSIM regression",
                "Fine-tuning effect larger and dataset-dependent"], x=0.6, y=1.5, w=12.1, size=17)
    text(s, 0.6, 5.2, 12.1, 0.7,
         "Final line: the main contribution is a controlled, reproducible investigation that reports both what improved and what did not.",
         15, BLUE, True)
    text(s, 0.6, 6.0, 12.1, 0.7, "Thank you — questions?", 28, BLUE, True)

    OUT.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_FILE)
    print(f"wrote {OUT_FILE} ({N[0]} slides)")


if __name__ == "__main__":
    build()
