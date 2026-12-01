"""
Panel-impact revision of the BTP presentation (scripts/make_slides_v2.py).

Keeps the blue/white identity and exports:
    presentation/presentation_final_v2.pptx / .pdf
The previous revised deck (presentation_final_revised.*) is left unchanged.

All numbers are read from results/*.csv, results/edge_snr/final_audit.json, the audit JSON and
run manifests. Speaker notes are embedded and exported with scripts/export_viva_notes_v2.py.
"""

import json
from pathlib import Path

from make_slides import *  # noqa: F403  helpers, colours, data loaders, prs, N, BLANK

OUT_FILE = OUT / "presentation_final_v2.pptx"
GREEN, RED, AMBER = RGBColor(0x16, 0x8A, 0x4A), RGBColor(0xB9, 0x1C, 0x1C), RGBColor(0xB4, 0x53, 0x09)
AUDIT = json.loads((R / "edge_snr" / "final_audit.json").read_text())
VAL_AUDIT = json.loads((R / "val_identity_audit.json").read_text())
MANIFEST = json.loads((R / "edge_snr" / "manifests" / "full" / "A_seed42" / "manifest.json").read_text())


def audit_metric(dataset, metric):
    return next(c for c in AUDIT["primary"][dataset] if c["metric"] == metric)


def audit_dur(dataset, metric):
    return next(c for c in AUDIT["durability"][dataset] if c["metric"] == metric)


def card(s, x, y, w, h, title, body, colour=BLUE, light=LIGHT, size=13):
    box = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid(); box.fill.fore_color.rgb = light
    box.line.color.rgb = colour; box.line.width = Pt(1.2)
    text(s, x + 0.15, y + 0.12, w - 0.3, 0.35, title, 14, colour, True)
    text(s, x + 0.15, y + 0.55, w - 0.3, h - 0.7, body, size, INK2)


def build():
    # 1 ---------------------------------------------------------------- title
    s = prs.slides.add_slide(BLANK); N[0] += 1
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(3.7))
    bg.fill.solid(); bg.fill.fore_color.rgb = BLUE; bg.line.fill.background()
    text(s, 0.8, 0.65, 11.7, 2.1, TITLE, 30, RGBColor(0xFF, 0xFF, 0xFF), bold=True)
    text(s, 0.8, 2.75, 11.6, 0.7,
         "A Reproducibility Study and Controlled Evaluation of\nNoise-Aware and Structure-Aware Fine-Tuning",
         16, RGBColor(0xE8, 0xF1, 0xFD))
    text(s, 0.8, 4.15, 11.5, 1.8,
         f"{STUDENT}   ({ROLL})\nSupervisor: {SUPERVISOR}\nDepartment of Electrical Engineering, IIT Patna", 18, INK)
    s.notes_slide.notes_text_frame.text = (
        "SAY: Low-light enhancement is usually judged by how bright the output looks. I asked three questions: "
        "can the baseline be trusted, does a new structure-aware loss really improve image quality, and does "
        "enhancement help a vision system? The answers are: yes, no reliable overall gain, and no for the tested "
        "frozen detector. The value is the controlled process behind those answers.")

    # 2 ---------------------------------------------------------------- three questions / answers
    s = slide("Three questions, three answers", """
SAY: First, can the baseline be trusted? The released Retinexformer checkpoint reproduces the published PSNR under
my common evaluation script. Second, did the new edge-conditioned objective improve overall enhancement? No reliable
overall PSNR advantage was established; a small custom edge diagnostic improved but dark-region SSIM regressed.
Third, does enhancement help a detector? For the tested frozen COCO-pretrained YOLOv8m on ExDark, raw images were best.

Q: What is the contribution if the method did not win? A: A controlled, reproducible evaluation with personal
implementations, an audited protocol, a frozen decision rule and honest positive/negative findings.""", "Overview")
    rows = [
        ("1. Can the baseline be trusted?", f"YES — released Retinexformer: {v('Retinexformer','LOLv1','psnr',2)} dB LOL-v1 "
         f"vs 25.16 reported; {v('Retinexformer','LOLv2-syn','psnr',2)} dB LOL-v2-syn vs 25.67 reported.", GREEN),
        ("2. Did the edge-conditioned loss improve overall quality?",
         "NO RELIABLE GAIN — five matched objectives A–E; E fails the frozen PSNR rule on both held-out sets; "
         "small Sobel edge-error gain, dark-SSIM regression.", RED),
        ("3. Does enhancement help the tested detector?",
         f"NO — raw ExDark images score highest (mAP50 {float(DET[('raw',)]['mAP50']):.3f}) with the frozen COCO-pretrained YOLOv8m.", AMBER),
    ]
    for i, (q, a, col) in enumerate(rows):
        y = 1.45 + i * 1.55
        card(s, 0.6, y, 12.1, 1.35, q, a, colour=col, size=15)
    text(s, 0.6, 6.25, 12.1, 0.55,
         "Contribution: a controlled, reproducible evaluation — not a claim that every proposed change improves every metric.",
         15, BLUE, True)

    # 3 ---------------------------------------------------------------- motivation
    s = slide("Motivation: signal, noise and structure", """
SAY: Low illumination reduces the visible signal. The sensor noise is then large relative to that signal, so
brightening amplifies noise as well. Enhancement also changes edges, texture and colour, not just brightness.

Q: Why not just apply a gain? A: The darkest pixels have the lowest signal-to-noise ratio, so a gain makes them the
noisiest part of the output.""", "Motivation")
    picture(s, ASSETS / "before_after.png", 0.6, 1.6, 8.3, 4.2)
    bullets(s, ["Low illumination reduces visible signal", "Noise becomes prominent relative to signal",
                "Enhancement alters edges, texture and colour — not just brightness"], x=9.1, y=1.9, w=3.7, size=16)

    # 4 ---------------------------------------------------------------- problem demo
    s = slide("Why ×6 brightness is not enhancement", """
SAY: The same crop is shown three ways with identical crop boundaries and display range. The first panel is a simple
six-times multiplication of the raw pixels, not a trained method. It amplifies noise and leaves a colour cast. Zero-DCE
and the ground truth show what a learned method and the reference look like. The local residual used later as a noise
proxy responds to both corruption and real texture.

Q: Is ×6 a baseline method? A: No. It is a diagnostic showing what naive amplification does.""", "Motivation")
    picture(s, ASSETS / "noise_zoom.png", 0.6, 1.5, 12.1, 3.2)
    text(s, 0.6, 4.85, 12.1, 0.5, "Input ×6 (simple brightness multiplication)   |   Zero-DCE   |   Ground truth — same crop, same display range",
         14, INK2, align=PP_ALIGN.CENTER)
    card(s, 0.6, 5.45, 3.8, 1.1, "Noise", "Amplified with the signal", colour=RED)
    card(s, 4.6, 5.45, 3.8, 1.1, "Colour", "Cast remains or worsens", colour=AMBER)
    card(s, 8.6, 5.45, 3.8, 1.1, "Detail", "Texture can be distorted", colour=BLUE)

    # 5 ---------------------------------------------------------------- field evolution
    s = slide("How the field evolved", """
SAY: Classical histogram and Retinex methods, supervised CNNs, zero-shot methods, transformers and diffusion models
each made a different trade-off. This is a map of the field, not a claim that any family has only one limitation.
Author-year and reference numbers are on the slide and full entries are in the report.

Q: Where does this project sit? A: In the transformer line, testing a training-loss modification rather than a new
architecture.""", "Context")
    rows = [["Family", "Representative methods", "Reference", "Main idea"],
            ["Classical / Retinex", "HE, CLAHE, gamma, LIME", "[3], [4]", "Histogram / illumination priors"],
            ["Supervised CNN", "LLNet, Retinex-Net, KinD, MIRNet", "[10]–[14]", "Learn paired mappings"],
            ["Zero-shot", "EnlightenGAN, Zero-DCE, RUAS, SCI", "[15], [16]", "Non-reference losses"],
            ["Transformer", "SNR-Aware, LLFormer, Retinexformer", "[5]–[7]", "Attention + noise/illumination cues"],
            ["Diffusion", "GSAD, Diff-Retinex", "[8], [9]", "Iterative denoising"],
            ["Recent guidance", "SG-LLIE, LASGformer, FFTFormer, RemDiNet", "[24]–[28]", "Structure / frequency / saliency"]]
    table(s, rows, 0.6, 1.5, 12.1, [2.7, 4.3, 1.9, 3.2], size=12, row_h=0.58)
    text(s, 0.6, 6.4, 12.1, 0.35, "References follow the report bibliography (IEEEtran numbering).", 11, INK2)

    # 6 ---------------------------------------------------------------- recent research
    s = slide("Recent research: what is already explored", """
SAY: These papers are literature context, not methods I reproduce or outperform. Architecture-level guidance includes
Dong et al.'s SG-LLIE, Zhou et al.'s dual-stream transformer and Pei et al.'s FFTFormer. Loss/feature-level guidance
includes Fan et al.'s LASGformer, Ul Abideen et al.'s RemDiNet and Huang et al.'s DePDiff. Because SNR plus structure
or content guidance already exists, this project does not claim broad novelty. It asks a narrower question about a
target-edge-conditioned training weight in an unchanged Retinexformer pipeline.

Q: Are these compared numerically? A: No. They bound the novelty claim only.""", "Context")
    rows = [["Paper", "Level", "Relevant idea", "Ref"],
            ["Dong et al., CVPRW 2025 (SG-LLIE)", "Architecture", "Illumination-invariant edge priors", "[24]"],
            ["Zhou et al., TOMM 2025", "Architecture", "Separate enhancement / structure streams", "[27]"],
            ["Pei et al., KBS 2025 (FFTFormer)", "Architecture", "Spatial attention + FFT feature fusion", "[26]"],
            ["Fan et al., CVIU 2025 (LASGformer)", "Feature / loss", "Brightness attention + gradient guidance", "[25]"],
            ["Ul Abideen et al., PR 2026 (RemDiNet)", "Feature / loss", "SNR reliability + saliency", "[28]"],
            ["Huang et al., TCSVT 2025 (DePDiff)", "Diffusion", "Reference-faithful detail", "[29]"]]
    table(s, rows, 0.6, 1.45, 12.1, [4.3, 2.0, 4.6, 1.2], size=11.5, row_h=0.58)
    text(s, 0.6, 6.35, 12.1, 0.4, "No direct quantitative comparison is claimed; publication details follow the report bibliography.", 11, INK2)

    # 7 ---------------------------------------------------------------- questions + personal work
    s = slide("Research questions and my implementation", """
SAY: On the left are the three research questions. On the right is what I personally implemented. I reproduced the
released Retinexformer evaluation pipeline, compared baseline families, implemented the SNR and target-edge-conditioned
loss variants without changing the architecture, built the overlap-audited external validation and matched A–E runs,
and wrote the per-image evaluation and diagnostic visualisation code. I use 'implemented' and 'investigated', not
'invented' or 'novel architecture'.

Q: Did you change the model? A: No. The architecture and parameter count are unchanged; only the training loss differs.""", "Contribution")
    card(s, 0.6, 1.5, 5.7, 4.9, "Research questions",
         "1. Can target-edge information alter SNR-based reconstruction weighting?\n\n"
         "2. Does an explicit gradient term improve a structural diagnostic without helping or harming other metrics?\n\n"
         "3. Does enhancement help a frozen downstream detector?", colour=BLUE, size=14)
    card(s, 6.6, 1.5, 6.1, 4.9, "What I implemented",
         "• Reproduced the released Retinexformer evaluation pipeline and baseline families.\n\n"
         "• Implemented SNR-weighted and target-edge-conditioned losses; model architecture fixed.\n\n"
         "• Built the overlap-audited external validation and matched A–E pipeline.\n\n"
         "• Implemented per-image evaluation, diagnostic maps and frozen-detector evaluation.", colour=GREEN, size=13)

    # 8 ---------------------------------------------------------------- Retinex decomposition
    s = slide("Retinex model: a useful decomposition", """
SAY: Retinex models the observed image as reflectance times illumination. Reflectance is the true surface colour,
illumination is the light falling on the scene. This decomposition is useful for designing enhancement methods but
is not a perfectly identifiable physical separation in every real image.

Q: Why is division risky? A: A small illumination estimate amplifies both signal and noise when dividing.""", "Background")
    picture(s, FIG / "decomposition_diagram.png", 0.7, 1.5, 12.0, 3.6)
    text(s, 0.8, 5.4, 11.8, 1.1,
         "Observed = reflectance ⊙ illumination. Enhancement estimates illumination and replaces it with a brighter one; "
         "noise and compression artefacts contaminate the observed image.", 16, INK2)

    # 9 ---------------------------------------------------------------- Retinexformer
    s = slide("Retinexformer: three numbered stages", """
SAY: Stage one estimates illumination. Stage two produces an initial light-up image that can still be noisy. Stage
three uses an illumination-guided transformer to restore the corruption. Channel-wise attention keeps computation
practical. Illumination awareness is not the same as explicit noise estimation; that gap motivated the SNR study.

Q: Why channel attention? A: Pixel-wise attention would build an N by N matrix; channel attention scales linearly
with the number of pixels.""", "Background")
    picture(s, FIG / "architecture.png", 0.6, 1.45, 8.2, 5.1)
    for i, (title, body) in enumerate([
        ("1. Illumination estimation", "Light-up features from the dark input."),
        ("2. Initial light-up", "I·L + I; still noisy."),
        ("3. IGT restoration", "Illumination-guided transformer removes corruption."),
    ]):
        card(s, 9.0, 1.6 + i * 1.65, 3.7, 1.45, title, body, colour=BLUE, size=12)
    text(s, 9.0, 6.55, 3.7, 0.3, "≈1.61 M parameters in the project configuration.", 10, INK2)

    # 10 ---------------------------------------------------------------- SNR proxy
    s = slide("Existing SNR loss: a local residual proxy", """
SAY: These are actual maps from one project image. The grayscale value g is compared with a five-by-five local mean;
the absolute residual n is a proxy for local corruption, not a measured sensor-noise map. SNR rank is computed inside
each image and the weights are normalized to mean one. The residual also responds to genuine edges and texture.
The earlier dark-region result was a separate 15-image exploratory experiment and did not generalise in the extension.

Q: Is the noise map ground truth? A: No. It is a proxy computed from the input without gradients.""", "Method")
    picture(s, FIG / "snr_proxy_panels.png", 0.6, 1.45, 12.1, 2.9)
    text(s, 0.7, 4.45, 12.0, 0.7,
         "g = Gray(I)   ·   b = 5×5 mean(g)   ·   n = |g − b|   ·   S = b / (n + ε)   ·   r = rank(S)   ·   w = 1 + α(1 − r), mean(w)=1",
         15, BLUE, True, align=PP_ALIGN.CENTER)
    card(s, 0.6, 5.4, 12.1, 1.2, "Scope of the earlier result",
         "Separate exploratory experiment: dark-30% PSNR 24.89 → 24.91 dB, 13/15 LOL-v1 image wins (p = 0.004). "
         "Not reproduced as a general effect in the extension.", colour=AMBER, size=13)

    # 11 ---------------------------------------------------------------- extension maps
    s = slide("Extension: target-edge-conditioned SNR weighting", """
SAY: The clean target provides a Sobel edge score during training only. It reduces the extra SNR weight at confident
clean edges through beta, and the gradient term compares prediction and target gradients. The dashed boundary marks
training-only signals: the edge map and weight map are never inputs to Retinexformer at inference. We call this
target-edge-conditioned SNR weighting, not an improved input-noise estimator.

Q: Is this data leakage? A: No. The target is a supervised training signal, as in any reconstruction loss; it is
absent from the inference graph.""", "Method")
    picture(s, FIG / "ext_map_panels.png", 0.6, 1.5, 12.1, 2.9)
    text(s, 0.7, 4.55, 12.0, 0.75,
         "w_raw = 1 + α(1 − r_SNR)(1 − β e_target), normalized to mean 1   ·   L_total = L_edge-SNR + λ_grad L_grad",
         15, BLUE, True, align=PP_ALIGN.CENTER)
    card(s, 0.6, 5.4, 12.1, 1.3, "Training-only boundary",
         "Clean-target Sobel map and resulting weight map exist only during paired training; no architecture changes, "
         "no new parameters, no target at inference.", colour=RED, size=13)

    # 12 ---------------------------------------------------------------- A-E matrix
    s = slide("A–E: five matched objectives", """
SAY: A is L1, B is SNR-weighted L1, C adds gradient preservation, D is target-edge-conditioned SNR, and E combines the
two factors. The settings come from the final run configs: alpha 1, beta 0.5 for D/E, lambda 0.1 for C/E, 10k
iterations from the same released checkpoint. A separate fresh 20k A/E check uses the same recipe with a longer budget.

Q: Are beta and lambda optimal? A: No. They are experimental settings fixed after a pilot, not optima.""", "Method")
    rows = [["ID", "Objective", "Factor isolated", "α", "β", "λ_grad"],
            ["A", "L1", "Matched control", "1.0", "0", "0"],
            ["B", "SNR-weighted L1", "Noise-aware weighting", "1.0", "0", "0"],
            ["C", "SNR-weighted L1 + gradient", "Gradient preservation", "1.0", "0", "0.1"],
            ["D", "Target-edge-conditioned SNR-weighted L1", "Edge conditioning", "1.0", "0.5", "0"],
            ["E", "Target-edge-conditioned SNR + gradient", "Combined", "1.0", "0.5", "0.1"]]
    table(s, rows, 0.6, 1.5, 12.1, [0.8, 5.4, 3.4, 0.9, 0.8, 1.0], size=12, row_h=0.55)
    text(s, 0.6, 5.2, 12.1, 0.55,
         "Official LOL_v1.pth · 485 training pairs · seed 42 · batch 8 · 128×128 crops · LR 2e−5 cosine · 10k iterations.",
         14, BLUE, True)
    text(s, 0.6, 5.9, 12.1, 0.75,
         "Separate durability experiment: A and E retrained from scratch at 20k; all other settings unchanged. "
         "Same shared schedule hash across A–E (see Appendix A).", 13, INK2)

    # 13 ---------------------------------------------------------------- data protocol
    s = slide("Data protocol and overlap audit", """
SAY: All 485 LOL-v1 training pairs were retained; I did not take a holdout from them because the starting checkpoint
had already seen that set. External validation came from the 900-pair LOL-v2-syn training pool: 130 conflicted with
test sets under exact-hash or perceptual-hash auditing, leaving 770 clean candidates, from which 100 were fixed.
The two held-out test sets were used only once after the rule was frozen.

Q: Why not use LOL-v2-real as a test? A: 91 of its 100 test images also occur in LOL-v1 training.""", "Protocol")
    rows = [["Split", "Use", "Images", "Note"],
            ["LOL-v1 Train", "Fine-tuning", "485", "All pairs; no post-hoc holdout"],
            ["LOL-v2 Syn Train", "External validation source", "900", "Audit pool"],
            ["LOL-v2 Syn Test", "Held-out", "100", "Used once after freeze"],
            ["LOL-v1 Test", "Held-out", "15", "Used once after freeze"],
            ["LOL-v2 Real", "Context only", "100", "91/100 overlap with LOL-v1 Train"],
            ["LIME / DICM / MEF", "No-reference", "10/69/17", "NIQE where computed"],
            ["ExDark", "Detection", "1200", "Frozen COCO-pretrained YOLOv8m"]]
    table(s, rows, 0.6, 1.45, 8.2, [2.8, 2.6, 1.2, 1.6], size=11, row_h=0.52)
    strip = [("900", "syn-train candidates"), ("130", "excluded conflicts"),
             ("770", "clean candidates"), ("100", "fixed validation")]
    for i, (num, lab) in enumerate(strip):
        x = 9.1 + (i % 2) * 1.9
        y = 1.6 + (i // 2) * 1.8
        text(s, x, y, 1.8, 0.6, num, 26, BLUE, True, PP_ALIGN.CENTER)
        text(s, x, y + 0.65, 1.8, 0.8, lab, 10, INK2, align=PP_ALIGN.CENTER)
    card(s, 9.0, 5.25, 3.7, 1.5, "Frozen rule",
         "CI above zero AND majority of per-image wins AND Holm-adjusted p < 0.05 across the pre-specified metric family.",
         colour=BLUE, size=11)

    # 14 ---------------------------------------------------------------- selected baselines
    s = slide("Selected baseline results", """
SAY: These are the released Retinexformer and selected baselines under the common script. The released checkpoint
matches the paper closely, which is the trust anchor for the rest of the study. The complete baseline comparison is
in the report. 'Retinexformer retrained from scratch' is a separate experiment from the A–E fine-tuning study.

Q: Why show only selected rows? A: The full eight-baseline comparison is in the report; these rows establish the
reproduction and the range of baselines.""", "Results")
    base = [("Retinexformer (released)", "Retinexformer", "Matches paper [7]"),
            ("Retinexformer retrained from scratch (official recipe)", "Retinexformer (my training)", "Separate experiment"),
            ("LLFormer (cross-dataset weights)", "LLFormer (LOLv1 weights - cross-dataset)", "[6]"),
            ("SNR-Aware (released)", "SNR-Aware (released)", "[5]"),
            ("GSAD (raw output)", "GSAD", "[8]"),
            ("SCI", "SCI", "[16]"),
            ("Zero-DCE", "Zero-DCE", "[15]"),
            ("Input (no enhancement)", "Input", "Reference")]
    rows = [["Method", "LOL-v1 PSNR ↑", "LOL-v2-syn PSNR ↑", "Ref / note"]]
    for label, key, note in base:
        p1 = v(key, "LOLv1", "psnr", 2) if (key, "LOLv1") in RES else "–"
        p2 = v(key, "LOLv2-syn", "psnr", 2) if (key, "LOLv2-syn") in RES else "–"
        rows.append([label, p1, p2, note])
    table(s, rows, 0.6, 1.4, 12.1, [5.0, 2.2, 2.5, 2.4], size=11.5, row_h=0.53)
    text(s, 0.6, 6.5, 12.1, 0.35, "Full baseline tables and no-reference metrics are in the report (Section V).", 11, INK2)

    # 15 ---------------------------------------------------------------- qualitative A/E
    s = slide("Qualitative outputs: three transparent cases", """
SAY: I selected these three LOL-v1 images by the paired per-image PSNR difference: the largest E−A gain, the median
case and the largest E−A loss. They were not chosen because they look good. Columns are input, released Retinexformer,
A (L1 fine-tuned), E (edge-conditioned + gradient) and ground truth, with identical crop boundaries and display
range. This is qualitative illustration; the per-image statistics are the evidence.

Q: Does E look better? A: The images are very similar. That matches the small metric differences.""", "Results")
    picture(s, FIG / "qualitative_ae.png", 0.6, 1.35, 12.1, 5.4)

    # 16 ---------------------------------------------------------------- protocol findings
    s = slide("Reproducibility and protocol findings", """
SAY: The released checkpoint reproduces the published result under my pipeline. I also found that GSAD's released
evaluation script applies a ground-truth-dependent brightness rescaling using reference-image statistics, which is
not available at deployment time; the raw output is the valid inference-time result. Finally, 91 of the 100 LOL-v2-real
test images are identical to LOL-v1 training images. These are evaluation-protocol findings, not accusations about
author intent.

Q: What is the fair GSAD number? A: The raw output under our protocol; the corrected number is the authors' protocol only.""", "Results")
    bullets(s, [f"Retinexformer reproduces paper: {v('Retinexformer','LOLv1','psnr',2)} dB LOL-v1, "
                f"{v('Retinexformer','LOLv2-syn','psnr',2)} dB LOL-v2-syn",
                f"GSAD ground-truth-dependent brightness rescaling: {v('GSAD','LOLv1','psnr',2)} → "
                f"{v('GSAD (GT-mean, authors protocol)','LOLv1','psnr',2)} dB on LOL-v1",
                "91/100 LOL-v2-real test images overlap LOL-v1 training images",
                "Common script; no reference statistics at test time"], x=0.6, y=1.7, w=6.9, size=15)
    pic = picture(s, ASSETS / "overlap_pair.png", 7.7, 1.7, 5.0, 3.6)
    caption(s, 7.7, 0, 5.0, "00771.png (LOL-v2-real test) = 771.png (LOL-v1 train)", size=11, under=pic)

    # 17 ---------------------------------------------------------------- detection
    s = slide("Does enhancement help this frozen detector on ExDark?", """
SAY: The detector is a COCO-pretrained YOLOv8m with frozen weights; ExDark's twelve classes are mapped to supported
COCO categories and the other classes are ignored. Raw images score the highest mAP50, and recall drops after
enhancement. The 200-image diffusion subset is labelled separately. This conclusion is specific to this detector and
this zero-shot protocol, not all vision models.

Q: Why include recall? A: Much of the degradation appeared through recall, not just precision.""", "Results")
    rows = [["Input (1200 images)", "mAP50 ↑", "Recall ↑", "Input (200 images)", "mAP50 ↑"],
            ["Raw", f"{float(DET[('raw',)]['mAP50']):.3f}", f"{float(DET[('raw',)]['recall']):.3f}",
             "Raw", f"{float(DET[('raw_200',)]['mAP50']):.3f}"],
            ["Retinexformer", f"{float(DET[('retinexformer',)]['mAP50']):.3f}", f"{float(DET[('retinexformer',)]['recall']):.3f}",
             "Retinexformer", f"{float(DET[('retinexformer_200',)]['mAP50']):.3f}"],
            ["SCI", f"{float(DET[('sci',)]['mAP50']):.3f}", f"{float(DET[('sci',)]['recall']):.3f}",
             "GSAD", f"{float(DET[('gsad_200',)]['mAP50']):.3f}"],
            ["Zero-DCE", f"{float(DET[('zerodce',)]['mAP50']):.3f}", f"{float(DET[('zerodce',)]['recall']):.3f}",
             "SCI", f"{float(DET[('sci_200',)]['mAP50']):.3f}"]]
    table(s, rows, 0.6, 1.45, 12.1, [3.3, 1.9, 1.9, 3.2, 1.8], size=12, row_h=0.55)
    card(s, 0.6, 4.8, 12.1, 1.7, "Scope of this claim",
         "COCO-pretrained YOLOv8m, frozen weights, no detector retraining; ExDark labels mapped to supported COCO "
         "classes. The result applies to this detector/dataset protocol only.", colour=AMBER, size=13)

    # 18 ---------------------------------------------------------------- held-out PSNR
    syn = audit_metric("LOLv2-syn-test", "psnr")
    v1 = audit_metric("LOLv1-test", "psnr")
    s = slide("The combined loss did not pass the frozen PSNR rule", """
SAY: On LOL-v2-syn test E's mean PSNR is +0.0165 dB higher and the bootstrap interval is above zero, but E wins only
46 of 100 images and the Holm-adjusted p is 0.086, so the rule fails. On LOL-v1 test the interval includes zero and
Holm p is 0.49. The paired plots show most images close to zero with a few large positive changes lifting the mean.
This is why a positive mean alone is not a win.

Q: Why require a majority as well as a CI? A: We pre-registered it to avoid a mean driven by a few images being
presented as a general improvement.""", "Extension")
    picture(s, FIG / "edge_snr_psnr_pairs.png", 0.6, 1.35, 12.1, 3.8)
    rows = [["Dataset", "A PSNR", "E PSNR", "E−A", "95% CI", "Wins", "Holm p", "Rule"],
            ["LOL-v2-syn (100)", "16.6090", "16.6255", "+0.0165", "[+0.0044,+0.0311]", "46/100", "0.086", "FAIL"],
            ["LOL-v1 (15)", "24.3120", "24.3175", "+0.0055", "[−0.0095,+0.0200]", "9/15", "0.49", "FAIL"]]
    table(s, rows, 0.6, 5.2, 12.1, [2.6, 1.5, 1.5, 1.3, 2.6, 1.2, 1.0, 0.8], size=11, row_h=0.45)
    text(s, 0.6, 6.65, 12.1, 0.3,
         "Paired bootstrap CI (10,000 resamples); Holm correction over the six pre-specified metrics.", 10, INK2)

    # 19 ---------------------------------------------------------------- diagnostics
    ss = audit_metric("LOLv2-syn-test", "dark_ssim")
    dp = audit_metric("LOLv2-syn-test", "dark_psnr")
    ee = audit_metric("LOLv1-test", "edge_error")
    s = slide("One small gain, one regression, one null", """
SAY: First, a small positive diagnostic: the custom Sobel edge error is lower for E on all 15 LOL-v1 test images,
about 0.01166 to 0.01161, Holm p 0.00019. It is related to the gradient loss and is not a standard perceptual
benchmark. Second, a regression: dark-region SSIM is worse for E on 79 of 100 LOL-v2-syn test images, Holm p 1.4e−8.
Third, dark-region PSNR difference is small and does not pass the adjusted test. These outcomes do not rank the
methods the same way.

Q: Does better edge error prove perceptual improvement? A: No. It is a diagnostic tied to the objective.""", "Extension")
    card(s, 0.6, 1.5, 3.9, 3.9, "SMALL POSITIVE DIAGNOSTIC",
         f"Sobel edge error (custom), LOL-v1 test, n=15\nA {ee['mean_ref']:.5f} → E {ee['mean_new']:.5f}\n"
         f"E lower on 15/15; mean {ee['mean_diff']:+.6f}\nHolm p = {ee['p_holm']:.5f}",
         colour=GREEN, size=13)
    card(s, 4.7, 1.5, 3.9, 3.9, "REGRESSION",
         f"Dark-region SSIM, LOL-v2-syn test, n=100\nA {ss['mean_ref']:.5f} → E {ss['mean_new']:.5f}\n"
         f"E worse on 79/100; mean {ss['mean_diff']:+.6f}\nHolm p = {ss['p_holm']:.1e}",
         colour=RED, size=13)
    card(s, 8.8, 1.5, 3.9, 3.9, "NO ESTABLISHED CHANGE",
         f"Dark-region PSNR, LOL-v2-syn test, n=100\nA {dp['mean_ref']:.4f} → E {dp['mean_new']:.4f}\n"
         f"mean {dp['mean_diff']:+.4f} dB\nHolm p = {dp['p_holm']:.3f} (not significant)",
         colour=AMBER, size=13)
    text(s, 0.6, 5.7, 12.1, 0.9,
         "Sobel edge error is a custom gradient-magnitude diagnostic, not a standard perceptual metric. "
         "Dark metrics use the darkest 30% of the input.", 13, INK2)

    # 20 ---------------------------------------------------------------- durability + domain effect
    dsyn = audit_dur("LOLv2-syn-test", "psnr")
    dv1 = audit_dur("LOLv1-test", "psnr")
    s = slide("20k: no PSNR durability gain; fine-tuning dominates", """
SAY: The fresh 20k A/E check shows no meaningful PSNR advantage for E on either test set. The larger effect in the
study is the fine-tuning recipe itself: relative to the released checkpoint, L1 fine-tuning gains 0.4190 dB on
LOL-v2-syn test but loses 0.8412 dB on LOL-v1 test. This is a single-seed observation for a particular checkpoint,
optimizer and schedule, not a universal domain-adaptation claim.

Q: Did E win anything at 20k? A: Its Sobel edge error stayed lower on all 15 LOL-v1 images; the same small custom
diagnostic, not an overall gain.""", "Extension")
    rows = [["20k A/E PSNR", "A", "E", "E−A", "95% CI"],
            ["LOL-v2-syn test", f"{dsyn['mean_ref']:.4f}", f"{dsyn['mean_new']:.4f}",
             f"{dsyn['mean_diff']:+.4f}", f"[{dsyn['ci95'][0]:+.4f},{dsyn['ci95'][1]:+.4f}]"],
            ["LOL-v1 test", f"{dv1['mean_ref']:.4f}", f"{dv1['mean_new']:.4f}",
             f"{dv1['mean_diff']:+.4f}", f"[{dv1['ci95'][0]:+.4f},{dv1['ci95'][1]:+.4f}]"]]
    table(s, rows, 0.6, 1.45, 12.1, [3.6, 2.1, 2.1, 2.1, 2.2], size=12, row_h=0.55)
    rows2 = [["P → A at 10k", "Released P", "A (L1 fine-tuned)", "Change"],
             ["LOL-v2-syn test", "16.1900", "16.6090", "+0.4190 dB (71/100 better)"],
             ["LOL-v1 test", "25.1532", "24.3120", "−0.8412 dB (11/15 worse)"]]
    table(s, rows2, 0.6, 3.7, 12.1, [3.2, 2.4, 3.0, 3.5], size=12, row_h=0.55)
    card(s, 0.6, 5.7, 12.1, 1.0, "Interpretation",
         "Dataset-dependent effect of the fine-tuning recipe under one seed and one checkpoint; no general adaptation method is claimed.",
         colour=AMBER, size=13)

    # 21 ---------------------------------------------------------------- efficiency + TTA
    s = slide("Runtime, and a separate inference-only gain", """
SAY: The runtime chart uses a log scale because diffusion takes seconds per image while CNN and transformer methods
take milliseconds. The side box is a separate experiment: the official 8-way self-ensemble on the unchanged released
checkpoint raises LOL-v2-syn PSNR by 0.1576 dB at eight forward passes. It is unrelated to the A–E loss study and is
not evidence for the new loss.

Q: Is self-ensemble free? A: No. It costs about eight times inference time and adds no parameters or training.""", "Results")
    picture(s, FIG / "speed_chart.png", 0.6, 1.5, 7.6, 4.6)
    card(s, 8.5, 1.5, 4.2, 4.6, "SEPARATE INFERENCE-ONLY EXPERIMENT",
         "Official 8-way self-ensemble on the released Retinexformer:\n\n"
         "LOL-v2-syn PSNR 25.6693 → 25.8269 dB (+0.1576).\n\n"
         "Eight geometric passes; no retraining; no new parameters.\n\n"
         "Not evidence for the A–E loss study.", colour=BLUE, size=13)

    # 22 ---------------------------------------------------------------- limitations two columns
    s = slide("What the evidence supports — and what it does not", """
SAY: On the left are conclusions the experiments support. On the right are claims they do not support. The custom
edge diagnostic is related to the gradient objective; A–E used one seed; the detector was frozen and COCO-pretrained;
and fine-tuning effects differed by evaluation dataset. LOL-v2-real is excluded from independent claims because of
the 91/100 overlap.

Q: What would you do with more time? A: Several seeds, larger real-paired validation, better noise models, independent
structural metrics and joint detector adaptation as a separate question.""", "Discussion")
    card(s, 0.6, 1.5, 5.9, 5.0, "SUPPORTED BY EVIDENCE",
         "• Retinexformer reproduction under the common pipeline.\n\n"
         "• Gradient loss reduces the held-out custom Sobel diagnostic.\n\n"
         "• Fine-tuning effects are dataset-dependent.\n\n"
         "• The frozen detector performed best on raw inputs here.\n\n"
         "• Dark-region SSIM regression is real and reported.", colour=GREEN, size=13)
    card(s, 6.8, 1.5, 5.9, 5.0, "NOT SUPPORTED",
         "• Reliable overall PSNR gain from E.\n\n"
         "• Improved dark-region quality.\n\n"
         "• Seed robustness (one seed for A–E).\n\n"
         "• General claims about all detectors or real cameras.\n\n"
         "• Sobel edge error proving perceptual improvement.\n\n"
         "• LOL-v2-real as independent evidence (91/100 overlap).", colour=RED, size=13)

    # 23 ---------------------------------------------------------------- conclusion
    s = slide("Conclusion", """
SAY: Three takeaways. One, the released Retinexformer checkpoint closely matches the paper under my pipeline. Two,
the controlled loss study found no overall PSNR advantage for target-edge conditioning; gradient loss improved a
related edge diagnostic while dark-region SSIM regressed. Three, enhancement did not improve the tested frozen
YOLOv8m detector, and fine-tuning effects varied by evaluation dataset. The value of the study is the controlled,
reproducible account of where these measures agree and where they do not.

Q: What is the original contribution? A: The controlled investigation and its honest negative result, not a winning
architecture.""", "Conclusion")
    items = [("1. Reproducibility", "Released checkpoint closely matches published values under the common pipeline."),
             ("2. Controlled loss study", "No overall PSNR advantage for E; small Sobel gain; dark-SSIM regression."),
             ("3. Task relevance", "No gain for the tested frozen YOLOv8m; fine-tuning effects vary by dataset.")]
    for i, (t, b) in enumerate(items):
        card(s, 0.6, 1.5 + i * 1.5, 12.1, 1.3, t, b, colour=BLUE, size=14)
    text(s, 0.6, 6.15, 12.1, 0.75,
         "The value of this study is a controlled, reproducible account of where enhancement, structural diagnostics "
         "and downstream performance agree — and where they do not.", 15, BLUE, True)

    # ---------------------------------------------------------------- appendices
    s = slide("Appendix A — exact A–E settings", """
SAY: These are the settings from the final run manifests. All A–E runs share the same initialization hash and the
same deterministic sampling schedule hash; the 20k A/E check shares the initialization but has its own schedule.
Full manifest files are in the repository, not in the slides.""", "Appendix")
    rows = [["Item", "Value"],
            ["Initial checkpoint SHA256 (short)", MANIFEST["checkpoint_sha256"][:12] + "… (full in manifest)"],
            ["A–E schedule SHA256 (short)", MANIFEST["schedule_sha256"][:12] + "… (all five identical)"],
            ["Training data", "485 LOL-v1 Train pairs; seed 42; batch 8; crop 128×128"],
            ["Optimizer / LR", "Adam; 2e−5 cosine decay; 10k iterations"],
            ["Loss coefficients", "α = 1.0; β = 0 (A–C), 0.5 (D,E); λ_grad = 0 (A,B,D), 0.1 (C,E)"],
            ["External validation", "100 audited LOL-v2-syn Train pairs"],
            ["Durability", "Fresh A/E at 20k, same initialization and recipe"]]
    table(s, rows, 0.6, 1.5, 12.1, [4.2, 7.9], size=12, row_h=0.6)

    s = slide("Appendix B — statistical decision rule", """
SAY: For each metric we paired images by filename and computed the per-image difference E minus A. The confidence
interval is a bootstrap over those paired differences with 10,000 resamples. We counted per-image wins and applied
Holm correction across the six pre-specified metrics. A positive mean alone was insufficient: the interval had to be
above zero, E had to win a strict majority, and the adjusted p had to be below 0.05. The rule failed on both test sets.

Q: Why bootstrap rather than a t interval? A: It follows the project's pre-written analysis script and makes no
normality assumption.""", "Appendix")
    rows = [["Step", "Definition"],
            ["Pairing", "Exact image filename join between A and E per-image CSVs"],
            ["Difference", "d_i = E_i − A_i for every image i"],
            ["Confidence interval", "Percentile bootstrap of mean(d), 10,000 resamples, seed 42"],
            ["Win count", "Strict majority of images with d_i > 0"],
            ["Multiplicity", "Holm correction over six pre-specified metrics"],
            ["Decision", "CI > 0 AND majority AND Holm p < 0.05; otherwise no detectable difference"]]
    table(s, rows, 0.6, 1.5, 12.1, [3.6, 8.5], size=12, row_h=0.62)
    text(s, 0.6, 6.3, 12.1, 0.5, "LOL-v2-syn: +0.0165 dB, 46/100 wins, Holm 0.086 → fails. LOL-v1: +0.0055 dB, 9/15, Holm 0.49 → fails.",
         13, BLUE, True)

    s = slide("Appendix C — detector scope and label mapping", """
SAY: The detector is a COCO-pretrained YOLOv8m with frozen weights. ExDark's twelve classes are mapped to supported
COCO categories: People to person, Motorbike to motorcycle, Table to dining table, and so on. Predictions in the other
COCO classes are ignored. Labels are identical across raw and enhanced inputs because enhancement does not move
objects. The conclusion is limited to this detector, this dataset and this zero-shot protocol.

Q: Would a detector fine-tuned on enhanced images behave differently? A: Possibly, but that is a different experiment
that this project did not run.""", "Appendix")
    rows = [["Aspect", "This project"],
            ["Detector", "COCO-pretrained YOLOv8m [30], frozen weights"],
            ["Dataset", "ExDark [2], 100 images per class × 12 classes = 1,200"],
            ["Label mapping", "ExDark classes → supported COCO categories; other predictions ignored"],
            ["Adaptation", "None: no detector retraining on enhanced images"],
            ["Conclusion scope", "This detector and protocol only; not all vision models"]]
    table(s, rows, 0.6, 1.5, 12.1, [3.6, 8.5], size=12, row_h=0.65)
    text(s, 0.6, 5.9, 12.1, 0.8,
         "Selected references: [2] Loh & Chan, ExDark, CVIU 2019 · [7] Cai et al., Retinexformer, ICCV 2023 · "
         "[30] Jocher et al., Ultralytics YOLO · [31] Lin et al., COCO, ECCV 2014.", 11, INK2)

    OUT.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_FILE)
    print(f"wrote {OUT_FILE} ({N[0]} slides)")


if __name__ == "__main__":
    build()
