"""
Deck v3: editorial/academic redesign of the B.Tech final presentation.

Design rules
------------
* Georgia for display type, Arial for body and data. No full-width colour bars, no boxed "cards".
* One hairline under the header, one accent rule in the title slide, numbered sections.
* Figures carry a numbered caption; tables follow the report's conventions.
* Numbers are read from results/*.csv, results/edge_snr/final_audit.json and the run manifests.

Exports presentation/presentation_final_v3.pptx. The v2 and revised decks are untouched.
"""

import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
OUT = ROOT / "presentation"
FIG = OUT / "assets" / "v3"

# ---------------------------------------------------------------- palette and type
NAVY = RGBColor(0x12, 0x31, 0x4F)
ACCENT = RGBColor(0x1F, 0x5F, 0xA8)
SOFT = RGBColor(0x3F, 0x6D, 0x9E)
INK = RGBColor(0x1B, 0x1F, 0x24)
MUTED = RGBColor(0x5D, 0x66, 0x70)
RULE = RGBColor(0xD9, 0xDE, 0xE4)
BAND = RGBColor(0xF5, 0xF7, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x1C, 0x6B, 0x46)
RUST = RGBColor(0xA8, 0x44, 0x2A)

DISPLAY = "Georgia"
BODY = "Arial"

TITLE = ("Noise-Aware Transformer-Based Low-Light Image Enhancement "
         "with Downstream Object Detection Evaluation")
STUDENT, ROLL, SUPERVISOR = "Dhirendra Pratap Singh", "2301EE49", "Dr. Rajib Kumar Jha"
FOOT = "Dhirendra Pratap Singh  ·  B.Tech Project  ·  IIT Patna"

SW, SH = 13.333, 7.5
M = 0.75
CW = SW - 2 * M

# ---------------------------------------------------------------- data
RES = {(r["method"], r["dataset"]): r for r in csv.DictReader(open(R / "results.csv"))}
DET = {r["method"]: r for r in csv.DictReader(open(R / "detection.csv"))}
AUDIT = json.loads((R / "edge_snr" / "final_audit.json").read_text())
VAL = json.loads((R / "val_identity_audit.json").read_text())
MAN = json.loads((R / "edge_snr" / "manifests" / "full" / "A_seed42" / "manifest.json").read_text())
PAPER = {(r["method"], r["dataset"]): float(r["psnr"])
         for r in csv.DictReader(open(R / "reported_in_papers.csv"))}


def v(method, dataset, metric, nd=2):
    row = RES.get((method, dataset))
    if not row or row.get(metric, "") in ("", None):
        return "–"
    return f"{float(row[metric]):.{nd}f}"


def sgn(x, nd=4):
    return ("−" if x < 0 else "+") + f"{abs(x):.{nd}f}"


def met(dataset, name):
    return next(c for c in AUDIT["primary"][dataset] if c["metric"] == name)


# The audit JSON counts a "win" as a positive E-A difference. That is right for
# PSNR/SSIM (higher is better) but inverted for LPIPS and Sobel error (lower is better).
# Count wins from the per-image CSVs in each metric's favourable direction instead.
LOWER_BETTER = {"lpips", "edge_error"}
PER_IMAGE_DIRS = {
    "psnr": R / "per_image", "ssim": R / "per_image", "lpips": R / "per_image",
    "dark_psnr": R / "per_image_dark", "dark_ssim": R / "per_image_dark",
    "edge_error": R / "per_image_edge",
}


def directional_wins(dataset, metric):
    """Return (wins for E, number of paired images) in the metric's good direction."""
    folder = PER_IMAGE_DIRS[metric]

    def load(run):
        with open(folder / f"{run}-{dataset}_{dataset}.csv") as f:
            return {r["image"]: float(r[metric]) for r in csv.DictReader(f)}

    a, e = load("A"), load("E")
    sign = -1 if metric in LOWER_BETTER else 1
    diffs = [e[k] - a[k] for k in a if k in e]
    return sum(1 for d in diffs if sign * d > 1e-12), len(diffs)


def dur(dataset, name="psnr"):
    return next(c for c in AUDIT["durability"][dataset] if c["metric"] == name)


SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def pval(p):
    """Small p-values in scientific notation with real superscripts (readable at projector size)."""
    if p >= 0.01:
        return f"{p:.3f}"
    if p >= 1e-4:
        return f"{p:.5f}".rstrip("0")
    mant, exp = f"{p:.1e}".split("e")
    return f"{mant} × 10{str(int(exp)).translate(SUP)}"


# ---------------------------------------------------------------- primitives
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
BLANK = prs.slide_layouts[6]
PAGE = [0]
BACKUP = [0]


def _frame(s, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    return tf


def _style(run, size, color, bold, font, italic=False, spc=None):
    f = run.font
    f.size, f.name, f.bold, f.italic = Pt(size), font, bold, italic
    f.color.rgb = color
    if spc is not None:
        run._r.get_or_add_rPr().set("spc", str(spc))


def tx(s, x, y, w, h, text, size=15, color=INK, bold=False, font=BODY,
       align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False, spc=None, line=1.0):
    tf = _frame(s, x, y, w, h, anchor)
    for i, chunk in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.line_spacing = align, line
        _style(p.add_run(), size, color, bold, font, italic, spc)
        p.runs[-1].text = chunk
    return tf


def rule(s, x, y, w, color=RULE, pt=1.0):
    """Hairline as a straight connector: stays 1 px in both PowerPoint and LibreOffice."""
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y),
                                Inches(x + w), Inches(y))
    ln.line.color.rgb = color
    ln.line.width = Pt(pt)
    style = ln._element.find(qn("p:style"))
    if style is not None:
        ln._element.remove(style)
    return ln


def picture(s, path, x, y, w, h, align="center"):
    iw, ih = Image.open(path).size
    k = min(w / iw, h / ih)
    pw, ph = iw * k, ih * k
    dx = 0 if align == "left" else (w - pw) / 2
    dy = (h - ph) / 2
    return s.shapes.add_picture(str(path), Inches(x + dx), Inches(y + dy), Inches(pw), Inches(ph))


def caption(s, x, y, w, number, text, size=9.5):
    tf = _frame(s, x, y, w, 0.4)
    p = tf.paragraphs[0]
    _style(p.add_run(), size, MUTED, True, BODY)
    p.runs[-1].text = f"Fig. {number}.  "
    r = p.add_run(); r.text = text
    _style(r, size, MUTED, False, BODY, italic=True)


def takeaway(s, text, y=6.22, x=M, w=CW, size=13.5):
    """One-line speaking cue at the foot of a method slide: label, then the sentence."""
    tx(s, x, y, w, 0.22, "KEY TAKEAWAY", 8.5, ACCENT, True, spc=180)
    tx(s, x, y + 0.24, w, 0.55, text, size, NAVY, False, DISPLAY, italic=True, line=1.15)


def bullet_list(s, items, x, y, w, size=15, gap=9, line=1.06, color=INK):
    tf = _frame(s, x, y, w, 4.6)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after, p.line_spacing = Pt(gap), line
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.24)))); pPr.set("indent", str(-int(Inches(0.24))))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "–"}))
        if isinstance(item, tuple):
            lead, rest = item
            r = p.add_run(); r.text = lead + "  "
            _style(r, size, NAVY, True, BODY)
            r = p.add_run(); r.text = rest
            _style(r, size, color, False, BODY)
        else:
            r = p.add_run(); r.text = item
            _style(r, size, color, False, BODY)


def numbered(s, entries, x, y, w, size=15, gap=16, num=22):
    tf = _frame(s, x, y, w, 5.6)
    for i, (head, body) in enumerate(entries):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after, p.line_spacing = Pt(gap), 1.05
        r = p.add_run(); r.text = f"{i + 1:02d}"
        _style(r, num, ACCENT, True, DISPLAY)
        r = p.add_run(); r.text = "   " + head
        _style(r, size, NAVY, True, BODY)
        if body:
            p.add_line_break()
            r = p.add_run(); r.text = "      " + body
            _style(r, size - 1.5, MUTED, False, BODY)
    return tf


def table(s, rows, x, y, w, col_w=None, size=10.5, row_h=0.42, header=9.0,
          bold_rows=(), first_col_left=True):
    nr, nc = len(rows), len(rows[0])
    shp = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = shp.table
    tblPr = shp._element.graphic.graphicData.tbl.tblPr
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = tblPr.makeelement(qn("a:tableStyleId"), {})
        tblPr.append(sid)
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    if col_w:
        for j, cw in enumerate(col_w):
            tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (BAND if i % 2 == 0 else WHITE)
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if (j == 0 and first_col_left) else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            _style(r, header if i == 0 else size,
                   WHITE if i == 0 else INK,
                   i == 0 or i in bold_rows, BODY)
    return tbl


def slide(title, kicker, notes):
    s = prs.slides.add_slide(BLANK)
    PAGE[0] += 1
    tx(s, M, 0.40, 10.5, 0.26, kicker.upper(), 9, ACCENT, True, spc=200)
    tx(s, M, 0.68, CW, 0.78, title, 26, NAVY, True, DISPLAY, line=0.95)
    rule(s, M, 1.55, CW)
    tx(s, M, 7.10, 8.0, 0.24, FOOT, 8.5, MUTED)
    tx(s, SW - M - 0.7, 7.10, 0.7, 0.24, str(PAGE[0]), 8.5, MUTED, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes.strip()
    return s


def divider(numeral, title, blurb, notes):
    s = prs.slides.add_slide(BLANK)
    PAGE[0] += 1
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    tx(s, 0.95, 2.02, 1.4, 1.5, numeral, 96, SOFT, True, DISPLAY)
    tx(s, 2.75, 2.28, 9.4, 0.9, title, 38, WHITE, True, DISPLAY)
    rule(s, 2.82, 3.22, 1.6, ACCENT, 2.0)
    tx(s, 2.82, 3.44, 8.6, 1.1, blurb, 15, RGBColor(0xC6, 0xD4, 0xE3), line=1.2)
    tx(s, 2.82, 6.55, 8.0, 0.3, FOOT, 8.5, RGBColor(0x8F, 0xA6, 0xBF))
    tx(s, SW - M - 0.7, 6.55, 0.7, 0.3, str(PAGE[0]), 8.5, RGBColor(0x8F, 0xA6, 0xBF), align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes.strip()
    return s


def backup(title, kicker, notes):
    BACKUP[0] += 1
    s = slide(title, "Backup — " + kicker, notes)
    # replace the page number with B1..B4
    for shp in s.shapes:
        if shp.has_text_frame and shp.text_frame.text == str(PAGE[0]):
            shp.text_frame.paragraphs[0].runs[0].text = f"B{BACKUP[0]}"
            break
    return s


# ================================================================== slides
def build():
    # ---------------------------------------------------------------- 1 title
    s = prs.slides.add_slide(BLANK); PAGE[0] += 1
    rule(s, 0, 0, SW, NAVY, 8)
    tx(s, 0.95, 0.95, 8.0, 0.3, "B.TECH PROJECT  ·  FINAL EVALUATION", 10, ACCENT, True, spc=240)
    tx(s, 0.95, 1.32, 11.4, 1.85,
       "Noise-Aware Transformer-Based\nLow-Light Image Enhancement\nwith Downstream Object Detection Evaluation",
       32, NAVY, True, DISPLAY, line=1.04)
    rule(s, 0.95, 3.24, 3.2, ACCENT, 2.0)
    tx(s, 0.95, 3.42, 9.6, 0.9,
       "A reproducibility study and controlled evaluation of noise-aware\nand structure-aware fine-tuning",
       16, MUTED, False, DISPLAY, italic=True, line=1.25)
    tx(s, 0.95, 4.55, 5.2, 1.9,
       f"{STUDENT}\nRoll No. {ROLL}\nSupervisor: {SUPERVISOR}\nDepartment of Electrical Engineering\nIndian Institute of Technology Patna",
       13.5, INK, line=1.35)
    tx(s, 0.95, 6.32, 5.2, 0.3, "December 2026", 11, MUTED)
    shots = [(ROOT / "data/LOLv1/Test/input/493.png", "Input"),
             (R / "retinexformer" / "LOLv1" / "493.png", "Released Retinexformer"),
             (ROOT / "data/LOLv1/Test/target/493.png", "Ground truth")]
    for i, (p, lab) in enumerate(shots):
        x = 6.42 + i * 2.08
        picture(s, p, x, 4.60, 1.96, 1.31)
        tx(s, x, 5.98, 1.96, 0.24, lab, 9, MUTED, align=PP_ALIGN.CENTER)
    rule(s, 0.95, 6.82, SW - 1.9, RULE, 0.75)
    s.notes_slide.notes_text_frame.text = (
        "Good morning. I will start with the short version, then show how the protocol supports it.\n\n"
        "The released Retinexformer checkpoint reproduces the published PSNR under my evaluation script. "
        "The training-loss change I investigated, target-edge-conditioned SNR weighting with a gradient term, "
        "does not give a reliable overall PSNR gain. And on ExDark, enhancement did not help the frozen detector "
        "I tested.\n\n"
        "The value of the work is the controlled comparison behind those three statements: a matched five-way "
        "loss study, an audited validation split, a decision rule fixed before the test sets were read, and "
        "per-image statistics.").strip()

    # ---------------------------------------------------------------- 2 motivation
    s = slide("Brightening a photo is not the same as enhancing it",
              "Motivation", """
SAY: These are real LOL-v1 test images. On the left is the input; on the right is what the released model produces.
The output is brighter, but the question for a paper is not brightness. It is what happens to noise, to fine
structure, and to a downstream system that has to use the image.

The three points on the right are the actual difficulty. Signal is low in the dark, noise is amplified by the
gain, and structure is changed by the restoration. A method can look good and still lose on SSIM or on a detector.
That is why every claim in this project is a paired, per-image comparison against a matched control.""")
    picture(s, OUT / "assets" / "before_after.png", M, 1.82, 7.55, 2.55)
    tx(s, M, 4.42, 7.55, 0.3, "LOL-v1 test frame 79: input (left) and released Retinexformer output (right)", 9.5, MUTED, italic=True)
    tx(s, 8.65, 1.82, 3.95, 0.28, "Three challenges occur simultaneously", 11, ACCENT, True, spc=120)
    rows = [("Weak signal.", "In poorly lit regions, the captured signal becomes weak, making details "
                             "difficult to recover."),
            ("Noise amplification.", "Increasing brightness also makes existing noise more visible, "
                                     "especially where the signal is weak."),
            ("Structural degradation.", "Enhancement can alter important edges, textures and colour "
                                        "information, not only brightness.")]
    y = 2.22
    for head, body in rows:
        tf = _frame(s, 8.65, y, 3.95, 1.1)
        p = tf.paragraphs[0]
        r = p.add_run(); r.text = head + " "
        _style(r, 13, NAVY, True, BODY)
        r = p.add_run(); r.text = body
        _style(r, 12.5, INK, False, BODY)
        p.line_spacing = 1.15
        y += 1.06
    rule(s, M, 5.45, CW, RULE, 0.75)
    tx(s, M, 5.62, CW, 1.0,
       "The challenge is to improve visibility without sacrificing image information, and to\n"
       "show it on the same images by measurement, not by appearance.",
       17, NAVY, False, DISPLAY, italic=True, line=1.25)
    s.notes_slide.notes_text_frame.text = (
        "Left: a real low-light test frame and the released model's output. The output is brighter, but brightness "
        "is not the question this project asks.\n\n"
        "Low-light images suffer from three problems that occur together. The captured signal is weak, so detail is "
        "hard to recover. Brightening makes the noise that is already there more visible, especially where the "
        "signal is weak. And enhancement can alter edges, texture and colour, not only brightness.\n\n"
        "So the objective is not to make the image brighter. It is to improve visibility without losing image "
        "information, and then to show that it improved by measurement on the same images.\n\n"
        "The signal point is physical motivation, not a measurement: there is no sensor-noise-floor measurement "
        "anywhere in this project.").strip()

    # ---------------------------------------------------------------- 3 naive gain
    s = slide("A fixed brightness gain cannot restore lost information",
              "Motivation", """
SAY: To see the limitation, I applied a fixed gain of six to a dark crop and compared it with a learned method and
with the normal-light reference. The gain improves visibility, but it amplifies the noise along with the signal, it
cannot correct a colour cast that varies across the frame, and it cannot bring back texture that was never recorded.

This is why the project works on a learned model and on its loss, not on a brightness curve.""")
    picture(s, OUT / "assets" / "v3" / "noise_strip.png", M, 1.70, 11.0, 2.70)
    tx(s, M, 4.44, CW, 0.3,
       "Our crop from LOL-v1 test frame 79; the Zero-DCE panel is our own run. All four panels use the same display range.",
       9.5, MUTED, italic=True, align=PP_ALIGN.CENTER)
    cols = [("Noise", "A fixed gain amplifies existing noise along with the signal."),
            ("Colour", "Global multiplication cannot correct a cast that varies across the frame."),
            ("Detail", "Scaling pixel intensities cannot recover texture that was not recorded.")]
    for i, (head, body) in enumerate(cols):
        x = M + i * (CW / 3)
        tx(s, x, 5.02, CW / 3 - 0.35, 0.3, head, 12, NAVY, True)
        tx(s, x, 5.36, CW / 3 - 0.35, 0.9, body, 12.5, INK, line=1.2)
    tx(s, M, 6.42, CW, 0.35,
       "×6 is a diagnostic, not a trained enhancement method.",
       11, MUTED, italic=True)
    s.notes_slide.notes_text_frame.text = (
        "One crop, four panels, labels on the panels, and the same display range in all of them. The first panel is "
        "the input as captured, so the panel next to it is the same pixels multiplied by six.\n\n"
        "The gain improves visibility, but it does nothing selective. It amplifies the noise along with the signal, "
        "it cannot correct a colour cast that varies across the frame, and it cannot recover texture that was never "
        "recorded. Zero-DCE, a learned method, is smoother, but the surface is still mottled against the reference.\n\n"
        "So ×6 is a diagnostic, not a trained enhancement method. That is why the rest of the project works on a "
        "learned model and on its loss, not on a brightness curve.\n\n"
        "One honest caveat: the gain is applied to the stored 8-bit image, not to raw sensor data, because that is "
        "what the dataset provides.\n\n"
        "That motivates learning a model that estimates illumination and restores corrupted structure. The next "
        "section starts with the Retinex principle behind the model I use.").strip()

    # ---------------------------------------------------------------- divider I
    divider("I", "Background and method",
            "The Retinex model, the transformer baseline, the two training losses, and the design of the "
            "five-way comparison.", """
SAY: The first part is the method. I keep it short because the interesting decisions are in the experimental design:
what is held fixed, what is varied, and what was fixed before the test sets were opened.""")

    # ---------------------------------------------------------------- 5 Retinex
    s = slide("Retinex: separating illumination and reflectance",
              "Background", """
SAY: Retinex writes the observed image as reflectance times illumination. Reflectance is the surface colour we want;
illumination is the light falling on the scene. Enhancement estimates the illumination and replaces it with a brighter
one.

The illustration is a textbook decomposition of a real test frame, not the network's internal maps. The important
point is the division: if the estimated illumination is small, dividing by it amplifies whatever noise is already in
the observed image.""")
    picture(s, FIG / "retinex.png", M, 1.80, 11.83, 3.15)
    caption(s, M, 4.98, 11.6, 1,
            "Illustrative decomposition of a real LOL-v1 test frame. L is a Gaussian-smoothed max-RGB estimate, shown "
            "to explain the model; it is not the network's internal map.")
    tx(s, M, 5.30, 2.3, 0.55, "I = R · L", 24, NAVY, True, DISPLAY)
    tf = _frame(s, 3.15, 5.38, 9.35, 0.55)
    p = tf.paragraphs[0]; p.line_spacing = 1.25
    for sym, words in (("I", "observed image"), ("R", "reflectance, the intrinsic appearance"),
                       ("L", "illumination")):
        r = p.add_run(); r.text = sym
        _style(r, 15, NAVY, True, DISPLAY)
        r = p.add_run(); r.text = "  " + words + "     "
        _style(r, 12.5, INK, False, BODY)
    takeaway(s, "Recovering R means dividing by a small L, and that amplifies the noise already in I.", 6.12)
    s.notes_slide.notes_text_frame.text = (
        "Retinex is the model behind the baseline. Three symbols: the observed image I, the reflectance R we want, "
        "and the illumination L.\n\n"
        "The illustration is a textbook decomposition of a real test frame, not the network's internal maps. The "
        "point to carry forward is the division: if the estimated illumination is small, dividing by it amplifies "
        "whatever noise is already in the observed image.\n\n"
        "If asked about the illumination map: it is a Gaussian-smoothed max-RGB estimate I computed to illustrate the "
        "equation. It is labelled as such and is not used anywhere in the experiments.").strip()

    # ---------------------------------------------------------------- 6 Retinexformer
    s = slide("Retinexformer: the baseline network, unchanged",
              "Background", """
SAY: The baseline has three stages. A small network estimates illumination and produces a first light-up image. That
image is still corrupted by noise and artefacts. The third stage is an illumination-guided transformer that restores
it, using the illumination features as a guide.

I keep this architecture exactly as published. My work changes the training objective, not the network. The detail
that motivated the loss study is here: illumination awareness is not noise estimation. The network is told where the
light is, not where the noise is.""")
    picture(s, ROOT / "report" / "figures" / "architecture.png", M, 1.78, 8.35, 4.70)
    caption(s, M, 6.58, 8.2, 2,
            "Retinexformer architecture, adopted from [7] and unchanged in this study: illumination estimator, "
            "light-up, and the IGT restoration stage.")
    steps = [("01  Illumination estimation", "A small CNN estimates the light-up feature map."),
             ("02  Initial light-up", "I · L + I gives a brighter image; noise remains."),
             ("03  IGT restoration", "An illumination-guided transformer restores it.")]
    y = 1.85
    for head, body in steps:
        tx(s, 9.55, y, 3.05, 0.3, head, 12.5, NAVY, True)
        tx(s, 9.55, y + 0.30, 3.05, 0.55, body, 12, INK, line=1.2)
        rule(s, 9.55, y + 0.80, 1.35, RULE, 0.75)
        y += 1.10
    takeaway(s, "Illumination-aware is not noise-aware: the network is told where the light is, not where the noise is.",
             5.32, x=9.55, w=3.05, size=12)
    tx(s, 9.55, 6.45, 3.05, 0.25, "≈1.61 M parameters in this configuration.", 9, MUTED)
    s.notes_slide.notes_text_frame.text = (
        "Stage one estimates illumination, stage two produces the first bright image, stage three restores it with an "
        "illumination-guided transformer. Channel-wise attention keeps the cost linear in the number of pixels.\n\n"
        "I did not redesign this network and I do not present a new architecture. Everything in the second half of the "
        "talk changes the loss and keeps these weights and layers.\n\n"
        "The sentence to remember is the takeaway: the model is illumination-aware, not noise-aware. The loss study "
        "adds noise information explicitly.").strip()

    # ---------------------------------------------------------------- 7 gap and contribution
    s = slide("What did we want to investigate beyond the baseline?",
              "Contribution", """
SAY: Three things the baseline already does, and what each one leaves open. Illumination-guided restoration does not
use a local SNR proxy in its loss. Local SNR weighting helps, but the residual it uses also fires on real edges. Pixel
reconstruction does not penalise gradient error directly.

Those three gaps are what the experiment tests. The architecture stays fixed; the question is about the loss.""")
    rows = [["Existing capability", "Limitation or open question", "Our investigation"],
            ["Illumination-guided restoration", "The loss has no local SNR term",
             "SNR-weighted reconstruction"],
            ["Local SNR weighting", "The residual also fires on real edges",
             "Target-edge-conditioned weights"],
            ["Pixel reconstruction", "Gradient error is not penalised", "Gradient preservation term"]]
    table(s, rows, M, 1.85, CW, [3.5, 4.6, 3.73], size=11.5, row_h=0.78, header=9.5)
    tx(s, M, 5.10, 4.2, 0.26, "RESEARCH OBJECTIVE", 9.5, ACCENT, True, spc=180)
    tx(s, M, 5.38, CW, 0.6,
       "Investigate how noise and structural information change restoration when the network architecture stays fixed.",
       15, NAVY, line=1.2)
    tx(s, M, 5.95, CW, 0.3,
       "SNR- and structure-guided objectives already exist (SG-LLIE, LASGformer, FFTFormer, RemDiNet): the "
       "contribution is the controlled test, not the idea. Full comparison in backup B5.", 10.5, MUTED)
    takeaway(s, "Same architecture, two weightings and one extra term: the experiment is about the loss.", 6.34)
    s.notes_slide.notes_text_frame.text = (
        "This slide replaces the literature table in the main talk. The table is in the backup; what matters live is "
        "the gap.\n\n"
        "Three capabilities, three limits, three things I actually test. Illumination guidance does not use a local "
        "SNR term. The SNR residual also fires on edges. Pixel loss ignores gradients.\n\n"
        "I do not claim that SNR- or structure-guided losses are new. SG-LLIE, LASGformer, FFTFormer and RemDiNet "
        "already combine those ideas with enhancement. What is new here is the controlled question and the evidence.").strip()

    # ---------------------------------------------------------------- 8 SNR
    s = slide("The SNR loss reweights dark, noisy pixels",
              "Method", """
SAY: These are the actual maps for one validation image. The residual is the difference between the grey image and a
five-by-five local mean. That is a proxy for corruption, not a sensor-noise measurement. The SNR map is the local mean
divided by that residual, converted to a per-image rank so that the weighting does not depend on global brightness.
The weight is one plus alpha times one minus the rank, normalised to mean one.

The limitation is the point of the next slide: the same residual that marks noise also marks texture.""")
    picture(s, FIG / "snr_flow.png", M, 1.78, 11.7, 2.95)
    caption(s, M, 4.80, 11.6, 3,
            "Input, local-residual proxy, SNR rank and the resulting weights, for one fixed validation frame. The "
            "residual is computed from the input, not measured from the sensor.")
    picture(s, FIG / "eq_snr.png", M, 5.22, 11.83, 0.55)
    takeaway(s, "The residual responds to noise and to texture alike, so the weight cannot tell them apart on its own.",
             5.86)
    rule(s, M, 6.55, CW, RULE, 0.75)
    tx(s, M, 6.66, CW, 0.3,
       "Earlier exploratory result, separate from the extension: dark-region PSNR 24.89 → 24.91 dB, 13/15 LOL-v1 wins "
       "(p = 0.004). It did not reproduce as a general effect.", 9.5, MUTED, italic=True)
    s.notes_slide.notes_text_frame.text = (
        "The mechanism is simple: in a dark frame the residual is large relative to the local mean, so the SNR is low, "
        "so the weight is high. The rank normalisation is what makes the map usable across images of different "
        "brightness.\n\n"
        "Be precise about the residual: it is a proxy. It fires on texture as well as on noise. That limitation is the "
        "takeaway, and it is the reason the extension also uses an edge map.\n\n"
        "The small footnote is a separate fifteen-image experiment from earlier in the project. It is not part of the "
        "A-E result and it did not generalise.").strip()

    # ---------------------------------------------------------------- 9 training framework
    s = slide("Training framework: what actually changed",
              "Method", """
SAY: This is the whole contribution in one picture, and it is a training diagram, not an architecture. The low-light
input goes through the unchanged network to a prediction. The same input also gives the local SNR rank. The clean
target gives the Sobel edge score and the reconstruction reference. The two signals set the weights in the loss.

At inference there is no target and no edge map: the input goes through the same network and comes out. No new layers,
no new parameters, no new inputs.""")
    picture(s, FIG / "train_flow.png", M, 1.70, 11.30, 4.00)
    band = s.shapes.add_shape(1, Inches(M), Inches(5.82), Inches(CW), Inches(0.40))
    band.fill.solid(); band.fill.fore_color.rgb = BAND; band.line.fill.background()
    tx(s, M + 0.14, 5.90, CW - 0.28, 0.26,
       "Inference:   low-light input  →  unchanged Retinexformer  →  enhanced image.   No clean target, no edge map.",
       11, INK)
    takeaway(s, "Same network and the same parameters: only the loss changes, and the clean target exists only while training.",
             6.38)
    s.notes_slide.notes_text_frame.text = (
        "Read it as two loops that meet at the loss. The forward path is untouched: input, network, prediction. The "
        "conditioning path uses the input for the SNR rank and the target for the Sobel edge score.\n\n"
        "The weights combine both, and the loss is the weighted reconstruction plus the gradient term. Only the "
        "parameters of the existing network are updated.\n\n"
        "The bottom strip is the boundary the panel will ask about: at inference the model sees only the low-light "
        "input. The clean target is a supervisory signal used to set loss weights during training, exactly like the "
        "reconstruction target itself.").strip()

    # ---------------------------------------------------------------- 10 A-E
    s = slide("Five matched objectives, one varied factor at a time",
              "Experiments", """
SAY: This is the design as a matrix. A is plain L1, the matched control. B adds SNR weighting. C isolates the gradient
term on top of B. D isolates edge conditioning on top of B. E combines both. Every run starts from the same released
checkpoint, uses the same 485 pairs, the same seed, batch size, crop and schedule.

The coefficients are experimental settings, not tuned optima. They were fixed after a pilot and then left alone. A
separate A/E pair was retrained for twenty thousand iterations to check whether the conclusion was a budget effect.""")
    rows = [["Variant", "SNR weighting", "Edge conditioning", "Gradient loss"],
            ["A   L1 (control)", "—", "—", "—"],
            ["B   SNR", "●", "—", "—"],
            ["C   SNR + gradient", "●", "—", "●"],
            ["D   Edge-SNR", "●", "●", "—"],
            ["E   Combined", "●", "●", "●"]]
    table(s, rows, M, 1.85, CW, [3.6, 2.8, 2.8, 2.63], size=12, row_h=0.48, header=10)
    tx(s, M, 4.95, CW, 0.3,
       "Same model  ·  same initialisation  ·  same 485 pairs  ·  seed 42  ·  same sampling schedule (cf6b1cc2…)",
       11.5, INK)
    tx(s, M, 5.35, CW, 0.3,
       "α = 1.0   ·   β = 0.5 for D and E   ·   λ_grad = 0.1 for C and E.  Fixed after a pilot, not retuned.",
       10.5, MUTED)
    tx(s, M, 5.78, CW, 0.4,
       "Durability check, separate from the main design: A and E retrained from scratch for 20k iterations. "
       "It tests the budget, not a new hypothesis.", 9.5, MUTED, italic=True)
    takeaway(s, "Each column is one factor. A is the matched control; E is the combined objective.", 6.34)
    s.notes_slide.notes_text_frame.text = (
        "A to E is a two-by-two design plus a control. B is the SNR factor. C adds the gradient to B. D adds edge "
        "conditioning to B. E is both.\n\n"
        "Why these coefficients: they were chosen in a small pilot and then frozen. I do not claim they are optimal, "
        "and I did not retune them after seeing the test results.\n\n"
        "The bottom line is the budget check, not a second experiment.").strip()

    # ---------------------------------------------------------------- 11 protocol
    s = slide("Data protocol: audited validation, untouched test sets",
              "Protocol", """
SAY: The validation set could not come from LOL-v1 training, because the starting checkpoint has already seen it. I
took the 900 training pairs of LOL-v2-syn, removed 130 that matched a test image exactly or by perceptual hash, and
had 770 clean candidates. From those I fixed 100 images before any training run.

The test sets were read once, after the decision rule was fixed: a confidence interval above zero, a strict majority
of per-image wins, and a Holm-adjusted p below 0.05 across the six metrics. LOL-v2-real is context only, because 91 of
its 100 test images also occur in LOL-v1 training.""")
    groups = [("FINE-TUNING DATA", "LOL-v1 train  ·  485 pairs",
               "Same pairs, seed and schedule for all five runs."),
              ("EXTERNAL VALIDATION", "900  →  130 removed  →  770 clean  →  100 fixed",
               "130 matched a test image exactly or by perceptual hash. The 100 were chosen before any run."),
              ("HELD-OUT TESTS", "LOL-v1  ·  15        LOL-v2-syn  ·  100",
               "Read once, after the rule was frozen.")]
    y = 1.80
    for head, line, sub in groups:
        tx(s, M, y, 6.7, 0.24, head, 9.5, ACCENT, True, spc=160)
        tx(s, M, y + 0.26, 6.7, 0.34, line, 14, NAVY, True)
        tx(s, M, y + 0.62, 6.7, 0.4, sub, 10.5, MUTED, line=1.15)
        rule(s, M, y + 1.14, 6.7, RULE, 0.75)
        y += 1.32
    box = s.shapes.add_shape(1, Inches(8.0), Inches(1.80), Inches(4.58), Inches(3.62))
    box.fill.solid(); box.fill.fore_color.rgb = BAND; box.line.color.rgb = RULE
    box.line.width = Pt(0.75)
    tx(s, 8.22, 1.94, 4.14, 0.24, "FROZEN DECISION RULE", 9.5, ACCENT, True, spc=160)
    items = [("1", "95% paired-bootstrap interval above zero"),
             ("2", "a strict majority of per-image wins"),
             ("3", "Holm-adjusted p < 0.05, six metrics")]
    yy = 2.32
    for num, words in items:
        tx(s, 8.22, yy, 0.3, 0.3, num, 12, ACCENT, True)
        tx(s, 8.58, yy, 3.78, 0.8, words, 11.5, INK, line=1.2)
        yy += 0.88
    tx(s, 8.22, 4.92, 4.14, 0.3, "Written before the test sets were read.", 9.5, MUTED, italic=True)
    tx(s, M, 5.95, CW, 0.5,
       "LOL-v2-real is context only: 91/100 of its test images also occur in LOL-v1 training, so it is not independent "
       "evidence here.", 10.5, MUTED, line=1.2)
    takeaway(s, "The split and the rule were frozen before either test set was opened.", 6.34)
    s.notes_slide.notes_text_frame.text = (
        "Two decisions matter here. First, the validation set is external and audited: 130 of the 900 syn training "
        "pairs were removed because they matched a test image, exactly or perceptually. Second, the decision rule was "
        "written before the test sets were read.\n\n"
        "If asked why LOL-v2-real is not a test set: 91 of its 100 test images are in the LOL-v1 training set, so it "
        "is not independent evidence for this study.\n\n"
        "The full statistical procedure is in backup B2.").strip()

    # ---------------------------------------------------------------- divider II
    divider("II", "Results",
            "Reproduction first, then the held-out comparison, the secondary metrics, the longer budget, and the "
            "downstream detector.", """
SAY: The results are ordered by evidential strength. Reproduction first, because everything else depends on the "
pipeline being correct. Then the pre-registered primary endpoint, then the secondary metrics, and the detector last.""")

    # ---------------------------------------------------------------- 14 baselines
    s = slide("Reproduction, and where the baselines stand",
              "Results", """
SAY: The released checkpoint reproduces the paper: 25.15 against 25.16 dB on LOL-v1, and 25.67 against 25.67 on
LOL-v2-syn. That is the trust anchor. The rest of the table is the baseline range under the same script.

One row needs a note. Retinexformer trained from scratch under the official recipe reaches about 23 dB. That is a
separate experiment, not the baseline, and it is one reason the released checkpoint is used everywhere else.""")
    rows = [["Method", "LOL-v1  PSNR ↑", "LOL-v2-syn  PSNR ↑", "Note"],
            ["Released Retinexformer [7]", v("Retinexformer", "LOLv1", "psnr"), v("Retinexformer", "LOLv2-syn", "psnr"),
             "Matches the paper"],
            ["SNR-Aware, released [5]", v("SNR-Aware (released)", "LOLv1", "psnr"), v("SNR-Aware (released)", "LOLv2-syn", "psnr"), ""],
            ["LLFormer [6]", v("LLFormer", "LOLv1", "psnr"), "–", "LOL-v1 weights"],
            ["GSAD [8]", v("GSAD", "LOLv1", "psnr"), v("GSAD", "LOLv2-syn", "psnr"), "Raw output"],
            ["SCI [16]", v("SCI", "LOLv1", "psnr"), v("SCI", "LOLv2-syn", "psnr"), ""],
            ["Zero-DCE [15]", v("Zero-DCE", "LOLv1", "psnr"), v("Zero-DCE", "LOLv2-syn", "psnr"), ""],
            ["Input, no enhancement", v("Input", "LOLv1", "psnr"), v("Input", "LOLv2-syn", "psnr"), "Lower bound"]]
    table(s, rows, M, 1.82, CW, [4.35, 2.35, 2.6, 2.53], size=11.5, row_h=0.43, header=9.5, bold_rows=(1,))
    tx(s, M, 5.62, 5.8, 0.95,
       "Released checkpoint vs paper: 25.15 / 25.16 dB on LOL-v1 and 25.67 / 25.67 dB on LOL-v2-syn, "
       "both within 0.01 dB.", 11, INK, line=1.25)
    tx(s, 6.6, 5.62, 5.85, 1.2,
       "Different checkpoints on different rows: the official model is trained per dataset. The fine-tuning study "
       "starts from the LOL-v1 checkpoint, which scores 16.19 dB on LOL-v2-syn.", 10, MUTED, line=1.2)
    tx(s, M, 6.78, CW, 0.3,
       "Retinexformer retrained from scratch under the official recipe: 23.10 dB on LOL-v1 (separate experiment, not a baseline).",
       9.5, MUTED, italic=True)
    s.notes_slide.notes_text_frame.text = (
        "Reproduction is the first result because it licenses everything after it. The gap to the paper is 0.01 dB on "
        "both sets, which is within normal evaluation noise.\n\n"
        "The from-scratch run is in the footnote deliberately. It is much lower than the released checkpoint, and it is "
        "not the baseline: the fine-tuning study starts from the released weights.").strip()

    # ---------------------------------------------------------------- 15 qualitative
    s = slide("Qualitative output on three fixed cases",
              "Results", """
SAY: These are not chosen because they look good. I sorted the fifteen LOL-v1 test images by the paired PSNR
difference and took the largest gain, the median case and the largest loss. The same five columns are shown at the same
display range.

The honest reading is that the images are very similar. That matches the numbers: the differences are hundredths of a
decibel, and in the median case you cannot see them by eye.""")
    picture(s, FIG / "qualitative.png", M, 1.66, 11.85, 4.82)
    caption(s, M, 6.56, 11.85, 5,
            "LOL-v1 test images 22, 55 and 493, selected by paired PSNR (largest gain, median, largest loss), not by "
            "appearance. A is L1; E adds edge conditioning and the gradient term.")
    s.notes_slide.notes_text_frame.text = (
        "The selection is transparent: largest gain, median, largest loss by paired PSNR. That avoids the usual criticism "
        "that examples were chosen to flatter the method.\n\n"
        "If pushed: E and A look almost identical, and they should, because the average difference is 0.0055 dB on this "
        "set. The quantitative result is the evidence; this slide is an illustration.").strip()

    # ---------------------------------------------------------------- 16 PSNR
    syn, v1 = met("LOLv2-syn-test", "psnr"), met("LOLv1-test", "psnr")
    s = slide("The pre-registered PSNR rule was not met",
              "Results", """
SAY: This is the primary endpoint. On LOL-v2-syn the mean is positive, plus 0.0165 dB, and the interval is above zero.
But E wins only 46 of 100 images, and the Holm-adjusted p is 0.086, so the rule fails. On LOL-v1 the interval includes
zero and Holm p is 0.49.

Look at the shape of the left plot: most images are within a few hundredths of a decibel, and a handful of large
positive changes lift the mean. That is exactly the case the rule was written to catch.""")
    tf = _frame(s, M, 1.68, CW, 0.62)
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = "Fig. 6.  "
    _style(r, 9.5, MUTED, True, BODY)
    r = p.add_run()
    r.text = ("Paired per-image PSNR differences (E − A). The mean is positive on LOL-v2-syn, but E wins only "
              "46/100 images and Holm p = 0.086; on LOL-v1 the interval includes zero (n = 15).")
    _style(r, 9.5, MUTED, False, BODY, italic=True)
    picture(s, FIG / "psnr_pairs.png", M, 2.34, 11.2, 3.02)
    rows = [["Test set", "A", "E", "E − A", "95% CI", "Wins", "Holm p", "Rule"],
            [f"LOL-v2-syn (n = {syn['n']})", f"{syn['mean_ref']:.4f}", f"{syn['mean_new']:.4f}", sgn(syn["mean_diff"]),
             f"[{sgn(syn['ci95'][0])}, {sgn(syn['ci95'][1])}]", f"{syn['wins']}/{syn['n']}",
             f"{syn['p_holm']:.3f}", "not met"],
            [f"LOL-v1 (n = {v1['n']})", f"{v1['mean_ref']:.4f}", f"{v1['mean_new']:.4f}", sgn(v1["mean_diff"]),
             f"[{sgn(v1['ci95'][0])}, {sgn(v1['ci95'][1])}]", f"{v1['wins']}/{v1['n']}",
             f"{v1['p_holm']:.3f}", "not met"]]
    table(s, rows, M, 5.42, CW, [2.3, 1.3, 1.3, 1.35, 2.4, 1.05, 1.05, 1.08], size=10.5, row_h=0.44, header=9.0)
    tx(s, M, 6.86, CW, 0.3,
       "Paired percentile bootstrap, 10,000 resamples. Holm correction across the six pre-specified metrics.",
       9.5, MUTED, italic=True)
    s.notes_slide.notes_text_frame.text = (
        "This is the slide to slow down on. The rule had three conditions: interval above zero, majority of image wins, "
        "Holm p below 0.05. LOL-v2-syn meets the first and fails the other two. LOL-v1 fails all three.\n\n"
        "Why the majority condition: a positive mean can come from a few images with large gains while the method loses "
        "on most images. The left plot shows that pattern directly.").strip()

    # ---------------------------------------------------------------- 17 six metrics
    s = slide("All six pre-specified metrics, both test sets",
              "Results", """
SAY: This table is the full secondary-endpoint picture, not a selection. Positive means E is larger. For the error
metrics, lower is better, so the sign has to be read with the arrow.

Two adjusted tests are significant. The Sobel diagnostic improves on LOL-v1, on all fifteen images. Dark-region SSIM
worsens on LOL-v2-syn, on 79 of 100 images. Everything else is not established after correction. In particular the
dark-region PSNR interval excludes zero, but the adjusted p is 0.157, so I do not report it as a change.""")
    for j, (label, ds) in enumerate([("LOL-v2-syn test  (n = 100)", "LOLv2-syn-test"), ("LOL-v1 test  (n = 15)", "LOLv1-test")]):
        x = M + j * 6.05
        tx(s, x, 1.78, 5.75, 0.28, label.upper(), 10, ACCENT, True, spc=140)
        names = [("psnr", "PSNR ↑"), ("ssim", "SSIM ↑"), ("lpips", "LPIPS ↓"),
                 ("dark_psnr", "Dark PSNR ↑"), ("dark_ssim", "Dark SSIM ↑"), ("edge_error", "Sobel err ↓ †")]
        rows = [["Metric", "E − A", "Wins", "Holm p", "Reading"]]
        for key, lab in names:
            c = met(ds, key)
            if key == "dark_ssim" and ds == "LOLv2-syn-test":
                reading = "worse"
            elif key == "edge_error" and ds == "LOLv1-test":
                reading = "better †"
            else:
                reading = "n.s."
            nd = 5 if key == "edge_error" else 4
            wins, n = directional_wins(ds, key)
            rows.append([lab, sgn(c["mean_diff"], nd), f"{wins}/{n}", pval(c["p_holm"]), reading])
        table(s, rows, x, 2.12, 5.75, [1.95, 1.2, 0.85, 0.95, 0.8], size=10, row_h=0.44, header=8.5)
    tx(s, M, 5.28, CW, 0.55,
       "Wins are direction-aware: for LPIPS and Sobel error, E wins when it is lower. "
       "Holm is applied within each dataset across the six metrics.",
       10.5, MUTED, line=1.2)
    rule(s, M, 5.72, CW, RULE, 0.75)
    tx(s, M, 5.86, CW, 0.8,
       "Two adjusted tests are significant, and they point in opposite directions: the Sobel diagnostic improves on "
       "LOL-v1, dark-region SSIM regresses on LOL-v2-syn.", 13, NAVY, line=1.2)
    tx(s, M, 6.78, CW, 0.3,
       "† Sobel edge error is a custom gradient-magnitude diagnostic, not a standard perceptual benchmark.",
       9.5, MUTED, italic=True)
    s.notes_slide.notes_text_frame.text = (
        "Wins are direction-aware: for LPIPS and Sobel error a win means E is lower, not higher. The audit file's "
        "raw positive-difference count is inverted for those two metrics; this table uses the per-image CSVs.\n\n"
        "Ask me about any cell. The point of showing both datasets is that the pattern is not uniform: the diagnostic "
        "gain is on LOL-v1, the dark-SSIM regression is on LOL-v2-syn.\n\n"
        "Dark-region PSNR is a good example of why the rule needs the correction: the interval excludes zero, but after "
        "Holm the adjusted p is 0.157. I report it as not established rather than as a win.").strip()

    # ---------------------------------------------------------------- 18 dark + diagnostic
    ds, dp = met("LOLv2-syn-test", "dark_ssim"), met("LOLv2-syn-test", "dark_psnr")
    ee = met("LOLv1-test", "edge_error")
    s = slide("What changed: one diagnostic gain, one regression",
              "Results", """
SAY: Three outcomes, in order of how well they are supported.

Dark-region SSIM is a real regression: 0.7155 to 0.7144, worse on 79 of 100 images, Holm p around 1.4e-8. The Sobel
diagnostic is a small, consistent improvement: lower on all fifteen LOL-v1 images, Holm p 0.000186, but it is a custom
metric tied to the gradient term. Dark-region PSNR is the third case: the interval excludes zero, but the adjusted test
does not pass, so I call it not established rather than a loss.""")
    blocks = [("Dark-region SSIM", "LOL-v2-syn test, n = 100",
               f"{ds['mean_ref']:.4f}  →  {ds['mean_new']:.4f}",
               f"Lower on {ds['losses']}/100 images   ·   Holm p = {pval(ds['p_holm'])}", "REGRESSION"),
              ("Sobel edge error †", "LOL-v1 test, n = 15",
               f"{ee['mean_ref']:.6f}  →  {ee['mean_new']:.6f}",
               f"Lower on 15/15 images   ·   Holm p = {pval(ee['p_holm'])}", "SMALL GAIN"),
              ("Dark-region PSNR", "LOL-v2-syn test, n = 100",
               f"{dp['mean_ref']:.4f}  →  {dp['mean_new']:.4f}",
               f"Mean {sgn(dp['mean_diff'])} dB   ·   Holm p = {dp['p_holm']:.3f}", "NOT ESTABLISHED")]
    y = 1.80
    for head, sub, nums, line2, tag in blocks:
        tx(s, M, y, 3.5, 0.3, head, 13, NAVY, True)
        tx(s, M, y + 0.32, 3.5, 0.26, sub, 9.5, MUTED)
        tx(s, 4.45, y + 0.02, 4.5, 0.45, nums, 18, INK, True, DISPLAY)
        tx(s, 4.45, y + 0.50, 6.2, 0.3, line2, 10.5, MUTED)
        col = RUST if tag == "REGRESSION" else (GREEN if tag == "SMALL GAIN" else MUTED)
        tx(s, 10.93, y + 0.18, 1.65, 0.3, tag, 9, col, True, align=PP_ALIGN.RIGHT, spc=80)
        rule(s, M, y + 0.92, CW, RULE, 0.75)
        y += 1.22
    tx(s, M, 5.50, CW, 0.85,
       "† The Sobel diagnostic measures gradient-magnitude agreement with the target. It is closely related to the "
       "gradient term in E, so it cannot establish perceptual quality on its own.", 10.5, MUTED, line=1.25)
    tx(s, M, 6.45, CW, 0.5,
       "Read together: the objective buys edge agreement and pays for it in dark-region structure.",
       13, NAVY, italic=True)
    s.notes_slide.notes_text_frame.text = (
        "Three outcomes, deliberately kept separate. The regression is the one with the strongest statistics: dark SSIM "
        "on LOL-v2-syn.\n\n"
        "The Sobel gain is real but narrow. It is a gradient-magnitude diagnostic, and the gradient term is in the "
        "objective, so I do not present it as a perceptual win. Dark PSNR is the null: the interval looks interesting, "
        "but it does not survive the correction, so it stays as not established.").strip()

    # ---------------------------------------------------------------- 19 budget
    a20, e20 = dur("LOLv2-syn-test"), dur("LOLv1-test")
    sa = float(RES[("FT-A control (L1)", "LOLv2-syn")]["psnr"])
    se = float(RES[("FT-A control (L1)", "LOLv1")]["psnr"])
    pa = float(RES[("Retinexformer (LOL-v1 weights)", "LOLv2-syn")]["psnr"])
    pv = float(RES[("Retinexformer", "LOLv1")]["psnr"])
    s = slide("The budget does not change the loss result; fine-tuning does",
              "Results", """
SAY: Two checks that put the loss effect in perspective.

At twenty thousand iterations, E and A are within 0.005 dB on both sets, and both intervals include zero. So the null
is not a short-budget artefact.

The larger effect is the fine-tuning recipe itself. Starting from the released checkpoint, plain L1 fine-tuning gains
0.42 dB on LOL-v2-syn but loses 0.84 dB on LOL-v1. That is a dataset-dependent shift under one seed, one checkpoint
and one schedule, not a general domain-adaptation result.""")
    tx(s, M, 1.78, 5.6, 0.28, "FRESH 20k RUNS, A vs E", 10, ACCENT, True, spc=160)
    rows = [["Test set", "A", "E", "E − A", "95% CI"],
            ["LOL-v2-syn", f"{a20['mean_ref']:.4f}", f"{a20['mean_new']:.4f}", sgn(a20["mean_diff"]),
             f"[{sgn(a20['ci95'][0])}, {sgn(a20['ci95'][1])}]"],
            ["LOL-v1", f"{e20['mean_ref']:.4f}", f"{e20['mean_new']:.4f}", sgn(e20["mean_diff"]),
             f"[{sgn(e20['ci95'][0])}, {sgn(e20['ci95'][1])}]"]]
    table(s, rows, M, 2.12, 5.6, [1.30, 0.95, 0.95, 0.90, 1.50], size=10, row_h=0.52, header=8.5)
    tx(s, M, 3.86, 5.6, 0.5, "No meaningful PSNR difference at 20k; both intervals include zero.", 10, MUTED)
    tx(s, 6.55, 1.78, 6.0, 0.28, "RELEASED LOL-v1 CHECKPOINT  P  →  FINE-TUNED  A  (10k)", 10, ACCENT, True, spc=160)
    rows2 = [["Test set", "P", "A", "Change"],
             ["LOL-v2-syn", f"{pa:.4f}", f"{sa:.4f}", f"{sgn(sa - pa)} dB"],
             ["LOL-v1", f"{pv:.4f}", f"{se:.4f}", f"{sgn(se - pv)} dB"]]
    table(s, rows2, 6.55, 2.12, 6.03, [1.6, 1.35, 1.35, 1.73], size=10, row_h=0.52, header=8.5)
    tx(s, 6.55, 3.86, 6.0, 0.5, "A single-seed shift in opposite directions on the two evaluation sets.", 10, MUTED)
    rule(s, M, 4.58, CW, RULE, 0.75)
    tx(s, M, 4.74, CW, 0.6,
       "The loss moves PSNR by less than 0.02 dB. The fine-tuning recipe moves it by 0.42 dB and −0.84 dB, "
       "in opposite directions.", 14, NAVY, line=1.2)
    tx(s, M, 5.40, CW, 0.95,
       "That contrast is the main empirical finding of the loss study: the optimisation budget and the fine-tuning "
       "recipe dominate the difference between the two objectives.", 12, INK, line=1.3)
    tx(s, M, 6.70, CW, 0.3,
       "One seed, one initial checkpoint and one schedule. No universal domain-adaptation claim.",
       9.5, MUTED, italic=True)
    s.notes_slide.notes_text_frame.text = (
        "Two separate questions. Does the budget explain the null? No: at 20k, E and A are within 0.005 dB.\n\n"
        "Then why do the two datasets behave so differently? Because plain fine-tuning itself moves PSNR by up to "
        "0.84 dB, and it moves in opposite directions. That is a property of this recipe and this checkpoint. I do not "
        "claim a general explanation.").strip()

    # ---------------------------------------------------------------- 20 detection
    s = slide("Enhancement did not help the tested detector",
              "Results", """
SAY: The detector is a COCO-pretrained YOLOv8m with frozen weights. No retraining, no adaptation. ExDark labels are
mapped to the COCO classes the detector knows, and the same boxes are used for raw and enhanced inputs because
enhancement does not move objects.

Raw images are best on both mAP50 and recall. The enhancement methods all lose about five to nine points of mAP50 and
eight to eleven points of recall. On the 200-image diffusion subset the same ordering holds.

This is a result about this detector and this protocol. It is not evidence that enhancement never helps a detector.""")
    picture(s, FIG / "detection.png", M, 1.90, 8.0, 2.55, align="left")
    caption(s, M, 4.55, 7.9, 7,
            "mAP50 and recall on 1,200 ExDark images, frozen COCO-pretrained YOLOv8m. Higher is better.")
    tx(s, 8.95, 1.86, 3.65, 0.28, "PROTOCOL", 10, ACCENT, True, spc=180)
    bullet_list(s, [
        "COCO-pretrained YOLOv8m, weights frozen.",
        "ExDark: 1,200 images, 12 classes mapped to COCO.",
        "No detector retraining on enhanced images.",
        "Same labels for raw and enhanced versions.",
    ], 8.95, 2.22, 3.65, size=11.5, gap=8)
    rule(s, M, 5.28, CW, RULE, 0.75)
    tx(s, M, 5.42, 5.9, 0.9,
       f"Raw input  {float(DET['raw']['mAP50']):.3f} mAP50  ·  {float(DET['raw']['recall']):.3f} recall",
       12, INK, line=1.25)
    tx(s, M, 5.86, 5.9, 0.9,
       f"Retinexformer  {float(DET['retinexformer']['mAP50']):.3f} mAP50  ·  {float(DET['retinexformer']['recall']):.3f} recall",
       12, INK, line=1.25)
    tx(s, 6.75, 5.42, 5.7, 1.1,
       f"On the 200-image diffusion subset GSAD reaches {float(DET['gsad_200']['mAP50']):.3f} mAP50, "
       f"still below raw at {float(DET['raw_200']['mAP50']):.3f}.", 11, MUTED, line=1.2)
    tx(s, M, 6.72, CW, 0.35,
       "Scope: this detector, these class mappings and this zero-shot protocol. Not a claim about all detectors.",
       10, MUTED, italic=True)
    s.notes_slide.notes_text_frame.text = (
        "The setup is deliberately strict: the detector is not adapted to enhanced images, and the labels are identical "
        "because enhancement does not move objects.\n\n"
        "Raw wins on both metrics. Recall drops as well as precision, which matters: the enhancement is losing objects, "
        "not just localising them less precisely.\n\n"
        "If asked whether a detector fine-tuned on enhanced images would behave differently: possibly, but that is a "
        "different experiment, and this project did not run it.").strip()

    # ---------------------------------------------------------------- 21 runtime
    s = slide("Runtime, and a separate inference-only gain",
              "Results", """
SAY: The runtime chart uses a log scale because the range is large: SCI is about a millisecond and a half, Retinexformer
about 0.15 seconds, and GSAD two to five seconds per image.

The box on the right is a different experiment. The official eight-way self-ensemble on the released checkpoint raises
LOL-v2-syn PSNR from 25.67 to 25.83 dB. It costs eight forward passes and adds no parameters. It is not evidence for
the loss study, and I keep it separate for that reason.""")
    picture(s, FIG / "speed.png", M, 1.85, 7.3, 3.6, align="left")
    caption(s, M, 5.55, 7.2, 8, "Inference time per 600×400 image on a Tesla T4, batch 1 (log scale).")
    tx(s, 8.05, 1.85, 4.5, 0.28, "SEPARATE INFERENCE-ONLY EXPERIMENT", 10, ACCENT, True, spc=140)
    tx(s, 8.05, 2.22, 4.5, 0.8,
       "Official 8-way self-ensemble on the released checkpoint:", 12, INK, line=1.2)
    tx(s, 8.05, 2.75, 4.5, 0.45, "25.6693  →  25.8269 dB", 20, NAVY, True, DISPLAY)
    tx(s, 8.05, 3.28, 4.5, 0.3, "+0.1576 dB at eight forward passes", 11, ACCENT, True)
    tx(s, 8.05, 3.72, 4.5, 1.0,
       "No retraining and no new parameters. Unrelated to the A–E loss study.", 11.5, MUTED, line=1.25)
    tx(s, 8.05, 5.02, 4.5, 0.9,
       "Retinexformer: 0.15 s per image.\nGSAD: 2.36 s and 4.87 s for 10 and 20 steps.", 11.5, INK, line=1.35)
    tx(s, M, 6.55, CW, 0.35,
       "Timings from results/speed.csv. The self-ensemble changes inference only; the checkpoint is unchanged.",
       9.5, MUTED, italic=True)
    s.notes_slide.notes_text_frame.text = (
        "Two independent facts on one slide, kept apart on purpose. The runtime comparison is about cost. The "
        "self-ensemble is about what the released checkpoint can do with more inference compute.\n\n"
        "Self-ensemble is not a contribution of the loss study, and I would not present it as one. It is a useful "
        "reference point: a training-free 0.16 dB is larger than anything the loss change produced.").strip()

    # ---------------------------------------------------------------- 22 validity
    s = slide("How far the evidence goes",
              "Discussion", """
SAY: Four kinds of validity, because each one limits a different claim.

Construct: the full-reference metrics assume aligned pairs, and the Sobel diagnostic is tied to the objective.
Internal: one seed and one checkpoint, and the coefficients were fixed after a pilot.
External: LOL-v2-real overlaps the training set, and there is one frozen detector.
Statistical: fifteen images on LOL-v1 and six metrics, handled with a pre-registered rule, a paired bootstrap and Holm.

The right-hand column is what I did about each risk, not a claim that the risks disappear.""")
    head = [("Construct", "Full-reference metrics assume aligned pairs; the Sobel diagnostic is related to the objective.",
             "Report PSNR, SSIM, LPIPS and dark-region metrics separately; label Sobel as a diagnostic."),
            ("Internal", "One seed, one initial checkpoint; coefficients fixed after a pilot.",
             "All five runs share initialisation and schedule; no seed-robustness claim."),
            ("External", "LOL-v2-real overlaps LOL-v1 training (91/100); one frozen detector.",
             "Exclude it from independent claims; scope detection to the tested protocol."),
            ("Statistical", "n = 15 on LOL-v1; six metrics tested per dataset.",
             "Pre-registered rule, paired bootstrap, Holm correction; test sets read once.")]
    tx(s, M, 1.80, 2.1, 0.28, "THREAT", 9.5, ACCENT, True, spc=160)
    tx(s, 3.0, 1.80, 4.6, 0.28, "WHY IT MATTERS", 9.5, ACCENT, True, spc=160)
    tx(s, 7.95, 1.80, 4.6, 0.28, "HOW IT IS HANDLED", 9.5, ACCENT, True, spc=160)
    y = 2.18
    for name, risk, fix in head:
        tx(s, M, y, 2.0, 0.3, name, 12.5, NAVY, True)
        tx(s, 3.0, y, 4.55, 0.9, risk, 11, INK, line=1.16)
        tx(s, 7.95, y, 4.55, 0.9, fix, 11, INK, line=1.16)
        rule(s, M, y + 0.94, CW, RULE, 0.75)
        y += 1.06
    tx(s, M, 6.62, CW, 0.35,
       "LOL-v2-real is reported for context only. The detector conclusion is limited to the frozen COCO-pretrained YOLOv8m protocol.",
       9.5, MUTED, italic=True)
    s.notes_slide.notes_text_frame.text = (
        "This is the slide I would use to answer 'what are the limitations' without a list of apologies. Each row is a "
        "specific threat and the specific design decision that addresses it.\n\n"
        "The two that remain open are the single seed and the single detector. I state both rather than hiding them "
        "behind the protocol.").strip()

    # ---------------------------------------------------------------- 23 conclusion
    s = slide("Conclusion",
              "Conclusion", """
SAY: Three takeaways.

Reproducibility: the released checkpoint matches the paper under a common pipeline, which is what makes the rest of
the comparison meaningful.

The controlled loss study: target-edge conditioning did not establish an overall PSNR advantage. The gradient term
improved a related edge diagnostic, and dark-region SSIM regressed.

Task relevance: enhancement did not improve the frozen detector, and the fine-tuning effect depended on the evaluation
set.

The value is the controlled account of where these measures agree and where they do not.""")
    items = [("Reproducibility",
              "The released checkpoint matches the published values under a common pipeline: "
              f"{v('Retinexformer', 'LOLv1', 'psnr')} vs 25.16 dB on LOL-v1, {v('Retinexformer', 'LOLv2-syn', 'psnr')} vs 25.67 dB on LOL-v2-syn."),
             ("Controlled loss study",
              "Target-edge conditioning gave no reliable overall PSNR gain. The gradient term improved a Sobel "
              "diagnostic, while dark-region SSIM regressed."),
             ("Downstream task",
              "Enhancement did not improve the frozen YOLOv8m on ExDark, and fine-tuning effects depended on the "
              "evaluation set.")]
    y = 1.90
    for i, (head, body) in enumerate(items):
        tx(s, M, y - 0.06, 0.9, 0.6, f"{i + 1:02d}", 30, ACCENT, True, DISPLAY)
        tx(s, 1.85, y, 3.1, 0.4, head, 15, NAVY, True)
        tx(s, 4.85, y - 0.02, 7.4, 0.95, body, 12.5, INK, line=1.3)
        rule(s, M, y + 1.02, CW, RULE, 0.75)
        y += 1.22
    tx(s, M, 5.85, CW, 1.0,
       "What this project contributes is a controlled, reproducible account of where enhancement,\n"
       "structural diagnostics and downstream performance agree, and where they do not.",
       17, NAVY, False, DISPLAY, italic=True, line=1.3)
    s.notes_slide.notes_text_frame.text = (
        "Closing. Three statements I am willing to defend: the baseline reproduces; the loss change does not give a "
        "reliable overall gain, though it moves one diagnostic; and enhancement did not help the detector I tested.\n\n"
        "The contribution is the controlled account, including the negative results. Thank you. I am happy to take "
        "questions on the protocol, the statistics or the detector setup.").strip()

    # ---------------------------------------------------------------- B1 settings
    s = backup("Exact settings and shared manifests", "A–E configuration", """
SAY: These are the settings from the final run manifests. All five runs share the initialisation hash and the sampling
schedule hash, so the only difference between them is the loss. The 20k pair shares the initialisation but has its own
schedule because it runs twice as long.""")
    rows = [["Item", "Value"],
            ["Initial checkpoint", "Official LOL_v1.pth, SHA256 " + MAN["checkpoint_sha256"][:12] + "…"],
            ["A–E schedule", "SHA256 " + MAN["schedule_sha256"][:12] + "… (identical for all five runs)"],
            ["Data", "485 LOL-v1 training pairs; seed 42; batch 8; 128×128 crops"],
            ["Optimiser", "Adam; learning rate 2e−5; cosine decay"],
            ["Iterations", "10,000 (durability check: 20,000)"],
            ["Coefficients", "α = 1.0; β = 0 or 0.5; λ_grad = 0 or 0.1"],
            ["External validation", "100 audited LOL-v2-syn training pairs"]]
    table(s, rows, M, 1.85, CW, [3.4, 8.43], size=11.5, row_h=0.55, header=9.5)
    tx(s, M, 6.55, CW, 0.35,
       "Full manifest files are in results/edge_snr/manifests/.", 9.5, MUTED, italic=True)

    # ---------------------------------------------------------------- B2 statistics
    s = backup("The decision rule, step by step", "statistical procedure", """
SAY: Pairing is by exact filename, so the two methods are compared on the same image. The interval is a percentile
bootstrap over the per-image differences, with ten thousand resamples and a fixed seed. Wins are counted per image, and
Holm is applied across the six metrics within each dataset.

A positive mean is not enough on its own. The interval has to exclude zero, the method has to win a majority of
images, and the adjusted p has to be below 0.05.""")
    rows = [["Step", "Definition"],
            ["Pairing", "Exact image filename join between the A and E per-image CSVs"],
            ["Difference", "d_i = E_i − A_i for every image i"],
            ["Interval", "Percentile bootstrap of mean(d), 10,000 resamples, seed 42"],
            ["Win count", "Strict majority of images with d_i > 0"],
            ["Multiplicity", "Holm correction across the six metrics within a dataset"],
            ["Decision", "Interval > 0 AND majority AND Holm p < 0.05; otherwise not established"]]
    table(s, rows, M, 1.85, CW, [3.1, 8.73], size=11.5, row_h=0.6, header=9.5)
    tx(s, M, 6.45, CW, 0.35,
       "LOL-v2-syn: +0.0165 dB, 46/100 wins, Holm 0.086. LOL-v1: +0.0055 dB, 9/15 wins, Holm 0.49.",
       10.5, MUTED, italic=True)

    # ---------------------------------------------------------------- B3 detector
    s = backup("Detector scope and label mapping", "detection setup", """
SAY: The detector is a COCO-pretrained YOLOv8m with frozen weights. ExDark's twelve classes are mapped to the COCO
categories the detector can predict, for example People to person and Motorbike to motorcycle. Predictions in the other
COCO classes are ignored. Because enhancement does not move objects, the labels are identical for every input.""")
    rows = [["Aspect", "This project"],
            ["Detector", "COCO-pretrained YOLOv8m [30], frozen weights"],
            ["Dataset", "ExDark [2], 100 images per class × 12 classes = 1,200"],
            ["Mapping", "ExDark classes to supported COCO categories; other predictions ignored"],
            ["Adaptation", "None; no detector retraining on enhanced images"],
            ["Scope", "This detector, these labels and this zero-shot protocol"]]
    table(s, rows, M, 1.85, CW, [3.1, 8.73], size=11.5, row_h=0.65, header=9.5)
    tx(s, M, 6.35, CW, 0.5,
       "A detector fine-tuned on enhanced images is a different experiment and was not run here.",
       10.5, MUTED, italic=True)

    # ---------------------------------------------------------------- B4 references
    s = backup("Selected references", "bibliography", """
SAY: These are the entries cited on the slides, in the report's numbering. The full bibliography is in the report.""")
    refs_l = [
        "[2]  Y. P. Loh, C. S. Chan. Getting to know low-light images with the Exclusively Dark dataset. CVIU, 2019.",
        "[5]  X. Xu, R. Wang, C.-W. Fu, J. Jia. SNR-aware low-light image enhancement. CVPR, 2022.",
        "[7]  Y. Cai, H. Bian, J. Lin, H. Wang, R. Timofte, Y. Zhang. Retinexformer: one-stage Retinex-based transformer "
        "for low-light image enhancement. ICCV, 2023.",
        "[8]  J. Hou, Z. Zhu, J. Hou, H. Liu, H. Zeng, H. Yuan. Global structure-aware diffusion process for low-light "
        "image enhancement. NeurIPS, 2023.",
        "[24]  W. Dong, Y. Min, H. Zhou, J. Chen. Towards scale-aware low-light enhancement via structure-guided "
        "transformer design. CVPRW, 2025.",
        "[25]  G. Fan, Z. Yao, M. Gan. Illumination-aware and structure-guided transformer for low-light image "
        "enhancement. CVIU, 2025.",
    ]
    refs_r = [
        "[26]  X. Pei, Y. Huang, W. Su, F. Zhu, Q. Liu. FFTformer: a spatial-frequency noise aware CNN-transformer for "
        "low-light image enhancement. KBS, 2025.",
        "[27]  M. Zhou, S. Han, J. Luo, X. Zhuang, Q. Mao, Z. Li. Transformer-based and structure-aware dual-stream "
        "network for low-light image enhancement. TOMM, 2025.",
        "[28]  M. Z. Ul Abideen, B. Zhang, R. Liu. Remove the distraction: semantic-SNR guided low-light image "
        "enhancement under flexible supervision. Pattern Recognition, 2026.",
        "[29]  Y. Huang, X. Liao, J. Liang, B. Shi, Y. Xu, P. Le Callet. Detail-preserving diffusion models for "
        "low-light image enhancement. TCSVT, 2025.",
        "[30]  G. Jocher, J. Qiu, A. Chaurasia. Ultralytics YOLO, version 8.0.0, 2023.",
    ]
    for x, items in ((M, refs_l), (6.95, refs_r)):
        tf = _frame(s, x, 1.85, 5.55, 4.9)
        for i, ref in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(12)
            p.line_spacing = 1.12
            r = p.add_run(); r.text = ref
            _style(r, 9.2, INK, False, BODY)
    tx(s, M, 6.75, CW, 0.3,
       "Full entries, including page ranges and DOIs, are in report/refs.bib and the built report.",
       9.5, MUTED, italic=True)

    # ---------------------------------------------------------------- B5 literature
    s = backup("Where this sits in the literature", "related work", """
SAY: This is context, not a comparison. The transformer line is the direct starting point: SNR-Aware, LLFormer and
Retinexformer. The last row matters for the novelty claim: structure-guided and SNR-guided losses already exist, so
this project does not claim a new architecture or a new family of losses. It asks a narrower question about a
target-edge-conditioned weight inside an unchanged pipeline.

No number on this slide compares my results to these papers.""")
    rows = [["Line of work", "Representative methods", "Relation to this study"],
            ["Classical and Retinex priors", "HE, CLAHE [3], LIME [4]", "Baselines; illumination priors"],
            ["Supervised CNNs", "Retinex-Net [11], KinD [12], MIRNet [14]", "Paired training, same data regime"],
            ["Zero-shot methods", "Zero-DCE [15], SCI [16]", "No paired data; compared here"],
            ["Transformer restoration", "SNR-Aware [5], LLFormer [6], Retinexformer [7]", "Direct starting point"],
            ["Diffusion models", "GSAD [8], Diff-Retinex [9]", "Strong quality, high runtime"],
            ["Structure-aware guidance", "SG-LLIE [24], LASGformer [25], FFTFormer [26], RemDiNet [28]",
             "Closest to the loss idea; no direct comparison"]]
    table(s, rows, M, 1.82, CW, [3.1, 4.9, 3.83], size=11, row_h=0.55, header=9.5)
    tx(s, M, 5.72, CW, 0.9,
       "Reference numbers are the report's IEEEtran numbers. The last row bounds the novelty claim: SNR- and "
       "structure-guided objectives already exist, so this project tests a narrower question in an unchanged pipeline.",
       11.5, MUTED, line=1.25)
    s.notes_slide.notes_text_frame.text = (
        "Read this as a map, not a scoreboard. The work starts from Retinexformer, which is a transformer in the "
        "Retinex line.\n\n"
        "The bottom row is the honest positioning. SG-LLIE, LASGformer, FFTFormer and RemDiNet already combine "
        "structure or SNR guidance with enhancement, so I do not claim that idea as new. What is new here is the "
        "controlled question and the evidence, not the architecture.").strip()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "presentation_final_v3.pptx"
    prs.save(path)
    print(f"wrote {path} ({PAGE[0]} slides)")


if __name__ == "__main__":
    build()
