"""
Figures for the third (design-focused) revision of the BTP deck.

Everything here is drawn from committed project images or results/*.csv. No model is run and no
metric is recomputed: the paired plots read the per-image CSVs, the detection and speed charts read
results/detection.csv and results/speed.csv, and the qualitative grid uses the A/E renders produced
earlier from the committed 10k checkpoints.

Output: presentation/assets/v3/*.png
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
OUT = ROOT / "presentation" / "assets" / "v3"
VIS = R / "edge_snr" / "visuals" / "E10" / "components"

NAVY = "#12314f"
ACCENT = "#1f5fa8"
INK = "#1b1f24"
MUTED = "#5d6670"
GREEN = "#1c6b46"
RUST = "#a8442a"
GRID = "#d9dee4"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def retinex():
    """Illustrative Retinex decomposition on a real test frame (Gaussian max-RGB estimate)."""
    img = np.asarray(Image.open(ROOT / "data/LOLv1/Test/input/493.png").convert("RGB"), np.float32) / 255
    lum = img.max(axis=2)
    L = gaussian_filter(lum, sigma=28)
    L = (L - L.min()) / (L.max() - L.min())
    L3 = np.repeat(L[:, :, None], 3, axis=2)
    Rr = np.clip(img / (0.18 + 0.82 * L3), 0, 1)

    # The caption is carried by the slide (numbered "Fig. 1"), so the PNG itself stays caption-free.
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 2.72))
    panels = [(img, "Observed  I"),
              (L3, "Illumination  L  (smoothed max-RGB)"),
              (np.clip(Rr, 0, 1), "Reflectance  R = I / L")]
    for ax, (im, name) in zip(axes, panels):
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(name, fontsize=10, color=INK, pad=6)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.01, wspace=0.03)
    fig.savefig(OUT / "retinex.png", facecolor="white")
    plt.close(fig)


def eq_snr():
    fig = plt.figure(figsize=(11.6, 0.72))
    fig.text(0.5, 0.52,
             r"$g=\mathrm{gray}(I),\quad b=5{\times}5\ \mathrm{mean}(g),\quad "
             r"n=|g-b|,\quad S=b/(n+\varepsilon),\quad r=\mathrm{rank}(S),\quad "
             r"w=1+\alpha\,(1-r),\quad \overline{w}=1$",
             ha="center", va="center", fontsize=14.5, color=NAVY)
    fig.savefig(OUT / "eq_snr.png", transparent=True, bbox_inches="tight")
    plt.close(fig)


def eq_ext():
    fig = plt.figure(figsize=(9.6, 0.86))
    fig.text(0.5, 0.66,
             r"$w=1+\alpha\,(1-r_{\mathrm{SNR}})\,(1-\beta\,e_{\mathrm{target}}),\qquad "
             r"\overline{w}=1$",
             ha="center", va="center", fontsize=18, color=NAVY)
    fig.text(0.5, 0.18,
             r"$\mathcal{L}_{\mathrm{total}}=\mathcal{L}_{\mathrm{edge\text{-}SNR}}"
             r"+\lambda_{\mathrm{grad}}\,\mathcal{L}_{\mathrm{grad}}$",
             ha="center", va="center", fontsize=18, color=NAVY)
    fig.savefig(OUT / "eq_ext.png", transparent=True, bbox_inches="tight")
    plt.close(fig)


def snr_flow():
    """Input, local-residual proxy, SNR rank and weight map for one fixed validation image.

    The rank and weight maps come from scripts/losses.py (the exact functions used in training),
    not from a re-implementation, so the figure cannot drift from the method.
    """
    import sys
    import torch
    sys.path.insert(0, str(ROOT))
    from scripts.losses import snr_map, snr_weights

    name = "r0191aaf4t"
    inp = np.asarray(Image.open(VIS / f"{name}_00_input.png").convert("RGB"), np.float32) / 255
    low = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0)
    gray = low.mean(dim=1, keepdim=True)
    blur = torch.nn.functional.avg_pool2d(gray, 5, stride=1, padding=2, count_include_pad=False)
    resid = (gray - blur).abs()[0, 0].numpy()
    rank = snr_map(low)[0, 0].numpy()
    w = snr_weights(low)[0, 0].numpy()

    fig, axes = plt.subplots(1, 4, figsize=(12.6, 2.95))
    panels = [(inp, "Input  I", None),
              (resid / np.percentile(resid, 99), "Local residual  n = |g − b|", "gray"),
              (rank, "SNR rank  r", "viridis"),
              (w, "Weight  w,  mean = 1", "viridis")]
    for ax, (im, title, cmap) in zip(axes, panels):
        ax.imshow(np.clip(im, 0, 1), cmap=cmap)
        ax.set_title(title, fontsize=10, color=INK, pad=5)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.87, bottom=0.01, wspace=0.03)
    fig.savefig(OUT / "snr_flow.png", facecolor="white")
    plt.close(fig)


def ext_flow():
    name = "r0191aaf4t"
    files = [("_00_input.png", "Input  I"),
             ("_04_snr_rank_map__input_.png", "SNR rank  r  (input)"),
             ("_05_edge_score_from_gt__training_only_signal_.png", "Target edge  e  (train only)"),
             ("_06_final_weight_map.png", "Weight  w  (train only)"),
             ("_02_enhanced_output.png", "Prediction  Ŷ")]
    fig, axes = plt.subplots(1, 5, figsize=(13.0, 2.8))
    for ax, (suffix, title) in zip(axes, files):
        ax.imshow(Image.open(VIS / f"{name}{suffix}"))
        ax.set_title(title, fontsize=10, color=INK, pad=5)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(left=0.003, right=0.997, top=0.88, bottom=0.01, wspace=0.03)
    fig.savefig(OUT / "ext_flow.png", facecolor="white")
    plt.close(fig)


def psnr_pairs():
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.5), gridspec_kw={"width_ratios": [1.25, 1]})
    for ax, (label, n) in zip(axes, [("LOL-v2-syn test  (n = 100)", 100), ("LOL-v1 test  (n = 15)", 15)]):
        ds = "LOLv2-syn-test" if n == 100 else "LOLv1-test"
        a = {r["image"]: float(r["psnr"]) for r in csv.DictReader(open(R / "per_image" / f"A-{ds}_{ds}.csv"))}
        e = {r["image"]: float(r["psnr"]) for r in csv.DictReader(open(R / "per_image" / f"E-{ds}_{ds}.csv"))}
        d = np.array(sorted(e[k] - a[k] for k in a))
        x = np.arange(1, len(d) + 1)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.bar(x, d, width=0.75, color=[GREEN if v > 0 else RUST for v in d], alpha=0.85, linewidth=0)
        mean = d.mean()
        ax.axhline(mean, color=NAVY, lw=1.3, ls="--")
        ax.text(0.02, 0.87, f"mean E − A = {mean:+.4f} dB", transform=ax.transAxes,
                fontsize=9, color=NAVY, va="top")
        ax.set_xlim(0, len(d) + 1)
        ax.set_xlabel("test images, sorted by E − A", fontsize=9)
        ax.set_ylabel("E − A PSNR  [dB]", fontsize=9)
        ax.set_title(label, fontsize=10.5, color=INK, loc="left")
        ax.tick_params(labelsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.6, alpha=0.8)
        ax.set_axisbelow(True)
        wins = int((d > 0).sum())
        ax.text(0.02, 0.95, f"E wins {wins}/{len(d)}", transform=ax.transAxes,
                fontsize=9, color=INK, va="top")
    fig.subplots_adjust(left=0.055, right=0.99, top=0.90, bottom=0.16, wspace=0.20)
    fig.savefig(OUT / "psnr_pairs.png", facecolor="white")
    plt.close(fig)


def detection():
    rows = {r["method"]: r for r in csv.DictReader(open(R / "detection.csv"))}
    order = [("raw", "Raw input"), ("retinexformer", "Retinexformer"),
             ("sci", "SCI"), ("zerodce", "Zero-DCE")]
    labels = [lab for _, lab in order]
    map50 = [float(rows[k]["mAP50"]) for k, _ in order]
    rec = [float(rows[k]["recall"]) for k, _ in order]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.0), sharey=True)
    for ax, vals, title in [(axes[0], map50, "mAP50"), (axes[1], rec, "Recall")]:
        y = np.arange(len(labels))[::-1]
        ax.barh(y, vals, height=0.62, color=ACCENT, alpha=0.9, linewidth=0)
        ax.barh([y[0]], [vals[0]], height=0.62, color=NAVY, linewidth=0)
        for yy, v in zip(y, vals):
            ax.text(v + 0.012, yy, f"{v:.3f}", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 0.78)
        ax.set_title(title, fontsize=10.5, loc="left", color=INK)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9.5)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.20, right=0.98, top=0.88, bottom=0.12, wspace=0.08)
    fig.savefig(OUT / "detection.png", facecolor="white")
    plt.close(fig)


def speed():
    rows = {r["method"]: r for r in csv.DictReader(open(R / "speed.csv"))}
    order = [("SCI (medium)", "SCI", 1),
             ("Zero-DCE", "Zero-DCE", 1),
             ("Retinexformer", "Retinexformer", 1),
             ("LLFormer", "LLFormer", 1),
             ("GSAD (LOLv2-real weights, 10 sampling steps)", "GSAD, 10 steps", 1),
             ("GSAD (LOLv1 weights, 20 sampling steps)", "GSAD, 20 steps", 1)]
    names = [lab for _, lab, _ in order][::-1]
    ms = [float(rows[k]["ms_per_image"]) for k, _, _ in order][::-1]
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    y = np.arange(len(names))
    ax.barh(y, ms, height=0.6, color=[NAVY if n == "Retinexformer" else ACCENT for n in names], linewidth=0)
    ax.set_xscale("log")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(0.7, 20000)
    ax.set_xlabel("milliseconds per 600×400 image (log scale)", fontsize=9)
    for yy, v in zip(y, ms):
        ax.text(v * 1.18, yy, f"{v/1000:.2f} s" if v >= 1000 else f"{v:g} ms",
                va="center", fontsize=8.5, color=INK)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.28, right=0.97, top=0.97, bottom=0.19)
    fig.savefig(OUT / "speed.png", facecolor="white")
    plt.close(fig)


def noise_strip():
    """Same dark crop, four panels: as-captured input, x6 gain, Zero-DCE, ground truth.

    The crop is the same deterministic choice used for the v1/v2 figure: among dark windows of the
    input, the one where Zero-DCE has the most high-frequency energy beyond the ground truth.
    """
    from PIL import ImageFilter

    stem = "79"
    inp = Image.open(ROOT / f"data/LOLv1/Test/input/{stem}.png").convert("RGB")
    zd = Image.open(R / f"zerodce/LOLv1/{stem}.png").convert("RGB")
    gt = Image.open(ROOT / f"data/LOLv1/Test/target/{stem}.png").convert("RGB")

    def hf(im):
        g = np.asarray(im.convert("L"), np.float32)
        return np.abs(g - np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(2)), np.float32))

    excess = hf(zd) - hf(gt)
    lum = np.asarray(inp.convert("L"), np.float32)
    bw, bh, best = 140, 100, None
    dark_cut = np.quantile(lum, 0.4)
    for y0 in range(0, inp.height - bh, 10):
        for x0 in range(0, inp.width - bw, 10):
            if lum[y0:y0 + bh, x0:x0 + bw].mean() <= dark_cut:
                score = excess[y0:y0 + bh, x0:x0 + bw].mean()
                if best is None or score > best[0]:
                    best = (score, x0, y0)
    box = (best[1], best[2], best[1] + bw, best[2] + bh)

    boosted = np.asarray(inp.crop(box), np.float32) * 6
    # Two lines per panel: what it is, then what role it plays in the comparison.
    panels = [("Input\nas captured", inp.crop(box)),
              ("Input × 6\nfixed brightness gain",
               Image.fromarray(np.clip(boosted, 0, 255).astype(np.uint8))),
              ("Zero-DCE\nlearned enhancement", zd.crop(box)),
              ("Ground truth\nnormal-light reference", gt.crop(box))]

    fig, axes = plt.subplots(1, 4, figsize=(7.4, 1.78), dpi=300)
    for ax, (label, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID); sp.set_linewidth(0.8)
        head, role = label.split("\n")
        # two separate lines with clear leading, both above the panel
        ax.text(0.5, 1.185, head, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8.6, color=INK)
        ax.text(0.5, 1.045, role, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.2, color=MUTED, style="italic")
    fig.subplots_adjust(left=0.004, right=0.996, top=0.735, bottom=0.01, wspace=0.02)
    fig.savefig(OUT / "noise_strip.png", dpi=300, facecolor="white")
    plt.close(fig)


def train_flow():
    """Training framework: where the two conditioning signals enter the loss.

    Nothing here is a new architecture. The low-light input feeds the unchanged network and, separately, the
    local SNR rank. The clean target feeds the Sobel edge score and the reconstruction reference. Both signals
    set loss weights; the model itself is untouched.
    """
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(11.5, 4.05), dpi=300)
    ax.set_xlim(0, 115); ax.set_ylim(0, 42); ax.axis("off")

    def box(x0, y0, x1, y1, head, sub=None, fill="white", dashed=False, edge=NAVY, lw=1.1, size=9.6):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                    boxstyle="round,pad=0,rounding_size=1.1",
                                    linewidth=lw, edgecolor=edge, facecolor=fill,
                                    linestyle=(0, (4, 2.5)) if dashed else "-"))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if sub:
            ax.text(cx, cy + 1.05, head, ha="center", va="center", fontsize=size, color=INK)
            ax.text(cx, cy - 1.45, sub, ha="center", va="center", fontsize=7.9, color=MUTED, style="italic")
        else:
            ax.text(cx, cy, head, ha="center", va="center", fontsize=size, color=INK)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                     lw=1.0, color=MUTED, shrinkA=0, shrinkB=0))

    def elbow(pts):
        for a, b in zip(pts[:-2], pts[1:-1]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=MUTED, lw=1.0, solid_capstyle="butt")
        arrow(*pts[-2], *pts[-1])

    ax.text(1.5, 40.4, "TRAINING", fontsize=8, color=ACCENT, fontweight="bold")
    ax.plot([1.5, 17.5], [39.2, 39.2], color=ACCENT, lw=1.4)

    box(2, 32, 16, 38, "Low-light input", "I")
    box(22, 32, 44, 38, "Retinexformer", "architecture unchanged", fill="#eef1f5")
    box(50, 32, 64, 38, "Prediction", "Ŷ")
    box(22, 20, 44, 26, "SNR rank", "r from the local residual")
    box(50, 14, 64, 20, "Clean target", "Y · training only", dashed=True)
    box(70, 14, 84, 20, "Sobel edge score", "e from Y")
    box(86, 2, 114, 8, "Update the same parameters", "no new layers, no new inputs")

    # loss box, left-aligned text so the incoming arrows never touch the words
    ax.add_patch(FancyBboxPatch((92, 10), 22, 28, boxstyle="round,pad=0,rounding_size=1.1",
                                linewidth=1.4, edgecolor=NAVY, facecolor="#f5f7fa"))
    ax.text(94.6, 34.6, "Training objective", fontsize=9.6, color=NAVY, fontweight="bold")
    ax.text(94.6, 30.2, r"$L=\sum_i w_i\,|\hat{Y}_i-Y_i|+\lambda\,|\nabla\hat{Y}-\nabla Y|$",
            fontsize=9.6, color=INK)
    ax.text(94.6, 26.2, r"$w=1+\alpha\,(1-r)(1-\beta\,e)$", fontsize=9.6, color=INK)
    ax.text(94.6, 21.4, "α = 1.0   β = 0.5   λ = 0.1", fontsize=8.2, color=MUTED)
    ax.text(94.6, 15.2, "Y enters only here,", fontsize=7.8, color=MUTED, style="italic")
    ax.text(94.6, 12.4, "never at inference", fontsize=7.8, color=MUTED, style="italic")

    arrow(16, 35, 22, 35)          # input -> network
    arrow(44, 35, 50, 35)          # network -> prediction
    arrow(64, 35, 92, 35)          # prediction -> loss
    elbow([(9, 32), (9, 23), (22, 23)])   # input -> SNR rank
    arrow(44, 23, 92, 23)          # rank -> loss
    arrow(64, 17, 70, 17)          # target -> sobel
    arrow(84, 17, 92, 17)          # sobel -> loss
    elbow([(57, 14), (57, 11.6), (92, 11.6)])  # target -> loss
    arrow(100, 10, 100, 8)         # loss -> update

    fig.subplots_adjust(left=0.006, right=0.994, top=0.99, bottom=0.01)
    fig.savefig(OUT / "train_flow.png", dpi=300, facecolor="white")
    plt.close(fig)


def qualitative():
    cases = [("22", "largest gain", "+0.0515 dB"),
             ("55", "median", "+0.0008 dB"),
             ("493", "largest loss", "−0.0602 dB")]
    cols = [("input", "Input"), ("released", "Released Retinexformer"), ("A", "A: L1"),
            ("E", "E: edge-SNR + grad"), ("gt", "Ground truth")]
    fig = plt.figure(figsize=(13.3, 6.0))
    left, right, top, bottom = 0.004, 0.996, 0.935, 0.02
    w = (right - left) / 5
    h = (top - bottom) / 3
    for i, (stem, label, delta) in enumerate(cases):
        imgs = [ROOT / "data/LOLv1/Test/input" / f"{stem}.png",
                R / "retinexformer" / "LOLv1" / f"{stem}.png",
                ROOT / "presentation" / "assets" / "v2" / "A_LoLv1" / f"{stem}.png",
                ROOT / "presentation" / "assets" / "v2" / "E_LoLv1" / f"{stem}.png",
                ROOT / "data/LOLv1/Test/target" / f"{stem}.png"]
        for j, (_, title) in enumerate(cols):
            ax = fig.add_axes([left + j * w, top - (i + 1) * h, w * 0.992, h * 0.985])
            ax.imshow(Image.open(imgs[j]))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#c3cad2"); sp.set_linewidth(0.6)
            if i == 0:
                ax.set_title(title, fontsize=10.5, color=INK, pad=5)
            if j == 0:
                ax.text(0.03, 0.97, f"{label},  E−A {delta}", transform=ax.transAxes,
                        fontsize=8.6, color="white", va="top", ha="left",
                        bbox=dict(facecolor="black", alpha=0.55, pad=2.2, edgecolor="none"))
    fig.savefig(OUT / "qualitative.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    noise_strip()
    train_flow()
    OUT.mkdir(parents=True, exist_ok=True)
    retinex(); eq_snr(); eq_ext(); snr_flow(); ext_flow(); psnr_pairs()
    detection(); speed(); qualitative()
    for p in sorted(OUT.glob("*.png")):
        print(p.name, Image.open(p).size)
