"""
Figures for the panel-impact revision of the presentation.

All inputs are project images or committed CSV values. No evaluation is performed here.

Outputs in report/figures/:
    decomposition_diagram.png   Retinex illustrative decomposition
    snr_proxy_panels.png        input / residual proxy / SNR rank / SNR weights
    ext_map_panels.png          input / SNR rank / target edge (training only) / weights / prediction
    qualitative_ae.png          input / released RF / A / E / ground truth for three fixed cases
    speed_chart.png             log-scale inference time chart
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "figures"
VIS = ROOT / "results" / "edge_snr" / "visuals" / "E10" / "components"
AS = ROOT / "presentation" / "assets" / "v2"


def decomposition():
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.axis("off")
    boxes = [(0.02, "Observed image I", "#dbeafe"), (0.28, "Reflectance R\n(true surface colour)", "#bbf7d0"),
             (0.54, "Illumination L\n(light on scene)", "#fde68a"), (0.80, "Reconstructed\nI = R ⊙ L", "#dbeafe")]
    for x, label, color in boxes:
        ax.add_patch(plt.Rectangle((x, 0.25), 0.18, 0.5, facecolor=color, edgecolor="#1e3a8a", lw=1.2))
        ax.text(x + 0.09, 0.5, label, ha="center", va="center", fontsize=9)
    for x in (0.20, 0.46, 0.72):
        ax.annotate("", xy=(x + 0.08, 0.5), xytext=(x, 0.5),
                    arrowprops=dict(arrowstyle="->", lw=1.4, color="#1e3a8a"))
    ax.text(0.02, 0.92, "A useful model — not a perfectly identifiable physical separation in every real image.",
            fontsize=8, color="#b91c1c")
    ax.set_xlim(0, 1); ax.set_ylim(0.1, 1.0)
    fig.tight_layout(); fig.savefig(FIG / "decomposition_diagram.png", dpi=180); plt.close(fig)


def snr_proxy():
    name = "r0281b52at"
    inp = np.asarray(Image.open(VIS / f"{name}_00_input.png").convert("RGB"), dtype=np.float32) / 255
    gray = inp.mean(axis=2)
    from scipy.ndimage import uniform_filter
    blur = uniform_filter(gray, size=5, mode="reflect")
    resid = np.abs(gray - blur)
    snr = blur / (resid + 1e-4)
    flat = snr.ravel()
    rank = np.empty_like(flat)
    order = np.argsort(flat, kind="stable")
    rank[order] = np.arange(len(flat)) / max(1, len(flat) - 1)
    rank = rank.reshape(snr.shape)
    w = 1 + (1 - rank)
    w /= w.mean()
    panels = [(inp, "Low-light input I"),
              (resid / np.percentile(resid, 99), "Local residual n = |g − blur(g)|"),
              (rank, "SNR rank r (low → high)"),
              (w, "SNR weights w (mean = 1)")]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 2.7))
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(np.clip(im, 0, 1), cmap="gray")
        ax.set_title(title, fontsize=9); ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / "snr_proxy_panels.png", dpi=180); plt.close(fig)


def ext_maps():
    name = "r039a851bt"
    files = [("_00_input.png", "Input"), ("_04_snr_rank_map__input_.png", "SNR rank (input)"),
             ("_05_edge_score_from_gt__training_only_signal_.png", "Target edge (training only)"),
             ("_06_final_weight_map.png", "Final weight (training only)"),
             ("_02_enhanced_output.png", "Prediction E")]
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.7))
    for ax, (suffix, title) in zip(axes, files):
        ax.imshow(Image.open(VIS / f"{name}{suffix}")); ax.set_title(title, fontsize=9); ax.axis("off")
    fig.text(0.5, 0.02, "Clean-target edge and weight maps are training-only supervisory signals; never inputs at inference.",
             ha="center", fontsize=9, color="#b91c1c")
    fig.tight_layout(rect=[0, 0.08, 1, 1]); fig.savefig(FIG / "ext_map_panels.png", dpi=180); plt.close(fig)


def qualitative():
    cases = [("22", "largest E−A gain", "+0.0515 dB"),
             ("55", "median E−A case", "+0.0008 dB"),
             ("493", "largest E−A loss", "−0.0602 dB")]
    cols = [("input", "Input"), ("released", "Released Retinexformer"), ("A", "A: L1 fine-tuned"),
            ("E", "E: edge-SNR + grad"), ("gt", "Ground truth")]
    fig, axes = plt.subplots(3, 5, figsize=(13, 6.6))
    for i, (stem, label, delta) in enumerate(cases):
        imgs = [ROOT / "data/LOLv1/Test/input" / f"{stem}.png",
                ROOT / "results/retinexformer/LOLv1" / f"{stem}.png",
                AS / "A_LoLv1" / f"{stem}.png", AS / "E_LoLv1" / f"{stem}.png",
                ROOT / "data/LOLv1/Test/target" / f"{stem}.png"]
        for j, (_, title) in enumerate(cols):
            ax = axes[i, j]
            if imgs[j].exists():
                ax.imshow(Image.open(imgs[j]))
            ax.axis("off")
            if i == 0:
                ax.set_title(title, fontsize=9)
            if j == 4:
                ax.text(1.02, 0.5, f"{label}\nE−A {delta}", transform=ax.transAxes,
                        fontsize=8, va="center", color="#1e3a8a")
    fig.suptitle("Fixed transparent selection from paired LOL-v1 per-image PSNR (not chosen for appearance)",
                 fontsize=10)
    fig.subplots_adjust(wspace=0.02, hspace=0.12)
    fig.savefig(FIG / "qualitative_ae.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def speed():
    names = ["SCI", "Zero-DCE", "Retinexformer", "LLFormer", "GSAD 10 steps", "GSAD 20 steps"]
    ms = [1.5, 19.1, 151.3, 874.4, 2360, 4870]
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    y = np.arange(len(names))
    ax.barh(y, ms, color="#2a78d6")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)
    ax.set_xscale("log"); ax.set_xlabel("ms per 600×400 image (log scale)", fontsize=9)
    ax.invert_yaxis()
    for i, v in enumerate(ms):
        ax.text(v * 1.15, i, f"{v:g}" if v < 1000 else f"{v/1000:.2f} s", va="center", fontsize=8)
    ax.set_xlim(0.8, 20000)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout(); fig.savefig(FIG / "speed_chart.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    decomposition(); snr_proxy(); ext_maps(); qualitative(); speed()
    for n in ("decomposition_diagram.png", "snr_proxy_panels.png", "ext_map_panels.png",
              "qualitative_ae.png", "speed_chart.png"):
        print("saved", FIG / n)
