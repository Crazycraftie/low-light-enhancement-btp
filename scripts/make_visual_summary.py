"""
Build side-by-side comparison grids for the fixed-rule illustration cases.

Rows = the cases chosen by scripts/select_visual_cases.py (chosen before any image was viewed).
Columns = input, ground truth and the enhanced outputs of the 7 trained checkpoints.

This is ILLUSTRATION ONLY. It is not an evaluation and must not be used to claim which loss is
better; the quantitative evidence is in results/edge_snr/VALIDATION.md and DURABILITY.md.

Usage:
    python scripts/make_visual_summary.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
V = ROOT / "results" / "edge_snr" / "visuals"
OUT = ROOT / "results" / "figures" / "edge_snr"
CASES = ROOT / "results" / "edge_snr" / "visual_cases.json"

VARIANTS = ["A10", "B10", "C10", "D10", "E10", "A20", "E20"]
COLS = ["input", "GT"] + VARIANTS


def component(variant, image, kind):
    return V / variant / "components" / f"{image}_{kind}.png"


def main():
    import json
    cases = json.loads(CASES.read_text())
    images = []
    for names in cases.values():
        for name in names:
            if name not in images:
                images.append(name)

    OUT.mkdir(parents=True, exist_ok=True)
    for image in images:
        fig, axes = plt.subplots(2, 5, figsize=(16, 7))
        for ax in axes.ravel():
            ax.axis("off")
        for j, col in enumerate(COLS):
            ax = axes.ravel()[j]
            if col == "input":
                p, title = component("A10", image, "00_input"), "Input"
            elif col == "GT":
                p, title = component("A10", image, "01_ground_truth"), "Ground truth"
            else:
                p, title = component(col, image, "02_enhanced_output"), col
            if p.exists():
                ax.imshow(Image.open(p))
            ax.set_title(title, fontsize=10)
        fig.suptitle(f"Illustration case {image} — not an evaluation", fontsize=11)
        fig.tight_layout()
        target = OUT / f"case_{image}.png"
        fig.savefig(target, dpi=100)
        plt.close(fig)
        print("saved", target)


if __name__ == "__main__":
    main()
