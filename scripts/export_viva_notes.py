"""
Export slide-by-slide speaker notes from presentation/presentation_final_revised.pptx.

The revised deck carries its notes in the PPTX itself; this script makes a plain-text companion
that matches the 22-slide structure exactly.

Usage:
    python scripts/export_viva_notes.py
"""

from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "presentation" / "presentation_final_revised.pptx"
OUT = ROOT / "presentation" / "viva_prep_revised.md"


def main():
    prs = Presentation(SRC)
    lines = [
        "# Viva preparation — revised 22-slide deck",
        "",
        "Generated from the speaker notes embedded in `presentation_final_revised.pptx`.",
        "Open `presentation_final_revised.pdf` alongside this file and read one slide at a time.",
        "All numbers are traceable to `results/*.csv`; `python scripts/check_numbers.py` verifies this.",
        "",
    ]
    for i, slide in enumerate(prs.slides, 1):
        title = ""
        for sh in slide.shapes:
            if sh.has_text_frame and sh.text_frame.text.strip():
                parts = [ln.strip() for ln in sh.text_frame.text.splitlines() if ln.strip()]
                if parts:
                    title = parts[0]
                    break
        notes = slide.notes_slide.notes_text_frame.text.strip() if slide.has_notes_slide else ""
        lines += [f"## Slide {i} — {title}", "", notes or "(no notes)", "",
                  "-" * 100, ""]
    OUT.write_text("\n".join(lines) + "\n")
    print("wrote", OUT, f"({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
