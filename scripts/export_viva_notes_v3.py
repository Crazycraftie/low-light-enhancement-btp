"""
Export slide-by-slide speaker notes from presentation/presentation_final_v3.pptx.

The v3 deck carries its notes in the PPTX itself; this script makes a plain-text companion that
matches the deck slide for slide. The "Anticipated questions" appendix is hand-written, so
it is carried over unchanged from the existing file.

Usage:
    python scripts/export_viva_notes_v3.py
"""

from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "presentation" / "presentation_final_v3.pptx"
OUT = ROOT / "presentation" / "viva_prep_v3.md"
RULE = "-" * 100


def main():
    prs = Presentation(SRC)

    # keep the hand-written Q&A appendix from the previous version, if there is one
    appendix = ""
    if OUT.exists():
        old = OUT.read_text()
        if "# Anticipated questions" in old:
            appendix = old[old.index("# Anticipated questions"):].rstrip() + "\n"

    lines = [
        f"# Viva preparation — v3 deck ({len(prs.slides)} slides)",
        "",
        "Generated from the speaker notes embedded in `presentation_final_v3.pptx`.",
        "Open `presentation_final_v3.pdf` alongside this file and read one slide at a time.",
        "Every number is traceable to `results/*.csv`; `python scripts/check_numbers.py` verifies this.",
        "",
    ]
    for i, slide in enumerate(prs.slides, 1):
        # the deck titles backup slides B1..B4 by hand; mirror the footer text
        label = f"Slide {i}"
        for shp in slide.shapes:
            if shp.has_text_frame and shp.text_frame.text.startswith("B") and len(shp.text_frame.text) <= 3:
                label = f"Slide {shp.text_frame.text}"
                break
        # the title is the largest-font text in the header band; dividers put it lower, so fall
        # back to the largest font anywhere on the slide
        def biggest(max_top):
            found, size = "", 0.0
            for shp in slide.shapes:
                if not shp.has_text_frame or not shp.text_frame.text or shp.top is None:
                    continue
                if shp.top >= 914400 * max_top:
                    continue
                if len(shp.text_frame.text.strip()) <= 3:  # divider numerals "I"/"II"
                    continue
                for p in shp.text_frame.paragraphs:
                    for r in p.runs:
                        if r.font.size and r.font.size.pt > size:
                            size = r.font.size.pt
                            found = " ".join(t.strip() for t in shp.text_frame.text.split("\n"))
            return found, size

        title, best = biggest(1.5)
        if not title:
            title, best = biggest(1e6)
        notes = slide.notes_slide.notes_text_frame.text.strip() if slide.has_notes_slide else ""
        lines += [f"## {label} — {title}".rstrip(" —"), ""]
        lines += [notes if notes else "_(no notes)_", "", RULE, ""]

    if appendix:
        lines.append(appendix)
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
