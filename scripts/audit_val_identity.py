"""
Identity audit for the external validation subset (LOL-v2 Synthetic Train).

Checks the normal-light targets (and low-light inputs) of LOL-v2-syn Train against:
  - LOL-v1 Train, LOL-v1 Test, LOL-v2-syn Test
using (a) exact SHA1 of file bytes and (b) a perceptual average-hash with Hamming distance
<= HAMMING_TOL. Images flagged by either test are excluded from the recommended validation list.

This is a screening/identity check, not a claim that any two photographs are legally identical.

Run:
    python scripts/audit_val_identity.py

Outputs:
    results/val_identity_audit.json      full report
    configs/edge_snr/val_syn_train_100.txt   recommended validation pair names (up to 100)
"""

import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
HAMMING_TOL = 5
N_VAL = 100

SETS = {
    "syn_train": ("data/LOLv2/Synthetic/Train/Low", "data/LOLv2/Synthetic/Train/Normal"),
    "syn_test": ("data/LOLv2/Synthetic/Test/Low", "data/LOLv2/Synthetic/Test/Normal"),
    "v1_train": ("data/LOLv1/Train/input", "data/LOLv1/Train/target"),
    "v1_test": ("data/LOLv1/Test/input", "data/LOLv1/Test/target"),
}
EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def sha1(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()


def ahash(path):
    """64-bit average hash of a grayscale 8x8 thumbnail."""
    img = Image.open(path).convert("L").resize((8, 8), Image.LANCZOS)
    px = list(img.getdata())
    avg = sum(px) / len(px)
    bits = 0
    for i, v in enumerate(px):
        if v > avg:
            bits |= 1 << i
    return bits


def hamming(a, b):
    return (a ^ b).bit_count()


def index_set(low_dir, gt_dir):
    lows = {p.name: p for p in Path(low_dir).iterdir() if p.suffix.lower() in EXTS}
    gts = {p.name: p for p in Path(gt_dir).iterdir() if p.suffix.lower() in EXTS}
    names = sorted(set(lows) & set(gts))
    out = {}
    for n in names:
        out[n] = {
            "low_sha1": sha1(lows[n]), "gt_sha1": sha1(gts[n]),
            "low_ahash": ahash(lows[n]), "gt_ahash": ahash(gts[n]),
        }
    return out


def main():
    indexed = {}
    for name, (ld, gd) in SETS.items():
        indexed[name] = index_set(ld, gd)
        print(f"{name}: {len(indexed[name])} pairs")

    candidates = indexed["syn_train"]
    conflicts = {}
    for n, rec in candidates.items():
        hits = []
        for other in ("v1_train", "v1_test", "syn_test"):
            for m, orec in indexed[other].items():
                if rec["gt_sha1"] == orec["gt_sha1"]:
                    hits.append((other, m, "exact-gt"))
                elif hamming(rec["gt_ahash"], orec["gt_ahash"]) <= HAMMING_TOL:
                    hits.append((other, m, "near-gt"))
                elif rec["low_sha1"] == orec["low_sha1"]:
                    hits.append((other, m, "exact-low"))
        if hits:
            conflicts[n] = hits

    clean = sorted(n for n in candidates if n not in conflicts)
    chosen = clean[:N_VAL]
    print(f"conflicts: {len(conflicts)} | clean candidates: {len(clean)} | chosen: {len(chosen)}")

    out_json = ROOT / "results" / "val_identity_audit.json"
    out_json.write_text(json.dumps({
        "hamming_tolerance": HAMMING_TOL,
        "set_sizes": {k: len(v) for k, v in indexed.items()},
        "n_conflicts": len(conflicts),
        "conflicts": conflicts,
        "n_clean": len(clean),
        "chosen_validation_names": chosen,
    }, indent=2) + "\n")
    list_path = ROOT / "configs" / "edge_snr" / "val_syn_train_100.txt"
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text("\n".join(chosen) + "\n")
    print("wrote", out_json, "and", list_path)


if __name__ == "__main__":
    main()
