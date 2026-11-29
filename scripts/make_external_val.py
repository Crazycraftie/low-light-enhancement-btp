"""
Build the fixed external validation folder from the audited name list.

The names were screened by scripts/audit_val_identity.py against LOL-v1 Train, LOL-v1 Test and
LOL-v2-syn Test (exact SHA1 + perceptual near-duplicate). This script only links/copies those
already-audited pairs into a standalone folder so the trainer can read them via --val-data.

Run:
    python scripts/make_external_val.py \
        --source data/LOLv2/Synthetic/Train \
        --names configs/edge_snr/val_syn_train_100.txt \
        --out data/val_external/LOLv2_syn

Use --copy instead of symlinks on filesystems that do not allow them (e.g. some Windows setups).
"""

import argparse
import os
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="folder containing Low/ and Normal/")
    ap.add_argument("--names", required=True, help="one audited pair filename per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--copy", action="store_true", help="copy files instead of symlinking")
    args = ap.parse_args()

    source = Path(args.source)
    names = [n.strip() for n in Path(args.names).read_text().splitlines() if n.strip()]
    out = Path(args.out)
    for sub in ("Low", "Normal"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    missing = []
    for name in names:
        for sub, src_sub in (("Low", "Low"), ("Normal", "Normal")):
            src = source / src_sub / name
            dst = out / sub / name
            if not src.is_file():
                missing.append(str(src))
                continue
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if args.copy:
                shutil.copyfile(src, dst)
            else:
                os.symlink(src.resolve(), dst)
    if missing:
        raise FileNotFoundError(f"missing source files: {missing[:5]} (total {len(missing)})")
    print(f"{len(names)} pairs -> {out} ({'copies' if args.copy else 'symlinks'})")


if __name__ == "__main__":
    main()
