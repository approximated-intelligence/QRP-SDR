"""Packs JLCPCB Gerber and Excellon drill files into a release ZIP archive."""

import sys
import zipfile
from pathlib import Path

ALLOWED_EXTS = frozenset(
    {".gtl", ".g1", ".g2", ".gbl", ".gts", ".gbs", ".gto", ".gbo", ".gm1", ".drl"}
)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-zip", type=Path, required=True)
    ap.add_argument("--jlcpcb-dir", type=Path, required=True)
    ns = ap.parse_args()
    ns.out_zip.parent.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(ns.jlcpcb_dir.iterdir()) if p.suffix in ALLOWED_EXTS]
    if len(files) < 10:
        sys.exit(
            f"FAILED: expected >=10 Gerber/drill files in {ns.jlcpcb_dir}, found {len(files)}"
        )
    with zipfile.ZipFile(ns.out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, p.name)
    print(f"Packed {len(files)} files into {ns.out_zip}", flush=True)


if __name__ == "__main__":
    main()
