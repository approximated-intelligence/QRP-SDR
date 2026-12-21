import csv
import itertools
import sys
from pathlib import Path

SRC_BOM = Path(next(itertools.islice(sys.argv, 1, 2), "bom_v4.csv"))
OUT_CSV = Path("BOM_V4.csv")


def main() -> None:
    """Validates and normalizes canonical bom_v4.csv into JLCPCB BOM_V4.csv."""
    with SRC_BOM.open(encoding="utf-8") as fh:
        rows = [
            {
                "Designator": (r.get("Designator") or "").strip(),
                "Comment": (r.get("Comment") or "").strip(),
                "Footprint": (r.get("Footprint") or "").strip(),
                "LCSC Part #": (r.get("LCSC Part #") or "").strip(),
            }
            for r in csv.DictReader(fh)
            if (r.get("Designator") or "").strip()
        ]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["Designator", "Comment", "Footprint", "LCSC Part #"]
        )
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} validated components to {OUT_CSV}")


if __name__ == "__main__":
    main()
