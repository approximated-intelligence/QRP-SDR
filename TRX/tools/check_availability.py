"""Checks JLCPCB stock availability for all parts instantiated in the active TRX designs."""

import argparse
import sqlite3
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ssot

DB_PATH = Path("third_party/jlcpcb-parts-database/db_build/jlcpcb-components.sqlite3")
DESIGNS = (Path("src/trx_v4_ja2gqp_pure.py"), Path("src/trx_v4_unified_cell.py"))


def _collect_usage(
    design_paths: tuple[Path, ...],
) -> tuple[Counter[str], dict[str, str]]:
    counts: Counter[str] = Counter()
    names: dict[str, str] = {}
    for dp in design_paths:
        if not dp.is_file():
            continue
        design_counts: Counter[str] = Counter()
        for info in ssot.load_design(dp).get("parts", {}).values():
            lcsc = info.get("lcsc")
            if isinstance(lcsc, str) and lcsc.startswith("C"):
                design_counts[lcsc] += 1
                names.setdefault(
                    lcsc, str(info.get("part") or info.get("value") or lcsc)
                )
        for lcsc, qty in design_counts.items():
            counts[lcsc] = max(counts[lcsc], qty)
    return (counts, names)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check JLCPCB component availability for active designs."
    )
    parser.add_argument(
        "--boards",
        type=int,
        default=5,
        help="Target PCB assembly quantity (default: 5)",
    )
    parser.add_argument(
        "--min-buffer",
        type=int,
        default=20,
        help="Minimum extra stock buffer (default: 20)",
    )
    parser.add_argument("--verbose", action="store_true", help="Also print OK parts")
    args = parser.parse_args()
    if not DB_PATH.is_file():
        print(f"FAILED (missing DB): {DB_PATH}", flush=True)
        sys.exit(1)
    counts, names = _collect_usage(DESIGNS)
    conn = sqlite3.connect(DB_PATH)
    issues = 0
    for lcsc, per_board in sorted(counts.items()):
        raw_need = per_board * args.boards
        needed = per_board * args.boards + args.min_buffer
        row = conn.execute(
            "SELECT mfr, stock, basic, preferred FROM jlc_components WHERE lcsc = ?",
            (int(lcsc[1:]),),
        ).fetchone()
        if row is None:
            print(
                f"GLOBAL   | {lcsc:11s} | {names[lcsc]:24s} | qty/bd={per_board:<2d} | need={raw_need:<3d} | Not in local DB",
                flush=True,
            )
            continue
        mfr, stock, basic, preferred = row
        tier = "basic" if basic else "preferred" if preferred else "extended"
        status = (
            "OK      " if stock >= needed else "LOW_STK " if stock > 0 else "NO_STOCK"
        )
        if status != "OK      ":
            issues += 1
        if args.verbose or status != "OK      ":
            print(
                f"{status} | {lcsc:11s} | {names[lcsc]:24s} | {mfr:20s} | qty/bd={per_board:<2d} | need={raw_need:<3d} | stk={stock:<6d} | {tier}",
                flush=True,
            )
    print(
        f"\nChecked {len(counts)} unique LCSC parts for {args.boards} boards; {issues} stock issues.",
        flush=True,
    )
    sys.exit(1 if issues else 0)


if __name__ == "__main__":
    main()
