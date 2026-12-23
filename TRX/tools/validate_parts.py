"""Validates all LCSC part numbers in src/library/parts/*.py against jlcpcb-components.sqlite3."""

import ast
import re
import sqlite3
from pathlib import Path
from typing import NamedTuple

PARTS_DIR = Path("src/library/parts")
DB_CANDIDATES = (
    Path("jlcpcb-components.sqlite3"),
    Path("tools/jlcpcb-components.sqlite3"),
    Path.home() / ".cache/jlcpcb/jlcpcb-components.sqlite3",
)
PKG_TOKENS = (
    "0201",
    "0402",
    "0603",
    "0805",
    "1206",
    "1210",
    "1812",
    "2512",
    "SOT-23-5",
    "SOT-23-6",
    "SOT-23",
    "SC-70",
    "SOD-123",
    "SOD-323",
    "MSOP-10",
    "TSSOP-16",
    "TSSOP-20",
    "UFQFPN-48",
    "QFN",
    "WSON",
    "DFN",
)


class PartSpec(NamedTuple):
    file: str
    cls_name: str
    lcsc: str
    value: str
    footprint: str
    desc: str


def _find_db() -> Path:
    for p in DB_CANDIDATES:
        if p.is_file():
            return p
    found = list(Path(".").rglob("jlcpcb-components.sqlite3"))
    if found:
        return found[0]
    raise FileNotFoundError("jlcpcb-components.sqlite3 not found")


def _extract_parts() -> list[PartSpec]:
    specs: list[PartSpec] = []
    for py_file in sorted(PARTS_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            kw_map: dict[str, str] = {}
            for kw in node.keywords:
                if (
                    kw.arg
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    kw_map[kw.arg] = kw.value.value
            if "lcsc" not in kw_map:
                continue
            desc = ""
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Name)
                    and (dec.func.id == "description")
                    and dec.args
                    and isinstance(dec.args[0], ast.Constant)
                    and isinstance(dec.args[0].value, str)
                ):
                    desc = dec.args[0].value
            specs.append(
                PartSpec(
                    file=py_file.name,
                    cls_name=node.name,
                    lcsc=kw_map["lcsc"],
                    value=kw_map.get("value", ""),
                    footprint=kw_map.get("footprint", ""),
                    desc=desc,
                )
            )
    return specs


def _norm_val(text: str) -> set[str]:
    return {
        m.group(0).lower().replace(" ", "")
        for m in re.finditer(
            "\\b\\d+(?:\\.\\d+)?\\s*(?:p|n|u|µ|m|k|r|ω|ohm|h|f|v|a)\\b",
            text,
            re.IGNORECASE,
        )
    }


def _extract_pkg(text: str) -> str | None:
    up = text.upper()
    for tok in PKG_TOKENS:
        if tok in up:
            return tok
    return None


def main() -> None:
    db_path = _find_db()
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    table = cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%component%'"
    ).fetchone()[0]
    cols = {
        r[1].lower(): r[1]
        for r in cur.execute(f"PRAGMA table_info({table})").fetchall()
    }
    code_col = next((cols[k] for k in ("lcsc", "code", "lcsc_part") if k in cols), None)
    mpn_col = next(
        (cols[k] for k in ("mfr", "mpn", "manufacturer_part", "part") if k in cols),
        None,
    )
    pkg_col = next((cols[k] for k in ("package", "footprint") if k in cols), None)
    desc_col = next((cols[k] for k in ("description", "desc") if k in cols), None)
    if code_col is None or mpn_col is None:
        raise RuntimeError(
            f"Unexpected SQLite columns in {table}: {list(cols.values())}"
        )
    mismatches = 0
    for spec in _extract_parts():
        sel = [mpn_col, pkg_col or "''", desc_col or "''"]
        row = cur.execute(
            f"SELECT {', '.join(sel)} FROM {table} WHERE {code_col} = ?",
            (int(spec.lcsc.lstrip("Cc")),),
        ).fetchone()
        if row is None:
            print(
                f"MISSING  | {spec.cls_name:24s} | {spec.lcsc:10s} | Not in SQLite (Global Sourcing?)",
                flush=True,
            )
            continue
        mpn, db_pkg, db_desc = (str(x or "") for x in row)
        db_blob = f"{mpn} {db_pkg} {db_desc}"
        issues: list[str] = []
        our_pkg = _extract_pkg(f"{spec.cls_name} {spec.footprint}")
        cat_pkg = _extract_pkg(db_blob)
        if our_pkg and cat_pkg and (our_pkg != cat_pkg):
            issues.append(f"PKG({our_pkg} vs {cat_pkg})")
        our_vals = _norm_val(f"{spec.value} {spec.desc}")
        if our_vals and (
            not any(
                v.replace("µ", "u") in db_blob.lower().replace("µ", "u")
                for v in our_vals
            )
        ):
            issues.append(f"VAL({','.join(sorted(our_vals))} not in '{db_desc[:45]}')")
        status = "MISMATCH" if issues else "OK      "
        if issues:
            mismatches += 1
        detail = f" -> {', '.join(issues)}" if issues else ""
        print(
            f"{status} | {spec.cls_name:24s} | {spec.lcsc:10s} | {mpn:22s} | {db_pkg:12s} | {db_desc[:48]}{detail}",
            flush=True,
        )
    print(
        f"\nChecked {len(_extract_parts())} parts; {mismatches} potential mismatches.",
        flush=True,
    )


if __name__ == "__main__":
    main()
