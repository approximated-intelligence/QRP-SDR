import json
import re
import sqlite3
import sys
from pathlib import Path
from types import MappingProxyType

from ssot_toml import discover_design_tomls

CATALOG_PATH = Path(
    "third_party/jlcpcb-parts-database/db_build/jlcpcb-components.sqlite3"
)


def open_catalog() -> sqlite3.Connection:
    """Opens the local jlcparts SQLite database; fails if submodule DB is missing."""
    if not CATALOG_PATH.exists():
        raise FileNotFoundError(
            f"Missing JLCPCB SQLite catalog at {CATALOG_PATH} (initialize third_party/jlcpcb-parts-database)"
        )
    conn = sqlite3.connect(str(CATALOG_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def lookup_lcsc_sqlite(conn: sqlite3.Connection, code: str) -> dict[str, str]:
    row = conn.execute(
        "SELECT lcsc, mfr, package, stock, basic, preferred, joints, manufacturer, datasheet, category, subcategory, attributes, description FROM jlc_components WHERE lcsc = ?",
        (int(code.lstrip("Cc")),),
    ).fetchone()
    if row is None:
        return {
            "code": code,
            "status": "NOT_FOUND",
            "mpn": "",
            "package": "",
            "stock": "0",
            "basic": "0",
            "joints": "0",
            "manufacturer": "",
            "datasheet": "",
            "category": "",
            "subcategory": "",
            "attributes": "{}",
            "title": "",
        }
    tier = "basic" if row["basic"] else "preferred" if row["preferred"] else "extended"
    return {
        "code": f"C{row['lcsc']}",
        "status": "OK",
        "mpn": str(row["mfr"] or ""),
        "package": str(row["package"] or ""),
        "stock": str(row["stock"] or 0),
        "basic": tier,
        "joints": str(row["joints"] or 0),
        "manufacturer": str(row["manufacturer"] or ""),
        "datasheet": str(row["datasheet"] or ""),
        "title": str(row["description"] or ""),
        "category": str(row["category"] or ""),
        "subcategory": str(row["subcategory"] or ""),
        "attributes": str(row["attributes"] or ""),
    }


def load_jsonl_cache(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, str]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            if "code" in rec:
                out[rec["code"]] = rec
    return out


def save_jsonl_cache(path: Path, cache: dict[str, dict[str, str]]) -> None:
    lines = [json.dumps(cache[k], sort_keys=True) for k in sorted(cache)]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


SI_MULT = MappingProxyType(
    {
        "p": 1e-12,
        "n": 1e-09,
        "u": 1e-06,
        "µ": 1e-06,
        "m": 0.001,
        "": 1.0,
        "k": 1000.0,
        "K": 1000.0,
        "M": 1000000.0,
    }
)


def parse_si_val(txt: str, kind: str) -> float | None:
    unit_pat = {
        "R": "(?:mΩ|mR|Ω|R|kΩ|kR|k|K|MΩ|MR|M)",
        "C": "(?:pF|nF|uF|µF)",
        "L": "(?:nH|uH|µH)",
    }[kind]
    m = re.search(f"(?<![0-9.])(\\d+(?:\\.\\d+)?)\\s*({unit_pat})(?![A-Za-z0-9])", txt)
    if not m:
        return None
    num, unit = (float(m.group(1)), m.group(2).replace("µ", "u"))
    pref = "" if unit in ("Ω", "R") else unit[0]
    return num * SI_MULT.get(pref, 1.0)


def req_connector_subcat(*, fp: str = "", category: str = "") -> str:
    if category:
        return category.upper()
    fpu = fp.upper()
    if "USB" in fpu:
        return "USB"
    if "AUDIO" in fpu or "JACK" in fpu:
        return "AUDIO"
    if "COAX" in fpu or "U.FL" in fpu or "SMA" in fpu:
        return "COAXIAL"
    if "HEADER" in fpu:
        return "HEADER"
    return ""


def check_spec_match(
    *, comment: str, fp: str, info: dict[str, str], des: str = ""
) -> str | None:
    cat = f"{info.get('category', '')} {info.get('subcategory', '')}".upper()
    attrs = json.loads(info.get("attributes") or "{}")
    hay = f"{info.get('mpn', '')} {info.get('package', '')} {info.get('title', '')} {cat}".upper()
    pkg_c = re.sub("[^A-Z0-9]", "", fp.upper())
    hay_c = re.sub("[^A-Z0-9]", "", hay).replace("SO8", "SOIC8")
    for std in (
        "0402",
        "0603",
        "0805",
        "1206",
        "1812",
        "2512",
        "SOT23",
        "SOIC8",
        "MSOP10",
        "TSSOP16",
    ):
        if std in pkg_c and std not in hay_c:
            return f"package mismatch (BOM={fp}, JLCPCB={info.get('package', '')})"
    if cat.strip():
        is_ind = fp.startswith("Inductor_SMD:") and "0R" not in comment.upper()
        req = (
            ("RESISTOR",)
            if fp.startswith("Resistor_SMD:")
            else (
                ("CAPACITOR",)
                if fp.startswith("Capacitor_SMD:")
                else (
                    ("INDUCTOR",)
                    if is_ind
                    else (
                        ("LED",)
                        if fp.startswith("LED_SMD:")
                        else ("CONNECTOR",)
                        if fp.startswith("Connector_")
                        else ()
                    )
                )
            )
        )
        if req and (not any(k in cat for k in req)):
            return f"category mismatch ({des}: expected {req}, got {cat.strip()})"
    head = comment.split("(")[0].strip()
    if "C0G" in comment.upper() or "NP0" in comment.upper():
        tc = str(attrs.get("Temperature Coefficient", "")).upper()
        if tc and tc not in ("C0G", "NP0"):
            return f"dielectric mismatch (expected C0G/NP0, got {tc})"
        if not tc and (not any(k in hay for k in ("C0G", "NP0"))):
            return f"dielectric mismatch (expected C0G/NP0, got {info.get('title', '')[:35]})"
    for kind, akey, active in (
        ("R", "Resistance", fp.startswith("Resistor_SMD:")),
        ("C", "Capacitance", fp.startswith("Capacitor_SMD:")),
        ("L", "Inductance", fp.startswith("Inductor_SMD:")),
    ):
        if active and (not (kind == "L" and "0R" in comment.upper())):
            want = parse_si_val(head, kind)
            got_raw = str(attrs.get(akey, "") or info.get("title", ""))
            got = parse_si_val(got_raw, kind)
            if (
                want is not None
                and got is not None
                and (abs(got - want) > max(0.025 * want, 1e-06))
            ):
                return f"{akey} mismatch (BOM={head} [{want:g}], JLCPCB={got_raw} [{got:g}])"
    if (
        not fp.startswith(
            (
                "Resistor_SMD:",
                "Capacitor_SMD:",
                "Inductor_SMD:",
                "Connector_",
                "LED_SMD:",
                "TestPoint:",
            )
        )
        and head
    ):
        toks = [
            w.upper().replace("NH", "N")[:8]
            for w in re.findall("[A-Za-z0-9_-]{4,}", head)
        ]
        if toks and (not any(t in hay for t in toks)):
            return f"MPN mismatch (expected {toks}, got {info.get('mpn', '')})"
    return None


def lookup_lcsc_with_global(
    *,
    conn: sqlite3.Connection,
    code: str,
    gs_map: dict[str, dict[str, str]] | None = None,
) -> dict[str, str]:
    info = lookup_lcsc_sqlite(conn, code)
    if info.get("status") == "OK":
        return info
    return (gs_map or {}).get(code, info)


def _parse_cli() -> tuple[list[Path], Path, bool]:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=Path, action="append", default=[])
    ap.add_argument(
        "--report", type=Path, default=Path("generated/lcsc_bom_verification.md")
    )
    ns = ap.parse_args()
    return (ns.design or discover_design_tomls(), ns.report, bool(ns.design))


def main() -> None:
    from ssot_toml import bom_rows_from_toml, global_sourcing_map

    boms, report_p, single_mode = _parse_cli()
    gs_map = {
        k: v for p in boms if p.exists() for k, v in global_sourcing_map(p).items()
    }
    cache_p = report_p.parent / "lcsc_catalog_cache.jsonl"
    conn, cache = (open_catalog(), {})
    usages: dict[str, list[tuple[str, str, str]]] = {}
    for p in boms:
        if p.exists():
            for r in bom_rows_from_toml(p):
                c = r["LCSC Part #"]
                if c:
                    usages.setdefault(c, []).append(
                        (r["Designator"], r["Comment"], r["Footprint"])
                    )
    errs: list[str] = []
    lines = [
        f"# JLCPCB BOM Verification Report ({', '.join(p.name for p in boms)})",
        "",
        "| LCSC # | Tier | Status | MPN | Package | Stock | Example |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for code, ulist in sorted(usages.items()):
        info = lookup_lcsc_with_global(conn=conn, code=code, gs_map=gs_map)
        if info.get("status") == "OK":
            cache[code] = info
        des, comment, fp = next(iter(ulist))
        if info.get("status") != "OK":
            errs.append(f"{code} NOT FOUND ({des}: {comment})")
        elif (
            int(info.get("stock", "0") if info.get("stock", "0").isdigit() else "1")
            <= 0
        ):
            errs.append(f"{code} ({info.get('mpn', '')}) has 0 stock")
        else:
            mm = check_spec_match(comment=comment, fp=fp, info=info, des=des)
            if mm:
                errs.append(f"{code} ({des}): {mm}")
        lines.append(
            f"| `{code}` | {info.get('basic', '')} | {info.get('status', '')} | `{info.get('mpn', '')}` | `{info.get('package', '')}` | {info.get('stock', '')} | `{des}: {comment} [{fp}]` |"
        )
    if not single_mode:
        active = {
            r["LCSC Part #"]
            for p in boms
            if p.exists()
            for r in bom_rows_from_toml(p)
            if r["LCSC Part #"]
        }
        cache = {k: v for k, v in cache.items() if k in active}
    save_jsonl_cache(cache_p, cache)
    report_p.parent.mkdir(parents=True, exist_ok=True)
    report_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if errs:
        for e in errs:
            print(f"ERROR: {e}", flush=True)
        sys.exit(1)
    print(
        f"SUCCESS ({report_p}): Verified {len(usages)} LCSC part numbers.", flush=True
    )


if __name__ == "__main__":
    main()
