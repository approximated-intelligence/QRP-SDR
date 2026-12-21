import re

from ssot_toml import discover_design_tomls
from verify_lcsc_bom import (
    check_spec_match,
    lookup_lcsc_sqlite,
    open_catalog,
    req_connector_subcat,
)


def resolve_candidate(
    *, conn, des: str, comment: str, fp: str, category=""
) -> dict[str, str] | None:
    head = comment.split("(")[0].strip()
    pkg_c = re.sub("[^A-Za-z0-9-]", "", fp)
    pkg = (
        f"%{pkg_c}%"
        if pkg_c in ("0402", "0603", "0805", "1206", "1812", "2512", "SOT-23", "SOIC-8")
        else "%"
    )
    sub_c = req_connector_subcat(fp=fp, category=category)
    cat_pat = (
        f"%{sub_c}%"
        if sub_c
        else (
            "%Resistor%"
            if des.startswith("R")
            else (
                "%Capacitor%"
                if des.startswith("C")
                else (
                    "%Inductor%"
                    if des.startswith("L")
                    else "%Connector%"
                    if des.startswith("J_")
                    else "%"
                )
            )
        )
    )
    m_val = re.search(
        "\\b(\\d+(?:\\.\\d+)?\\s*(?:pF|nF|uF|µF|nH|uH|µH|mR|mΩ|R|k|M|MHz))\\b",
        head,
        re.IGNORECASE,
    )
    if m_val:
        tok = m_val.group(1).replace(" ", "").replace("µ", "u").replace("Ω", "R")
        if tok.endswith(("R", "r")) and (not tok.lower().endswith("mr")):
            tok = tok[:-1] + "Ω"
        elif tok.endswith(("k", "K")):
            tok = tok[:-1] + "kΩ"
        elif tok.endswith(("M", "m")) and (not tok.lower().endswith("mhz")):
            tok = tok[:-1] + "MΩ"
        extra = (
            ' AND (attributes LIKE "%NP0%" OR attributes LIKE "%C0G%")'
            if "C0G" in comment.upper() or "NP0" in comment.upper()
            else ""
        )
        sql = f"SELECT lcsc, mfr, package, stock, basic, category, subcategory, attributes, description FROM jlc_components WHERE stock > 0 AND category LIKE ? AND package LIKE ? AND (attributes LIKE ? OR description LIKE ? OR mfr LIKE ?){extra} ORDER BY basic DESC, preferred DESC, stock DESC LIMIT 100"
        hits = conn.execute(
            sql, (cat_pat, pkg, f'%"{tok}"%', f"% {tok} %", f"%{tok}%")
        ).fetchall()
    else:
        stop = {
            "RIGHT",
            "ANGLE",
            "STEREO",
            "JACK",
            "HEADER",
            "DEBUG",
            "UART",
            "ENCODER",
            "SWD",
            "CORTEX-M",
            "CORTEX",
        }
        toks = [
            w
            for w in re.findall("[A-Za-z0-9._-]{2,}", f"{head} {fp}")
            if w.upper() not in stop
        ]
        if des.startswith("J_") and "HEADER" in f"{head} {fp}".upper():
            toks.append("Pin Header")
        clauses = (
            " AND ".join(
                "(mfr || ' ' || description || ' ' || package) LIKE ?" for _ in toks
            )
            or "1=1"
        )
        params = [cat_pat, *(f"%{t}%" for t in toks)]
        sql = f"SELECT lcsc, mfr, package, stock, basic, category, subcategory, attributes, description FROM jlc_components WHERE stock > 0 AND category LIKE ? AND {clauses} ORDER BY basic DESC, preferred DESC, stock DESC LIMIT 100"
        hits = conn.execute(sql, params).fetchall()
    for x in hits:
        cand = {
            "code": f"C{x['lcsc']}",
            "mpn": str(x["mfr"] or ""),
            "package": str(x["package"] or ""),
            "stock": str(x["stock"] or 0),
            "basic": "basic" if x["basic"] else "extended",
            "category": str(x["category"] or ""),
            "subcategory": str(x["subcategory"] or ""),
            "attributes": str(x["attributes"] or "{}"),
            "title": str(x["description"] or ""),
        }
        if check_spec_match(comment=comment, fp=fp, info=cand, des=des) is None:
            return cand
    return None


def main() -> None:
    from ssot_toml import _iter_parts, exception_refs, load_toml, save_toml

    conn = open_catalog()
    for p in tuple(discover_design_tomls()):
        data = load_toml(p)
        skip_lcsc = exception_refs(data=data, tag="lcsc", kind="skip")
        for des, part in _iter_parts(data):
            if not des or des in skip_lcsc:
                continue
            comment, fp, code = (
                str(part.get("value", "")).strip(),
                str(part.get("footprint", "")).strip(),
                str(part.get("lcsc", "")).strip(),
            )
            if code.startswith("C") and code[1:].isdigit():
                cur = lookup_lcsc_sqlite(conn, code)
                if (
                    cur["status"] == "OK"
                    and int(cur["stock"]) > 0
                    and (
                        check_spec_match(comment=comment, fp=fp, info=cur, des=des)
                        is None
                    )
                ):
                    continue
            best = resolve_candidate(
                conn=conn,
                des=des,
                comment=comment,
                fp=fp,
                category=str(part["category"]).strip() if "category" in part else "",
            )
            if best:
                if isinstance(data.get("parts"), dict):
                    data["parts"][des]["lcsc"] = best["code"]
                else:
                    part["lcsc"] = best["code"]
                print(
                    f"RESOLVED [{best['basic']}]: {des} -> {best['code']} ({best['mpn']})",
                    flush=True,
                )
        save_toml(p, data)


if __name__ == "__main__":
    main()
