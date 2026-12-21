import csv
from pathlib import Path


def _parse_cli() -> tuple[Path, Path]:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", type=Path, required=True)
    ap.add_argument("--design", type=Path, required=True)
    ns = ap.parse_args()
    return (ns.gen_dir, ns.design)


def main() -> None:
    from ssot_toml import (
        bom_rows_from_toml,
        exception_refs,
        global_sourcing_map,
        load_toml,
        project_meta,
    )

    out_dir, bom_p = _parse_cli()
    _data = load_toml(bom_p)
    meta = project_meta(_data)
    skip_cpl = exception_refs(data=_data, tag="cpl", kind="skip")
    tpl_p = Path(meta["upload_template"])
    cpl_p = out_dir / "jlcpcb_out" / meta["cpl_file"]
    out_p = out_dir / "UPLOAD" / "HOWTO.md"
    bom_rows = bom_rows_from_toml(bom_p)
    cpl_rows = [
        r
        for r in csv.DictReader(cpl_p.open(encoding="utf-8"))
        if (r.get("Ref") or "").strip() and (not r["Ref"].strip() in skip_cpl)
    ]
    gs_map = global_sourcing_map(bom_p)
    gs_used = [r for r in bom_rows if r["LCSC Part #"] in gs_map]
    stock_cnt = sum(
        1 for r in bom_rows if r["LCSC Part #"] and r["LCSC Part #"] not in gs_map
    )
    gs_lines = (
        "\n".join(
            f"   - `{r['Designator']}` (`{r['LCSC Part #']}` — {gs_map[r['LCSC Part #']]['mpn']})"
            for r in gs_used
        )
        or "   - None"
    )
    polarized = {
        r["Designator"]
        for r in bom_rows
        if not r["Footprint"].startswith(
            ("Resistor_SMD:", "Capacitor_SMD:", "Inductor_SMD:")
        )
    }
    pin1 = ", ".join(
        r["Ref"].strip() for r in cpl_rows if r["Ref"].strip() in polarized
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        tpl_p.read_text(encoding="utf-8").format(
            variant=out_dir.name.removeprefix("generated_"),
            out_dir=out_dir.name,
            bom_count=len(bom_rows),
            cpl_count=len(cpl_rows),
            jlcpcb_stock_count=stock_cnt,
            global_count=len(gs_used),
            global_list=gs_lines,
            pin1_refs=pin1,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
