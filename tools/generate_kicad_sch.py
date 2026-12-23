import json
import re
import uuid
from collections.abc import Iterable
from pathlib import Path

import sexpdata as _sexpdata
from generate_kicad_pcb import get_verified_footprint
from sexpr import SExpr
from sexpr import emit_sexpr as _emit_sexpr
from ssot import split_pin_token

_SCH_KEYWORDS = frozenset(
    {
        "kicad_sch",
        "kicad_symbol_lib",
        "version",
        "generator",
        "generator_version",
        "uuid",
        "paper",
        "lib_symbols",
        "symbol",
        "in_bom",
        "on_board",
        "property",
        "at",
        "effects",
        "font",
        "size",
        "hide",
        "rectangle",
        "start",
        "end",
        "stroke",
        "width",
        "type",
        "default",
        "fill",
        "background",
        "pin",
        "passive",
        "line",
        "length",
        "name",
        "number",
        "lib_id",
        "unit",
        "wire",
        "pts",
        "xy",
        "global_label",
        "shape",
        "bidirectional",
        "instances",
        "project",
        "path",
        "reference",
        "sheet_instances",
        "page",
        "embedded_fonts",
        "yes",
        "no",
        "exclude_from_sim",
    }
)
_NUMERIC_HEADS = frozenset(
    {"at", "xy", "size", "start", "end", "width", "length", "version", "unit"}
)


def _num_atom(val: str) -> int | float | str:
    try:
        return int(val)
    except ValueError:
        try:
            return float(val)
        except ValueError:
            return val


def _to_sch_sexp(node: SExpr) -> object:
    if isinstance(node, list):
        head = node[0] if node else None
        out = [_to_sch_sexp(node[0])] if node else []
        for idx, item in enumerate(node[1:], start=1):
            if head in _NUMERIC_HEADS and isinstance(item, str):
                out.append(_num_atom(item))
            elif (
                head == "pin"
                and idx == 1
                and isinstance(item, str)
                and (
                    item
                    not in (
                        "passive",
                        "input",
                        "output",
                        "bidirectional",
                        "tri_state",
                        "unspecified",
                        "power_in",
                        "power_out",
                        "open_collector",
                        "open_emitter",
                        "no_connect",
                    )
                )
                or (
                    head
                    in (
                        "symbol",
                        "lib_id",
                        "name",
                        "number",
                        "global_label",
                        "reference",
                        "page",
                        "uuid",
                        "generator",
                        "generator_version",
                        "paper",
                    )
                    and idx == 1
                    and isinstance(item, str)
                )
            ):
                out.append(item)
            else:
                out.append(_to_sch_sexp(item))
        return out
    if isinstance(node, (int, float)):
        return node
    if node in _SCH_KEYWORDS:
        return _sexpdata.Symbol(node)
    return node


def _emit_sch_sexpr(node: SExpr) -> str:
    return _sexpdata.dumps(_to_sch_sexp(node))


def parse_ssot(bom_path: Path) -> tuple[list[dict[str, str]], dict[str, list[str]]]:
    """Loads parts and nets from unified design."""
    from ssot import _iter_parts, bom_rows, load_design

    data = load_design(bom_path)
    rows = bom_rows(bom_path)
    by_ref = dict(_iter_parts(data))
    for r in rows:
        p = by_ref.get(r["Designator"], {})
        r["SpiceModel"] = str(p.get("spice_model", "")).strip()
        r["SpiceValue"] = str(p.get("spice_value", "")).strip()
        r["SpicePins"] = (
            diode_sim_pins(dict(p.get("polarity", {}))) if r["SpiceModel"] else ""
        )
    return (rows, dict(data.get("nets", {})))


def _sch_prop(
    *, key: str, val: str, x: float, y: float, size: float = 1.27, hide: bool = False
) -> SExpr:
    eff: list[SExpr] = ["effects", ["font", ["size", f"{size:g}", f"{size:g}"]]]
    if hide:
        eff.append("hide")
    return ["property", key, val, ["at", f"{x:.2f}", f"{y:.2f}", "0"], eff]


def make_lib_symbol(
    *,
    lib_name: str,
    top_name: str,
    pin_nums: list[str],
    fp_filter: str = "*",
    ref_prefix: str = "U",
) -> tuple[SExpr, dict[str, tuple[float, float]]]:
    n = max(len(pin_nums), 1)
    h = round(max(5.08, (n + 1) * 2.54), 2)
    y_top = round(h / 2.0, 2)
    pins_sub: list[SExpr] = ["symbol", f"{lib_name}_1_1"]
    pin_xy: dict[str, tuple[float, float]] = {}
    for idx, pnum in enumerate(pin_nums):
        py = round(y_top - 2.54 * (idx + 1), 2)
        px = 7.62
        pin_xy[pnum] = (px, py)
        pins_sub.append(
            [
                "pin",
                "passive",
                "line",
                ["at", f"{px:.2f}", f"{py:.2f}", "180"],
                ["length", "2.54"],
                ["name", pnum, ["effects", ["font", ["size", "1.0", "1.0"]]]],
                ["number", pnum, ["effects", ["font", ["size", "1.0", "1.0"]]]],
            ]
        )
    sym: SExpr = [
        "symbol",
        top_name,
        ["in_bom", "yes"],
        ["on_board", "yes"],
        _sch_prop(key="Reference", val=ref_prefix, x=0.0, y=y_top + 1.27),
        _sch_prop(key="Value", val=lib_name, x=0.0, y=-y_top - 1.27),
        _sch_prop(key="Footprint", val="", x=0.0, y=0.0, hide=True),
        _sch_prop(key="Datasheet", val="~", x=0.0, y=0.0, hide=True),
        _sch_prop(key="ki_fp_filters", val=fp_filter, x=0.0, y=0.0, hide=True),
        [
            "symbol",
            f"{lib_name}_0_1",
            [
                "rectangle",
                ["start", "-5.08", f"{y_top:.2f}"],
                ["end", "5.08", f"{-y_top:.2f}"],
                ["stroke", ["width", "0.254"], ["type", "default"]],
                ["fill", ["type", "background"]],
            ],
        ],
        pins_sub,
    ]
    return (sym, pin_xy)


def _spice_dev_from_fp(fp: str) -> str:
    if fp.startswith("Resistor_SMD:"):
        return "R"
    if fp.startswith("Capacitor_SMD:"):
        return "C"
    if fp.startswith("Inductor_SMD:"):
        return "L"
    return ""


def is_spice_modeled(*, spice_model: str = "", fp: str = "") -> bool:
    return bool(spice_model or _spice_dev_from_fp(fp))


def diode_sim_pins(polarity: dict[str, str]) -> str:
    """Sim.Pins for a raw SPICE diode: anode pad = node 1, cathode pad = node 2, from the parts' typed polarity."""
    anode = sorted((p for p, t in polarity.items() if t == "anode"))
    cathode = sorted((p for p, t in polarity.items() if t == "cathode"))
    if not anode or len(cathode) != 1:
        raise ValueError(
            f"a modelled diode needs one cathode and an anode declared with Pin polarity, got {polarity}"
        )
    return f"{anode[0]}=1 {cathode[0]}=2"


def spice_sim_props(
    *,
    des: str,
    val: str,
    x: float,
    y: float,
    spice_model: str = "",
    spice_value: str = "",
    fp: str = "",
    sim_pins: str,
) -> list[SExpr]:
    """Emits KiCad 10 Sim.Device/Sim.Name/Sim.Params/Sim.Pins from declarative spice_model or Footprint."""
    if spice_model:
        return [
            _sch_prop(key="Sim.Device", val="SPICE", x=x, y=y, hide=True),
            _sch_prop(
                key="Sim.Params",
                val=f'type="D" model="{spice_model}"',
                x=x,
                y=y,
                hide=True,
            ),
            _sch_prop(key="Sim.Pins", val=sim_pins, x=x, y=y, hide=True),
        ]
    dev = _spice_dev_from_fp(fp)
    if not dev:
        return []
    head = next(iter(val.split("(")), "").strip()
    m = re.search(
        "(?<![0-9.])(\\d+(?:\\.\\d+)?)\\s*(pF|nF|uF|µF|nH|uH|µH|mR|mΩ|R|Ω|kΩ|kR|k|K|MΩ|MR|M)(?![A-Za-z0-9])",
        head,
    )
    raw_u = m.group(2).replace("µ", "u") if m else ""
    pref = "" if raw_u in ("", "R", "Ω") else raw_u[0]
    sval = spice_value or (
        "1e-3"
        if re.fullmatch("0(?:\\.0+)?\\s*[RΩ]?", head, re.IGNORECASE)
        else f"{m.group(1)}{pref}"
        if m
        else ""
    )
    if not sval:
        return []
    sim_name = des if des.startswith(dev) else f"{dev}_{des}"
    return [
        _sch_prop(key="Sim.Device", val=dev, x=x, y=y, hide=True),
        _sch_prop(key="Sim.Name", val=sim_name, x=x, y=y, hide=True),
        _sch_prop(key="Sim.Params", val=sval, x=x, y=y, hide=True),
        _sch_prop(key="Sim.Pins", val="1=1 2=2", x=x, y=y, hide=True),
    ]


def build_kicad_sch(
    *, parts: list[dict[str, str]], nets: dict[str, list[str]], skip_refs=None
) -> tuple[str, str]:
    root_uuid = str(uuid.uuid4())
    pin_to_net = {pin: net for net, pins in nets.items() for pin in pins}
    lib_defs: list[SExpr] = []
    lib_file_defs: list[SExpr] = []
    inst_nodes: list[SExpr] = []
    for idx, p in enumerate(parts):
        if p["Designator"] in (skip_refs or set()):
            continue
        des, val, fp, lcsc = (
            p["Designator"],
            p["Comment"],
            p["Footprint"],
            p["LCSC Part #"],
        )
        comp_pins = sorted(k for k in pin_to_net if k.startswith(f"{des}."))
        pin_map: dict[str, str] = {}
        for full_pin in comp_pins:
            _, pin_tok = full_pin.split(".", 1)
            pnum = split_pin_token(pin_tok)
            pin_map[pnum] = pin_to_net[full_pin]
        if not pin_map:
            raise ValueError(f"Part {des} has no pins in [nets]")
        ver_fp = get_verified_footprint(des, fp)
        sch_fp = "" if ver_fp.startswith("Custom:") else ver_fp
        fp_filt = f"*{sch_fp.split(':', 1)[-1]}*" if sch_fp else "*"
        lib_name = f"SSOT_{des}"
        m_pref = re.match("^[A-Za-z]+", des)
        lib_sym, pin_xy = make_lib_symbol(
            lib_name=lib_name,
            top_name=f"TRX:{lib_name}",
            pin_nums=list(pin_map.keys()),
            fp_filter=fp_filt,
            ref_prefix=m_pref.group(0) if m_pref else "U",
        )
        lib_file_defs.append(
            make_lib_symbol(
                lib_name=lib_name,
                top_name=lib_name,
                pin_nums=list(pin_map.keys()),
                fp_filter=fp_filt,
                ref_prefix=m_pref.group(0) if m_pref else "U",
            )[0]
        )
        lib_defs.append(lib_sym)
        x = round(50.8 + idx % 12 * 76.2, 2)
        y = round(50.8 + idx // 12 * 114.3, 2)
        sym_inst: list[SExpr] = [
            "symbol",
            ["lib_id", f"TRX:{lib_name}"],
            ["at", f"{x:.2f}", f"{y:.2f}", "0"],
            ["unit", "1"],
            ["in_bom", "yes"],
            ["on_board", "yes"],
            [
                "exclude_from_sim",
                "no"
                if is_spice_modeled(spice_model=p.get("SpiceModel", ""), fp=fp)
                else "yes",
            ],
            ["uuid", str(uuid.uuid4())],
            _sch_prop(key="Reference", val=des, x=x, y=y - 5.08),
            _sch_prop(key="Value", val=val, x=x, y=y + 5.08),
            _sch_prop(key="Footprint", val=sch_fp, x=x, y=y + 7.62, hide=True),
            _sch_prop(key="LCSC", val=lcsc, x=x, y=y + 10.16, hide=True),
            *spice_sim_props(
                des=des,
                val=val,
                x=x,
                y=y,
                spice_model=p.get("SpiceModel", ""),
                spice_value=p.get("SpiceValue", ""),
                fp=fp,
                sim_pins=p.get("SpicePins", ""),
            ),
        ]
        extras: list[SExpr] = []
        for pnum, net_name in pin_map.items():
            px, py = pin_xy[pnum]
            sx, sy = (round(x + px, 2), round(y - py, 2))
            ex = round(sx + 2.54, 2)
            sym_inst.append(["pin", pnum, ["uuid", str(uuid.uuid4())]])
            extras.append(
                [
                    "wire",
                    [
                        "pts",
                        ["xy", f"{sx:.2f}", f"{sy:.2f}"],
                        ["xy", f"{ex:.2f}", f"{sy:.2f}"],
                    ],
                    ["stroke", ["width", "0"], ["type", "default"]],
                    ["uuid", str(uuid.uuid4())],
                ]
            )
            extras.append(
                [
                    "global_label",
                    net_name,
                    ["shape", "bidirectional"],
                    ["at", f"{ex:.2f}", f"{sy:.2f}", "0"],
                    ["effects", ["font", ["size", "1.0", "1.0"]]],
                    ["uuid", str(uuid.uuid4())],
                ]
            )
        sym_inst.append(
            [
                "instances",
                [
                    "project",
                    "",
                    ["path", f"/{root_uuid}", ["reference", des], ["unit", "1"]],
                ],
            ]
        )
        inst_nodes.append(sym_inst)
        inst_nodes.extend(extras)
    sch: SExpr = [
        "kicad_sch",
        ["version", "20250114"],
        ["generator", "ssot_gen"],
        ["generator_version", "10.0"],
        ["uuid", root_uuid],
        ["paper", "A0"],
        ["lib_symbols", *lib_defs],
        *inst_nodes,
        ["sheet_instances", ["path", "/", ["page", "1"]]],
        ["embedded_fonts", "no"],
    ]
    return (
        _emit_sch_sexpr(sch) + "\n",
        _emit_sch_sexpr(
            [
                "kicad_symbol_lib",
                ["version", "20241209"],
                ["generator", "ssot_gen"],
                ["generator_version", "10.0"],
                *lib_file_defs,
            ]
        )
        + "\n",
    )


def _parse_cli() -> tuple[Path, Path]:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ns = ap.parse_args()
    return (ns.design, ns.out_dir)


def resolve_net_classes(design_p: Path, nets: Iterable[str]) -> dict[str, list[str]]:
    """Resolves netclass assignments from [net_classes] in design (defaulting to 'Default')."""
    from ssot import load_design

    nc_defs = load_design(design_p)["net_classes"]
    by_net = {n: cname for cname, cdef in nc_defs.items() for n in cdef["nets"]}
    return {name: [by_net.get(name, "Default")] for name in nets}


def build_design_dru(design_p: Path) -> str:
    """Builds KiCad 10 .kicad_dru rules from [board.fab_rules] plus net_rules."""
    from ssot import fab_rules, load_design, schema_views

    data = load_design(design_p)
    fr = fab_rules(data)
    base_rules: list[SExpr] = [
        ["version", "1"],
        [
            "rule",
            "Fab_Min_Track_Width",
            ["constraint", "track_width", ["min", f"{fr['min_track_mm']:g}mm"]],
        ],
        [
            "rule",
            "Fab_Min_Clearance",
            ["constraint", "clearance", ["min", f"{fr['min_clearance_mm']:g}mm"]],
        ],
        [
            "rule",
            "Fab_Min_Via_Diameter",
            ["condition", "A.Type == 'Via'"],
            ["constraint", "via_diameter", ["min", f"{fr['min_via_dia_mm']:g}mm"]],
        ],
        [
            "rule",
            "Fab_Min_Via_Drill",
            ["condition", "A.Type == 'Via'"],
            ["constraint", "hole_size", ["min", f"{fr['min_via_drill_mm']:g}mm"]],
        ],
        [
            "rule",
            "Fab_Min_Hole_Diameter",
            ["constraint", "hole_size", ["min", f"{fr['min_via_drill_mm']:g}mm"]],
        ],
        [
            "rule",
            "Fab_Min_Annular_Width",
            ["constraint", "annular_width", ["min", f"{fr['min_annular_mm']:g}mm"]],
        ],
        [
            "rule",
            "Fab_Copper_Edge_Clearance",
            ["constraint", "edge_clearance", ["min", f"{fr['edge_clearance_mm']:g}mm"]],
        ],
        [
            "rule",
            "Fab_Hole_Clearance",
            ["constraint", "hole_clearance", ["min", f"{fr['hole_clearance_mm']:g}mm"]],
        ],
        [
            "rule",
            "Fab_Hole_To_Hole",
            ["constraint", "hole_to_hole", ["min", f"{fr['hole_to_hole_mm']:g}mm"]],
        ],
    ]
    nrules = schema_views(data)["net_rules"]
    for rname, rdef in nrules.items():
        nets = [str(n) for n in rdef["nets"]]
        if not nets:
            continue
        rule_node: list[SExpr] = [
            "rule",
            f"NetRule_{rname}",
            ["condition", " || ".join(f"A.NetName == '{n}'" for n in nets)],
        ]
        if "max_mm" in rdef:
            rule_node.append(
                ["constraint", "length", ["max", f"{float(rdef['max_mm']):g}mm"]]
            )
        if "max_skew_mm" in rdef:
            rule_node.append(
                ["constraint", "skew", ["max", f"{float(rdef['max_skew_mm']):g}mm"]]
            )
        if len(rule_node) > 3:
            base_rules.append(rule_node)
    return "\n".join(_emit_sexpr(n) for n in base_rules) + "\n"


def build_netclass_defs(design_p: Path) -> list[dict]:
    """Builds KiCad 10 net_settings.classes list from [net_classes] and [board.fab_rules]."""
    from ssot import fab_rules, load_design

    data = load_design(design_p)
    fr = fab_rules(data)
    nc_defs = data.get("net_classes", {})
    classes = [
        {
            "name": "Default",
            "clearance": fr["min_clearance_mm"],
            "track_width": 0.12,
            "via_diameter": fr["min_via_dia_mm"],
            "via_drill": fr["min_via_drill_mm"],
        }
    ]
    for cname, cdef in nc_defs.items():
        if cname == "Default":
            continue
        classes.append(
            {
                "name": str(cname),
                "clearance": float(cdef["clearance_mm"]),
                "track_width": float(cdef["width_mm"]),
                "via_diameter": float(cdef["via_mm"]),
                "via_drill": float(cdef["drill_mm"]),
            }
        )
    return classes


def main() -> None:
    from ssot import exception_refs, fab_rules, load_design, project_meta

    design_p, out_dir = _parse_cli()
    _data = load_design(design_p)
    _fr = fab_rules(_data)
    bname = project_meta(_data)["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_sch = out_dir / f"{bname}.kicad_sch"
    out_pro = out_dir / f"{bname}.kicad_pro"
    out_dru = out_dir / f"{bname}.kicad_dru"
    parts, nets = parse_ssot(design_p)
    sch_text, sym_text = build_kicad_sch(
        parts=parts,
        nets=nets,
        skip_refs=exception_refs(data=_data, tag="schematic", kind="skip"),
    )
    out_sch.write_text(sch_text, encoding="utf-8")
    (out_dir / "TRX.kicad_sym").write_text(sym_text, encoding="utf-8")
    (out_dir / "sym-lib-table").write_text(
        '(sym_lib_table\n  (version 7)\n  (lib (name "TRX")(type "KiCad")(uri "${KIPRJMOD}/TRX.kicad_sym")(options "")(descr "TRX generated symbols"))\n)\n',
        encoding="utf-8",
    )
    net_assignments = resolve_net_classes(design_p, nets)
    pro_data = {
        "board": {
            "design_settings": {
                "defaults": {
                    "copper_line_width": 0.12,
                    "copper_edge_clearance": _fr["edge_clearance_mm"],
                    "silk_text_height": 0.8,
                    "silk_text_thickness": 0.12,
                },
                "rules": {
                    "allow_blind_buried_vias": False,
                    "allow_microvias": False,
                    "min_clearance": _fr["min_track_mm"],
                    "min_track_width": _fr["min_track_mm"],
                    "min_via_diameter": _fr["min_via_dia_mm"],
                    "min_through_hole_diameter": _fr["min_via_drill_mm"],
                    "min_via_annular_width": _fr["min_track_mm"],
                    "min_hole_to_hole": _fr["min_via_drill_mm"],
                    "min_hole_clearance": _fr["hole_clearance_mm"],
                    "min_copper_edge_clearance": _fr["edge_clearance_mm"],
                    "min_silk_clearance": 0.0,
                    "min_text_height": 0.45,
                    "solder_mask_clearance": 0.0,
                    "solder_mask_min_width": 0.0,
                },
                "rule_severities": {
                    "courtyards_overlap": "error",
                    "track_dangling": "error",
                    "via_dangling": "error",
                    "footprint_type_mismatch": "error",
                    "missing_courtyard": "error",
                    "track_endpoint_not_centered": "error",
                    "silk_overlap": "error",
                    "silk_over_copper": "error",
                    "text_height": "error",
                    "starved_thermal": "error",
                    "zone_disconnected": "error",
                    "shorting_items": "error",
                    "courtyard_definitions": "error",
                    "footprint_symbol_mismatch": "error",
                },
            },
            "meta": {"version": 2},
        },
        "libraries": {"pinned_footprint_libs": [], "pinned_symbol_libs": []},
        "meta": {"filename": out_pro.name, "version": 3},
        "net_settings": {
            "classes": build_netclass_defs(design_p),
            "meta": {"version": 4},
            "netclass_assignments": net_assignments,
        },
        "pcbnew": {
            "last_paths": {
                "gencad": "",
                "idf": "",
                "netlist": "",
                "plot": "",
                "pos_files": "",
                "specctra_dsn": "",
                "step": "",
                "vrml": "",
            },
            "page_layout_descr_file": "",
        },
        "project": {"text_variables": {}},
        "schematic": {"legacy_lib_dir": "", "legacy_lib_list": []},
        "sheets": [],
        "text_variables": {},
    }
    pro_data["erc"] = {
        "erc_exclusions": [],
        "meta": {"version": 0},
        "pin_map": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]] * 12,
        "rule_severities": {
            "bus_definition_conflict": "error",
            "bus_entry_needed": "error",
            "bus_to_bus_conflict": "error",
            "bus_to_net_conflict": "error",
            "conflicting_netclasses": "error",
            "different_unit_footprint": "error",
            "different_unit_net": "error",
            "duplicate_reference": "error",
            "duplicate_sheet_names": "error",
            "endpoint_off_grid": "warning",
            "footprint_link_issues": "error",
            "four_way_junction": "error",
            "global_label_dangling": "error",
            "hier_label_mismatch": "error",
            "label_dangling": "error",
            "lib_symbol_issues": "warning",
            "lib_symbol_mismatch": "error",
            "missing_bidi_pin": "warning",
            "missing_input_pin": "warning",
            "missing_power_pin": "error",
            "missing_unit": "error",
            "multiple_net_names": "warning",
            "net_not_bus_member": "error",
            "no_connect_connected": "error",
            "no_connect_dangling": "warning",
            "pin_not_connected": "error",
            "pin_not_driven": "warning",
            "power_pin_not_driven": "warning",
            "similar_labels": "warning",
            "simulation_model_issue": "error",
            "unannotated": "error",
            "unit_value_mismatch": "error",
            "unresolved_variable": "error",
            "wire_dangling": "error",
            "footprint_filter": "error",
            "single_global_label": "error",
        },
    }
    out_pro.write_text(json.dumps(pro_data, indent=2) + "\n", encoding="utf-8")
    out_dru.write_text(build_design_dru(design_p), encoding="utf-8")
    print(
        f"Wrote {out_sch} ({len(parts)} components, {len(nets)} nets) and {out_pro}",
        flush=True,
    )


if __name__ == "__main__":
    main()
