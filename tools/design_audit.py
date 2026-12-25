"""Per-variant design SSOT, footprint, netlist, and floorplan audit."""

"Per-variant KiCad 10 static footprint, API, CLI, and S-expression schema audit."
import sys as _sys

from ssot import bom_rows, discover_designs, load_design

for _p in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3/dist-packages"):
    if _p not in _sys.path:
        _sys.path.append(_p)
import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generate_kicad_pcb import KICAD_FP_DIR, get_verified_footprint

TOOLS = sorted(Path("tools").glob("*.py"))
SEXP_ANY_RE = re.compile(
    "\\(\\s*(?:kicad_pcb|kicad_sch|footprint|symbol|pad|property|wire|global_label|pin|instances|sheet_instances|lib_symbols|zone|rule|gr_line|fp_rect|fp_line|fp_circle|net|net_class|setup|general|layers|version|paper|embedded_fonts|string_quote|segment|via|arc)\\b"
)
ALLOWED_SEXPR_TOOLS = frozenset(
    {"sexpr.py", "generate_kicad_sch.py", "autoroute_pcbnew.py", "kicad_10_audit.py"}
)
SEXP_HEAD_RE = re.compile(
    "^\\s*\\(\\s*(?:kicad_pcb|kicad_sch|footprint|symbol|pad|property|wire|global_label|pin|instances|sheet_instances|lib_symbols|zone|rule|gr_line|fp_rect|fp_line|fp_circle|net|net_class|setup|general|layers|version|paper|embedded_fonts|string_quote)\\b"
)


def _sexpr_preview(node: ast.expr) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else "X"
            for v in node.values
        )
    return ""


def check_spice_values(bom_p: Path) -> list[str]:
    """Verifies every SPICE-modeled BOM part parses to a valid, non-bogus SPICE value."""
    from generate_kicad_sch import is_spice_modeled, spice_sim_props

    errs: list[str] = []
    for row in bom_rows(bom_p):
        des, val, fp = (
            (row.get("Designator") or "").strip(),
            (row.get("Comment") or "").strip(),
            (row.get("Footprint") or "").strip(),
        )
        if des and is_spice_modeled(spice_model="", fp=fp):
            props = {
                str(p[1]): str(p[2])
                for p in spice_sim_props(
                    des=des, val=val, x=0.0, y=0.0, fp=fp, sim_pins=""
                )
                if isinstance(p, list) and len(p) >= 3
            }
            if "Sim.Params" not in props:
                errs.append(
                    f"[SPICE_VAL_MISSING] {bom_p.name}: {des} ({val}) failed SPICE value parse"
                )
            elif (
                props.get("Sim.Device") == "C"
                and props["Sim.Params"].replace(".", "").isdigit()
            ):
                errs.append(
                    f"[SPICE_VAL_UNIT] {bom_p.name}: {des} ({val}) parsed as {props['Sim.Params']}F (missing p/n/u prefix)"
                )
    return errs


def check_spice_prefixes(bom_p: Path) -> list[str]:
    """Verifies every SPICE-modeled BOM part resolves to a valid R/C/L/D SPICE element prefix."""
    from generate_kicad_sch import is_spice_modeled

    errs: list[str] = []
    remap = (("BPF_C", "C_BPF_C"), ("BPF_L", "L_BPF_L"), ("FB", "L_FB"))
    for row in bom_rows(bom_p):
        des = (row.get("Designator") or "").strip()
        if des and is_spice_modeled(spice_model=""):
            eff = next(
                (
                    dst + des.removeprefix(src)
                    for src, dst in remap
                    if des.startswith(src)
                ),
                des,
            )
            if not eff.startswith(("R", "C", "L", "D")):
                errs.append(
                    f"[SPICE_PREFIX] {bom_p.name}: {des} exports as {eff!r} (invalid SPICE prefix)"
                )
    return errs


def check_footprint_libraries(bom_p: Path) -> list[str]:
    """Verifies every BOM part footprint exists either in KICAD_FP_DIR or in [footprints] of design."""
    if not KICAD_FP_DIR.exists():
        return [f"KICAD_FP_DIR not found: {KICAD_FP_DIR}"]
    if not bom_p.exists():
        return [f"BOM not found: {bom_p}"]
    data = load_design(bom_p)
    custom_fps = data.get("footprints", {})
    errs: list[str] = []
    seen: set[tuple[str, str]] = set()
    for row in bom_rows(bom_p):
        des = (row.get("Designator") or "").strip()
        fp = (row.get("Footprint") or "").strip()
        if not des or (des, fp) in seen:
            continue
        seen.add((des, fp))
        lib_fp = get_verified_footprint(des, fp)
        if lib_fp.startswith("Custom:"):
            if lib_fp not in custom_fps or not custom_fps[lib_fp].get("pads"):
                errs.append(
                    f"[CUSTOM_FP_MISSING] {bom_p.name}: {des} -> {lib_fp} missing from [footprints]"
                )
            continue
        lib, mod = lib_fp.split(":", 1)
        exact = KICAD_FP_DIR / f"{lib}.pretty" / f"{mod}.kicad_mod"
        if not exact.exists():
            errs.append(
                f"[FP_MISSING] {bom_p.name}: {des} ({fp}) -> {lib_fp} not found in {KICAD_FP_DIR}"
            )
    return errs


def check_kicad10_legacy_schemas(gen_dir: Path, board_name="BOARD") -> list[str]:
    """Checks generator scripts and variant .kicad_pro for legacy KiCad <10 stamps/keys."""
    errs: list[str] = []
    if "(version 20241229)" in Path("tools/generate_kicad_pcb.py").read_text(
        encoding="utf-8"
    ):
        errs.append(
            "[LEGACY_SCHEMA] generate_kicad_pcb.py emits legacy (version 20241229)"
        )
    if "(version 20231120)" in Path("tools/generate_kicad_sch.py").read_text(
        encoding="utf-8"
    ):
        errs.append(
            "[LEGACY_SCHEMA] generate_kicad_sch.py emits legacy (version 20231120)"
        )
    pro_p = gen_dir / f"{board_name}.kicad_pro"
    if pro_p.exists():
        raw = pro_p.read_text(encoding="utf-8")
        found = [
            k
            for k in ("min_via_drill", "min_hole_size", "net_class_assignments")
            if k in raw
        ]
        if found:
            errs.append(f"[LEGACY_PRO_KEYS] {pro_p}: deprecated keys {found}")
    return errs


def check_netlist_and_ic_specs(bom_p: Path, gen_dir: Path) -> list[str]:
    """Runs all static BOM/netlist/IC pinout/PSRR checks from audit_netlist.py in one pass."""
    import audit_netlist as an

    data, bom = (load_design(bom_p), an.load_bom(bom_p))
    pin_to_net, net_to_pins = an.parse_netlist(bom_p)
    errs = (
        an.audit_no_legacy_designators(data, bom, pin_to_net, {})
        + an.audit_naming_conventions(bom, pin_to_net, {})
        + an.audit_ic_joint_counts(data, bom)
        + an.audit_reverse_ic_coverage(data, pin_to_net, {})
        + an.audit_ic_lcsc_mpns(data, bom, gen_dir)
        + an.audit_pa_supply_isolation(data, pin_to_net, net_to_pins)
    )
    return [f"[NETLIST:{bom_p.stem}] {e}" for e in errs]


def check_kicad_annotation_suffixes(bom_p: Path) -> list[str]:
    """Verifies every part and net-pin ref in src/trx_v4_*.py ends with digits."""
    from ssot import bom_rows

    errs: list[str] = []
    for row in bom_rows(bom_p):
        des = row["Designator"]
        if des and (not des[-1].isdigit()):
            errs.append(
                f"[ANNOTATION_SUFFIX] {bom_p.name}: {des!r} must end with digits"
            )
    for net_name, toks in load_design(bom_p).get("nets", {}).items():
        for tok in toks:
            if "." in tok:
                ref = tok.split(".", 1).pop(0).strip()
                if ref and (not ref[-1].isdigit()):
                    errs.append(
                        f"[ANNOTATION_SUFFIX] {bom_p.name} [{net_name}]: {ref!r} must end with digits"
                    )
    return sorted(set(errs))


DESIGNATOR_LIT_RE = re.compile(
    "^(?:U_|J_|D_|Q_|R_|C_|L_|X_|Y_|SW_|TP_|LED_)[A-Za-z0-9_]+\\d+$"
)


def check_handover_designator_ssot(boms: list[Path]) -> list[str]:
    """Checks board refs named in the [project].docs against all variant BOMs; LCSC table columns are skipped."""
    from markdown_it import MarkdownIt

    all_boms = sorted({*boms, *discover_designs()})
    valid_refs = {
        r["Designator"].strip() for bp in all_boms if bp.exists() for r in bom_rows(bp)
    }
    docs = {
        Path(d)
        for bp in all_boms
        if bp.exists()
        for d in load_design(bp)["project"]["docs"]
    }
    tok_re = re.compile(
        "(?<![A-Za-z0-9_.])((?:U|J|D|Q|R|L|X|Y|E|H|SW|TP|FB|LS)[0-9]{3,4}|C[0-9]{3})(?![A-Za-z0-9_.])"
    )
    errs: list[str] = []
    for doc_p in sorted(p for p in docs if p.exists()):
        heads: list[str] = []
        col, in_head = (0, False)
        for tok in (
            MarkdownIt("commonmark")
            .enable("table")
            .parse(doc_p.read_text(encoding="utf-8"))
        ):
            match tok.type:
                case "thead_open":
                    heads, in_head = ([], True)
                case "thead_close":
                    in_head = False
                case "tr_open":
                    col = -1
                case "th_open" | "td_open":
                    col += 1
                case "inline" if in_head:
                    heads.append(tok.content.upper())
                case "inline" if not (0 <= col < len(heads) and "LCSC" in heads[col]):
                    lineno = tok.map[0] + 1 if tok.map else 0
                    errs.extend(
                        f"[DOC_STALE_REF] {doc_p}:{lineno}: {m.group(1)!r} not in BOM"
                        for child in tok.children or ()
                        if child.type in ("text", "code_inline")
                        for m in tok_re.finditer(child.content)
                        if m.group(1) not in valid_refs
                    )
            if tok.type == "table_close":
                heads, col = ([], 0)
    return sorted(set(errs))


def check_bom_sides(bom_p: Path) -> list[str]:
    """Verifies every part has an explicit top/bottom Side resolved from rules."""
    errs = []
    for ref, pdef in load_design(bom_p).get("parts", {}).items():
        if isinstance(pdef, dict) and "side" in pdef:
            errs.append(
                f"[PART_DIRECT_SIDE] {bom_p.name}: parts.{ref} specifies 'side' directly; declare side in [rules]"
            )
    errs.extend(
        [
            f"[BOM_SIDE_VAL] {bom_p.name}: {r['Designator']} has invalid Side={r['Side']!r}"
            for r in bom_rows(bom_p)
            if r["Designator"] and r["Side"] not in ("top", "bottom")
        ]
    )
    return errs


def check_floorplan_ssot(bom_p: Path) -> list[str]:
    from ssot import exception_refs, pour_nets, resolve_macros, schema_views

    data = load_design(bom_p)
    fp = schema_views(data)
    brd = fp["board"]
    errs: list[str] = []
    if not (float(brd.get("width_mm", 0)) > 0 and float(brd.get("height_mm", 0)) > 0):
        errs.append(f"[FLOORPLAN_DIMS] {bom_p.name}: invalid board dimensions")
    skip_macro = exception_refs(data=data, tag="macro", kind="skip")
    bom_sides = {
        r["Designator"]: r["Side"]
        for r in bom_rows(bom_p)
        if r["Designator"] not in skip_macro
    }
    all_macros, top_macros = resolve_macros(data)
    rules = fp["rules"]
    seen: dict[str, str] = {}
    for mname, plist in top_macros.items():
        for ref in plist:
            if ref in seen:
                errs.append(
                    f"[FLOORPLAN_DUP] {bom_p.name}: {ref!r} in {mname} and {seen[ref]}"
                )
            seen[ref] = f"macros.{mname}"
    for ref in rules:
        if (
            ref != "*"
            and ref not in pour_nets(data)
            and (ref not in all_macros)
            and (ref not in skip_macro)
        ):
            seen.setdefault(ref, f"rules.{ref}")
    for ref, side in bom_sides.items():
        if side not in ("top", "bottom"):
            errs.append(
                f"[FLOORPLAN_SIDE] {bom_p.name}: {ref} has invalid resolved side={side!r}"
            )
    errs.extend(
        f"[FLOORPLAN_UNASSIGNED] {bom_p.name}: {r!r}"
        for r in sorted(set(bom_sides) - set(seen))
    )
    errs.extend(
        f"[FLOORPLAN_EXTRA] {bom_p.name}: {r!r}"
        for r in sorted(set(seen) - set(bom_sides))
    )
    for iname, idef in fp["isolation"].items():
        if not idef.get("emit") or not idef.get("susceptible"):
            errs.append(
                f"[FLOORPLAN_ISO] {bom_p.name}: isolation.{iname} missing emit or susceptible"
            )
    for nname, ndef in fp["net_rules"].items():
        if not ndef.get("nets"):
            errs.append(
                f"[FLOORPLAN_NET_RULE] {bom_p.name}: net_rules.{nname} empty nets list"
            )
    all_nets = set(data.get("nets", {}))
    for cname, cdef in data.get("net_classes", {}).items():
        unknown = sorted(set(cdef.get("nets", ())) - all_nets)
        if unknown:
            errs.append(
                f"[NET_CLASS_UNKNOWN] {bom_p.name}: net_classes.{cname} unknown nets {unknown}"
            )
    errs.extend(
        f"[RULE_NO_NAME] {bom_p.name}: rule missing name"
        for rname in data.get("rules", ())
        if not str(rname).strip()
    )
    return errs


def check_part_pinouts(bom_p: Path) -> list[str]:
    """Verifies every pinout entry on parts in design matches its connected net."""
    from audit_netlist import parse_netlist
    from ssot import _iter_parts, project_meta

    data = load_design(bom_p)
    pin_to_net, _ = parse_netlist(bom_p)
    aliases = project_meta(data)["pinout_aliases"]
    errs: list[str] = []
    for ref, part in _iter_parts(data):
        pouts = data.get("pinouts", {}).get(ref, {}).get("pinouts") or part.get(
            "pinouts", {}
        )
        for pin, sig in pouts.items():
            net = pin_to_net.get((ref, str(pin)), "")
            if not net:
                errs.append(
                    f"[PINOUT_UNCONNECTED] {bom_p.name}: {ref}.{pin} ({sig}) is unconnected"
                )
                continue
            expected = aliases.get(str(sig).upper(), (str(sig).upper(),))
            if not any(tok in net.upper() for tok in expected):
                errs.append(
                    f"[PINOUT_MISMATCH] {bom_p.name}: {ref}.{pin} ({sig}) wired to {net!r}"
                )
    return errs


def _parse_cli() -> tuple[list[Path], Path | None]:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=Path, action="append", default=[])
    ap.add_argument("--out-md", type=Path, default=None)
    ns = ap.parse_args()
    return (ns.design or discover_designs(), ns.out_md)


def check_design_schema_coverage(bom_p: Path) -> list[str]:
    """Fails if top-level or nested keys in [board], [parts], or [rules] have no consumer in tools/*.py."""
    data = load_design(bom_p)
    tool_consts: set[str] = set()
    for py_p in TOOLS:
        if py_p.name == "kicad_10_audit.py":
            continue
        t = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        tool_consts.update(
            n.value
            for n in ast.walk(t)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        )
    declared: set[str] = set(data.get("board", {}).keys())
    for p in data.get("parts", {}).values():
        if isinstance(p, dict):
            declared.update(p.keys())
    for r in data.get("rules", {}).values():
        if isinstance(r, dict):
            declared.update(r.keys())
            for sub_k in ("keepout", "forbids"):
                if isinstance(r.get(sub_k), dict):
                    declared.update(r[sub_k].keys())
    ignored = {"layer", "fab_rules", "applies_to", "type"}
    missing = sorted(k for k in declared - ignored if k not in tool_consts)
    return [
        f"[UNIMPLEMENTED_design data_KEY] {bom_p.name}: key {k!r} declared in design data but never read in tools/*.py"
        for k in missing
    ]


def check_design_rule_schemas(bom_p: Path) -> list[str]:
    from ssot import schema_views

    data = load_design(bom_p)
    fp_brd = schema_views(data)["board"]
    star_keys: set[str] = set()
    for rdef in data.get("rules", {}).values():
        if isinstance(rdef, dict) and rdef.get("applies_to") == ["*"]:
            star_keys.update(rdef.keys())
    accessed: dict[str, set[str]] = {
        "brd": set(),
        "fr": set(),
        "star": set(),
        "kd": set(),
        "perim": set(),
        "cdef": set(),
        "rdef_at": set(),
        "rdef_sf": set(),
    }
    for py_p in TOOLS:
        if py_p.name in ("kicad_10_audit.py", "ssot.py"):
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            guarded: set[tuple[str, str]] = set()
            for n in ast.walk(fn):
                if (
                    isinstance(n, ast.Compare)
                    and any(isinstance(op, (ast.In, ast.NotIn)) for op in n.ops)
                    and isinstance(n.left, ast.Constant)
                    and isinstance(n.left.value, str)
                    and isinstance(n.comparators[0], ast.Name)
                ):
                    guarded.add((n.comparators[0].id, n.left.value))
            bucket = (
                "rdef_at"
                if fn.name == "extract_rigid_anchors"
                else "rdef_sf"
                if fn.name == "audit_pa_supply_isolation"
                else None
            )
            for n in ast.walk(fn):
                if (
                    isinstance(n, ast.Subscript)
                    and isinstance(n.value, ast.Name)
                    and isinstance(n.slice, ast.Constant)
                    and isinstance(n.slice.value, str)
                ):
                    vname, kname = (n.value.id, n.slice.value)
                    if (vname, kname) in guarded:
                        continue
                    if vname in accessed:
                        accessed[vname].add(kname)
                    elif vname == "rdef" and bucket:
                        accessed[bucket].add(kname)
    errs: list[str] = []
    brd = fp_brd
    for k in sorted(accessed["brd"] - set(brd)):
        errs.append(f"[SCHEMA_MISSING] {bom_p.name}: [board] missing {k!r}")
    for k in sorted(accessed["fr"] - set(brd.get("fab_rules", {}))):
        errs.append(f"[SCHEMA_MISSING] {bom_p.name}: [board.fab_rules] missing {k!r}")
    for k in sorted(accessed["star"] - star_keys):
        errs.append(
            f"[SCHEMA_MISSING] {bom_p.name}: applies_to=['*'] rules missing {k!r}"
        )
    for cname, cdef in data.get("net_classes", {}).items():
        if isinstance(cdef, dict):
            for k in sorted(accessed["cdef"] - set(cdef)):
                errs.append(
                    f"[SCHEMA_MISSING] {bom_p.name}: [net_classes.{cname}] missing {k!r}"
                )
    for rname, rdef in data.get("rules", {}).items():
        if not isinstance(rdef, dict):
            continue
        if "at" in rdef:
            req_at = (
                accessed["rdef_at"] - {"col_dir"}
                if "row" in rdef
                else accessed["rdef_at"] - {"row_dir"}
                if "column" in rdef
                else accessed["rdef_at"] - {"spacing_mm", "row_dir", "col_dir"}
            )
            for k in sorted(req_at - (set(rdef) | star_keys)):
                errs.append(
                    f"[SCHEMA_MISSING] {bom_p.name}: rules.{rname} missing {k!r}"
                )
        if rdef.get("type") == "supply_filter":
            for k in sorted(accessed["rdef_sf"] - set(rdef)):
                errs.append(
                    f"[SCHEMA_MISSING] {bom_p.name}: rules.{rname} missing {k!r}"
                )
        if isinstance(rdef.get("keepout"), dict):
            for k in sorted(accessed["kd"] - set(rdef["keepout"])):
                errs.append(
                    f"[SCHEMA_MISSING] {bom_p.name}: rules.{rname}.keepout missing {k!r}"
                )
    for rname, rdef in data.get("rules", {}).items():
        if not isinstance(rdef, dict):
            continue
        is_scalar_rule = rdef.get("applies_to") == ["*"] or (
            isinstance(rdef.get("applies_to"), dict) and "nets" in rdef["applies_to"]
        )
        for bkey in ("min_mm", "max_mm"):
            if bkey in rdef:
                ok = (
                    isinstance(rdef[bkey], (int, float))
                    if is_scalar_rule
                    else isinstance(rdef[bkey], dict)
                )
                if not ok:
                    errs.append(
                        f"[RULE_TYPE_MISMATCH] {bom_p.name}: rules.{rname}.{bkey} has unexpected type {type(rdef[bkey]).__name__}"
                    )
    return errs


def check_placement_sanity(bom_p: Path) -> list[str]:
    """Statically catches cross-side test points, cross-side/overlong flow chains, and edge-rail overflow."""
    from ssot import bom_rows, pour_nets, resolve_ic_pins, schema_views

    data = load_design(bom_p)
    fp = schema_views(data)
    sides = {r["Designator"]: r["Side"] for r in bom_rows(bom_p)}
    fps = {r["Designator"]: r["Footprint"] for r in bom_rows(bom_p)}
    ic_set = set(resolve_ic_pins(data))
    pours = pour_nets(data)
    errs: list[str] = []
    net_sides: dict[str, set[str]] = {}
    for nname, toks in data.get("nets", {}).items():
        if nname in pours:
            continue
        for tok in toks:
            ref = tok.split(".", 1)[0].strip()
            if ref in sides and (not fps.get(ref, "").startswith("TestPoint:")):
                net_sides.setdefault(nname, set()).add(sides[ref])
    for nname, toks in data.get("nets", {}).items():
        if nname in pours:
            continue
        tsides = net_sides.get(nname, set())
        if len(tsides) != 1:
            continue
        req_side = next(iter(tsides))
        for tok in toks:
            ref = tok.split(".", 1)[0].strip()
            if fps.get(ref, "").startswith("TestPoint:") and sides.get(ref) != req_side:
                errs.append(
                    f"[TP_WRONG_SIDE] {bom_p.name}: {ref} ({sides.get(ref)}) probes {nname} on {req_side}"
                )
    macros = fp["macros"]
    for rname, rdef in fp["rules"].items():
        if "flow" not in rdef:
            continue
        refs = macros.get(rname, [rname])
        fsides = {sides.get(r) for r in refs if r in sides}
        if len(fsides) > 1:
            errs.append(
                f"[FLOW_CROSS_SIDE] {bom_p.name}: rules.{rname} flow mixes sides {sorted(s for s in fsides if s)}"
            )
        flow_refs = [r for r in refs if r in ic_set]
        if len(flow_refs) < 2:
            errs.append(
                f"[FLOW_TOO_FEW_ICS] {bom_p.name}: rules.{rname} flow needs >=2 ICs, got {flow_refs}"
            )
    return errs


def check_edge_overhang_and_self_guards(bom_p: Path) -> list[str]:
    """Verifies at/edge inset_mm prevents courtyard overhang past Edge.Cuts and catches self-referencing rules."""
    from ssot import bom_rows, schema_views

    data = load_design(bom_p)
    fp = schema_views(data)
    rules, macros = (fp["rules"], fp["macros"])
    star = rules.get("*", {})
    edge_min = float(star.get("edge_min_mm", 0.0))
    custom_fps = data.get("footprints", {})
    part_fp = {r["Designator"]: r["Footprint"] for r in bom_rows(bom_p)}
    errs: list[str] = []

    def fp_span_mm(lib_fp: str) -> tuple[float, float] | None:
        if lib_fp in custom_fps and "courtyard_mm" in custom_fps[lib_fp]:
            cw, ch = custom_fps[lib_fp]["courtyard_mm"]
            return (float(cw), float(ch))
        if ":" in lib_fp:
            lib, mod = lib_fp.split(":", 1)
            mod_p = KICAD_FP_DIR / f"{lib}.pretty" / f"{mod}.kicad_mod"
            if mod_p.exists():
                import pcbnew

                fobj = pcbnew.FootprintLoad(str(mod_p.parent), mod_p.stem)
                xs, ys = ([], [])
                for item in fobj.GraphicalItems():
                    if item.GetLayer() in (pcbnew.F_CrtYd, pcbnew.B_CrtYd):
                        b = item.GetBoundingBox()
                        xs.extend((pcbnew.ToMM(b.GetLeft()), pcbnew.ToMM(b.GetRight())))
                        ys.extend((pcbnew.ToMM(b.GetTop()), pcbnew.ToMM(b.GetBottom())))
                if xs and ys:
                    return (max(xs) - min(xs), max(ys) - min(ys))
        return None

    for rname, rdef in rules.items():
        if not isinstance(rdef, dict):
            continue
        ap = rdef.get("applies_to")
        refs = (
            [p for t in ap for p in macros.get(t, [t])] if isinstance(ap, list) else []
        )
        for bkey in ("min_mm", "max_mm"):
            if isinstance(rdef.get(bkey), dict):
                for self_r in sorted(set(refs) & set(rdef[bkey])):
                    errs.append(
                        f"[SELF_GUARD_RULE] {bom_p.name}: rules.{rname} constrains {self_r} against itself"
                    )
        side_tok = str(rdef.get("at") or rdef.get("edge") or "").strip().upper()
        if side_tok not in ("N", "S", "E", "W"):
            continue
        inset = float(
            rdef.get(
                "inset_mm",
                rdef.get("edge_inset_mm", edge_min if "edge" in rdef else 0.0),
            )
        )
        rot = float(rdef.get("rot", star.get("rot", 0.0))) % 180.0
        for ref in refs:
            if ref not in part_fp:
                continue
            span = fp_span_mm(part_fp[ref])
            if span is None:
                continue
            w, h = (span[1], span[0]) if abs(rot - 90.0) < 0.001 else span
            half = (h if side_tok in ("N", "S") else w) * 0.5
            if inset + 1e-06 < half + edge_min:
                errs.append(
                    f"[BOARD_EDGE_OVERHANG] {bom_p.name}: rules.{rname} places {ref} at {side_tok} with inset={inset:g}mm < half_span({half:g}mm) + edge_min({edge_min:g}mm)"
                )
    return errs


def check_lp_constraint_feasibility(bom_p: Path) -> list[str]:
    """Verifies that all edge, at, and ordering rules form a mathematically feasible LP."""
    import numpy as np
    from autoplace_pcbnew import (
        extract_edge_rails,
        extract_ordering_constraints,
        extract_rigid_anchors,
        load_solver_cfg,
        solve_cassowary_lp,
    )
    from ssot import board_geometry, bom_rows, schema_views

    data = load_design(bom_p)
    fp = schema_views(data)
    g = board_geometry(data)
    custom_fps = data.get("footprints", {})
    rows = bom_rows(bom_p)
    refs = [r["Designator"] for r in rows if r["Designator"]]
    valid = set(refs)
    anchors = extract_rigid_anchors(bom_p, valid)
    mov = [r for r in refs if r not in anchors]
    erails = extract_edge_rails(bom_p, valid)
    ords = extract_ordering_constraints(bom_p, valid)
    dims: dict[str, tuple[float, float]] = {}
    for r in rows:
        ref, lfp = (r["Designator"], r["Footprint"])
        if lfp in custom_fps and "courtyard_mm" in custom_fps[lfp]:
            cw, ch = custom_fps[lfp]["courtyard_mm"]
            w, h = (float(cw), float(ch))
        elif ":" in lfp:
            lib, mod = lfp.split(":", 1)
            mp = KICAD_FP_DIR / f"{lib}.pretty" / f"{mod}.kicad_mod"
            if mp.exists():
                import pcbnew

                fo = pcbnew.FootprintLoad(str(mp.parent), mp.stem)
                xs, ys = ([], [])
                for it in fo.GraphicalItems():
                    if it.GetLayer() in (pcbnew.F_CrtYd, pcbnew.B_CrtYd):
                        b = it.GetBoundingBox()
                        xs.extend((pcbnew.ToMM(b.GetLeft()), pcbnew.ToMM(b.GetRight())))
                        ys.extend((pcbnew.ToMM(b.GetTop()), pcbnew.ToMM(b.GetBottom())))
                w, h = (
                    (max(xs) - min(xs), max(ys) - min(ys)) if xs and ys else (2.0, 2.0)
                )
            else:
                w, h = (2.0, 2.0)
        else:
            w, h = (2.0, 2.0)
        rot = erails[ref][1] if ref in erails else 0.0
        dims[ref] = (h, w) if abs(rot % 180.0 - 90.0) < 1.0 else (w, h)
    n = len(mov)
    idx_map = {r: i for i, r in enumerate(mov)}
    lb = np.array(
        [
            [g["x0"] + 0.8 + dims[r][0] * 0.5, g["y0"] + 0.8 + dims[r][1] * 0.5]
            for r in mov
        ]
    ).ravel()
    ub = np.array(
        [
            [g["x1"] - 0.8 - dims[r][0] * 0.5, g["y1"] - 0.8 - dims[r][1] * 0.5]
            for r in mov
        ]
    ).ravel()
    for i, r in enumerate(mov):
        if r in erails:
            ed, _, ins = erails[r]
            if ed == "W":
                lb[2 * i] = ub[2 * i] = g["x0"] + dims[r][0] * 0.5 + ins
            elif ed == "E":
                lb[2 * i] = ub[2 * i] = g["x1"] - dims[r][0] * 0.5 - ins
            elif ed == "N":
                lb[2 * i + 1] = ub[2 * i + 1] = g["y0"] + dims[r][1] * 0.5 + ins
            elif ed == "S":
                lb[2 * i + 1] = ub[2 * i + 1] = g["y1"] - dims[r][1] * 0.5 - ins
    ord_links: list[tuple[int, int, str, float, tuple[float, float] | None]] = []
    for ra, rb, dkey, gap in ords:
        di = 1 if dkey in ("north_of", "south_of") else 0
        if ra in idx_map and rb in idx_map:
            ord_links.append(
                (
                    idx_map[ra],
                    idx_map[rb],
                    dkey,
                    (dims[ra][di] + dims[rb][di]) * 0.5 + gap,
                    None,
                )
            )
        elif ra in idx_map and rb in anchors:
            ord_links.append(
                (
                    idx_map[ra],
                    -1,
                    dkey,
                    (dims[ra][di] + dims[rb][di]) * 0.5 + gap,
                    anchors[rb][:2],
                )
            )
    targets = np.tile([(g["x0"] + g["x1"]) * 0.5, (g["y0"] + g["y1"]) * 0.5], (n, 1))
    try:
        solve_cassowary_lp(
            n=n,
            layer_refs=mov,
            lb=lb,
            ub=ub,
            targets=targets,
            att_links=[],
            ord_links=ord_links,
            net_links=[],
            scfg=load_solver_cfg(fp),
        )
    except RuntimeError as exc:
        return [f"[LP_INFEASIBLE] {bom_p.name}: {exc}"]
    return []


def check_rule_classification(bom_p: Path) -> list[str]:
    """Fails when a [rules] entry targets unknown refs or never reaches the placer's rule view."""
    from ssot import schema_views

    data = load_design(bom_p)
    views = schema_views(data)
    known = {r["Designator"] for r in bom_rows(bom_p)} | set(views["macros"]) | {"*"}
    placement = {
        "at",
        "edge",
        "row",
        "rot",
        "min_mm",
        "max_mm",
        "priority",
        "attracted_to",
        "north_of",
        "south_of",
        "east_of",
        "west_of",
        "inset_mm",
        "column",
    }
    errs: list[str] = []
    for rname, rdef in data.get("rules", {}).items():
        ap = rdef.get("applies_to")
        if rdef.get("type") or not isinstance(ap, list):
            continue
        errs.extend(
            f"[RULE_BAD_TARGET] {bom_p.name}: rules.{rname} targets unknown {t!r}"
            for t in ap
            if t not in known
        )
        if placement & set(rdef):
            errs.extend(
                f"[RULE_UNROUTED] {bom_p.name}: rules.{rname} has placement keys but {t!r} never reaches the placer"
                for t in ap
                if t not in views["rules"]
            )
    return errs


def run_design_audit(boms: list[Path], out_md: Path | None = None) -> list[str]:
    from ssot import project_meta

    all_errs: list[str] = []
    for tp in boms:
        data = load_design(tp)
        if str(data.get("schema_version", "")) != "2.0":
            all_errs.append(
                f"[LEGACY_SCHEMA_VER] {tp.name}: schema_version must be '2.0'"
            )
        for k in ("planes", "stackup", "regions", "floorplan"):
            if k in data or (
                isinstance(data.get("board"), dict) and k in data["board"]
            ):
                all_errs.append(
                    f"[LEGACY_SCHEMA_KEY] {tp.name}: legacy key {k!r} present in design data"
                )
    for bom_p in boms:
        parts = bom_p.stem.split("_", 2)
        variant = bom_p.stem.removeprefix(parts[0] + "_" + parts[1] + "_")
        gen_dir = out_md.parent if out_md else Path(f"generated_{variant}")
        all_errs.extend(check_footprint_libraries(bom_p))
        all_errs.extend(
            check_kicad10_legacy_schemas(
                gen_dir, project_meta(load_design(bom_p))["name"]
            )
        )
        all_errs.extend(check_spice_prefixes(bom_p))
        all_errs.extend(check_spice_values(bom_p))
        all_errs.extend(check_netlist_and_ic_specs(bom_p, gen_dir))
        all_errs.extend(check_kicad_annotation_suffixes(bom_p))
        all_errs.extend(check_bom_sides(bom_p))
        all_errs.extend(check_floorplan_ssot(bom_p))
        all_errs.extend(check_rule_classification(bom_p))
        all_errs.extend(check_part_pinouts(bom_p))
        all_errs.extend(check_design_schema_coverage(bom_p))
        all_errs.extend(check_design_rule_schemas(bom_p))
        if "check_placement_sanity" in globals():
            all_errs.extend(check_placement_sanity(bom_p))
        all_errs.extend(check_edge_overhang_and_self_guards(bom_p))
        all_errs.extend(check_lp_constraint_feasibility(bom_p))
    if not all_errs:
        all_errs.extend(check_handover_designator_ssot(boms))
    return all_errs


def main() -> None:
    boms, out_md = _parse_cli()
    errs = run_design_audit(boms, out_md)
    if errs:
        sys.exit("FOUND DESIGN AUDIT ISSUES:\n" + "\n".join(f"  - {e}" for e in errs))
    msg = f"SUCCESS ({', '.join(b.name for b in boms)}): Zero design, footprint, netlist, or schema issues."
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(f"# Design Audit\n\n- {msg}\n", encoding="utf-8")
    print(msg)


if __name__ == "__main__":
    main()
