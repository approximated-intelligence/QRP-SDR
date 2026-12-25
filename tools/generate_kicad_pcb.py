import faulthandler
import json

faulthandler.enable()
import sys
from pathlib import Path

from ssot import split_pin_token

for _p in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3/dist-packages"):
    if _p not in sys.path:
        sys.path.append(_p)
import pcbnew

KICAD_FP_DIR = Path("/usr/share/kicad/footprints")


def _set_lcsc_field(fp: pcbnew.FOOTPRINT, lcsc: str) -> None:
    if not lcsc:
        return
    fp.SetField("LCSC", lcsc)
    fld = fp.GetField("LCSC")
    if fld is not None:
        fld.SetVisible(False)


def _init_custom_fp(
    *, board: pcbnew.BOARD, fpid: str, des: str, val: str, cw: float, ch: float
) -> pcbnew.FOOTPRINT:
    """Creates a custom footprint in footprint-local coordinates centered at (0, 0)."""
    fp = pcbnew.FOOTPRINT(board)
    fp.SetFPIDAsString(fpid)
    fp.SetReference(des)
    fp.SetValue(val)
    crtyd = pcbnew.PCB_SHAPE(fp)
    crtyd.SetShape(pcbnew.SHAPE_T_RECT)
    crtyd.SetLayer(pcbnew.F_CrtYd)
    crtyd.SetWidth(pcbnew.FromMM(0.05))
    crtyd.SetStart(pcbnew.VECTOR2I(pcbnew.FromMM(-cw), pcbnew.FromMM(-ch)))
    crtyd.SetEnd(pcbnew.VECTOR2I(pcbnew.FromMM(cw), pcbnew.FromMM(ch)))
    fp.Add(crtyd)
    fp.SetAttributes(pcbnew.FP_SMD)
    board.Add(fp)
    return fp


def parse_ssot(
    bom_path: Path,
) -> tuple[list[dict[str, str]], dict[str, list[tuple[str, str]]]]:
    from ssot import bom_rows, exception_refs, load_design, resolve_pin_groups

    data = load_design(bom_path)
    parts = bom_rows(bom_path)
    p_groups = resolve_pin_groups(data)
    skip_net = exception_refs(data=data, tag="netlist", kind="skip")
    nets: dict[str, list[tuple[str, str]]] = {}
    for cur, toks in data.get("nets", {}).items():
        nets.setdefault(cur, [])
        for tok in toks:
            if "." in tok:
                ref, pin_tok = tok.split(".", 1)
                pnum = split_pin_token(pin_tok)
                for expanded in p_groups.get((ref, pnum), [pnum]):
                    nets[cur].append((ref, expanded))
    referenced = {ref for nodes in nets.values() for ref, _ in nodes}
    orphans = [
        p["Designator"]
        for p in parts
        if p["Designator"] not in skip_net and p["Designator"] not in referenced
    ]
    if orphans:
        raise ValueError(f"{bom_path.name}: parts missing from [nets]: {orphans}")
    return (parts, nets)


def get_verified_footprint(des: str, fp: str) -> str:
    """Returns verified KiCad Lib:Mod footprint directly from part footprint field; fails closed."""
    if ":" in fp:
        return fp.strip()
    raise ValueError(f"{des}: footprint {fp!r} must be explicit Lib:Mod")


def resolve_footprint_path(lib_fp: str) -> Path:
    """Resolves exact KiCad 10 .kicad_mod path without directory globbing."""
    lib, mod = lib_fp.split(":", 1)
    exact = KICAD_FP_DIR / f"{lib}.pretty" / f"{mod}.kicad_mod"
    if exact.exists():
        return exact
    raise FileNotFoundError(
        f"Missing KiCad 10 footprint {lib_fp} at {exact} (run tools/sync_kicad10_footprints.py)"
    )


def build_declarative_footprint(
    *,
    board: pcbnew.BOARD,
    lib_fp: str,
    spec: dict,
    des: str,
    val: str,
    layer: str,
    x: float,
    y: float,
    pnets: dict[str, pcbnew.NETINFO_ITEM],
    dot_max_mm,
) -> pcbnew.FOOTPRINT:
    """Builds any Custom:* footprint from [footprints] design data geometry in local coords, then places at (x, y)."""
    cw, ch = (float(v) * 0.5 for v in spec["courtyard_mm"])
    fp = _init_custom_fp(board=board, fpid=lib_fp, des=des, val=val, cw=cw, ch=ch)
    match spec:
        case {"pin_alias": pin_alias}:
            alias = {str(k): str(v) for k, v in pin_alias.items()}
        case _:
            alias = {}
    mapped_nets = {alias.get(k, k): v for k, v in pnets.items()}
    raw_pads = spec["pads"]
    pad_items = (
        [(str(k), v) for k, v in raw_pads.items()]
        if isinstance(raw_pads, dict)
        else [(str(p["num"]), p) for p in raw_pads]
    )
    for pnum, pdef in pad_items:
        pad = pcbnew.PAD(fp)
        pad.SetNumber(pnum)
        shp = str(pdef.get("shape", "rect")).lower()
        pad.SetShape(
            pcbnew.PAD_SHAPE_CIRCLE
            if shp == "circle"
            else pcbnew.PAD_SHAPE_ROUNDRECT
            if shp == "roundrect"
            else pcbnew.PAD_SHAPE_RECT
        )
        if shp == "roundrect":
            pad.SetRoundRectRadiusRatio(float(pdef.get("radius_ratio", 0.16)))
        pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
        pad.SetPosition(
            pcbnew.VECTOR2I(
                pcbnew.FromMM(float(pdef["x_mm"])), pcbnew.FromMM(float(pdef["y_mm"]))
            )
        )
        pad.SetSize(
            pcbnew.VECTOR2I(
                pcbnew.FromMM(float(pdef["w_mm"])), pcbnew.FromMM(float(pdef["h_mm"]))
            )
        )
        if pdef.get("solder_mask", True):
            pad.SetLayerSet(pad.SMDMask())
        else:
            lset = pcbnew.LSET()
            lset.AddLayer(pcbnew.F_Cu)
            pad.SetLayerSet(lset)
        if pnum in mapped_nets:
            pad.SetNet(mapped_nets[pnum])
        if shp == "ring":
            ring_w = (float(pdef["w_mm"]) - float(pdef["inner_mm"])) / 2
            ring_r = (float(pdef["w_mm"]) + float(pdef["inner_mm"])) / 4
            pad.SetShape(pcbnew.PAD_SHAPE_CUSTOM)
            pad.SetAnchorPadShape(pcbnew.F_Cu, pcbnew.PAD_SHAPE_CIRCLE)
            pad.SetSize(pcbnew.VECTOR2I(pcbnew.FromMM(ring_w), pcbnew.FromMM(ring_w)))
            pad.SetPosition(
                pcbnew.VECTOR2I(
                    pcbnew.FromMM(float(pdef["x_mm"]) + ring_r),
                    pcbnew.FromMM(float(pdef["y_mm"])),
                )
            )
            ring = pcbnew.PCB_SHAPE(None, pcbnew.SHAPE_T_CIRCLE)
            ring.SetStart(pcbnew.VECTOR2I(pcbnew.FromMM(-ring_r), 0))
            ring.SetEnd(pcbnew.VECTOR2I(0, 0))
            ring.SetWidth(pcbnew.FromMM(ring_w))
            ring.SetFilled(False)
            ring.thisown = False
            pad.AddPrimitiveShape(pcbnew.F_Cu, ring)
        fp.Add(pad)
    match spec:
        case {"holes": holes}:
            hole_defs = list(holes)
        case _:
            hole_defs = []
    for hdef in hole_defs:
        hole = pcbnew.PAD(fp)
        hole.SetNumber("")
        hole.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
        hole.SetAttribute(pcbnew.PAD_ATTRIB_NPTH)
        hole.SetLayerSet(hole.UnplatedHoleMask())
        hole_d = pcbnew.FromMM(float(hdef["drill_mm"]))
        hole.SetDrillSize(pcbnew.VECTOR2I(hole_d, hole_d))
        hole.SetSize(pcbnew.VECTOR2I(hole_d, hole_d))
        hole.SetPosition(
            pcbnew.VECTOR2I(
                pcbnew.FromMM(float(hdef["x_mm"])), pcbnew.FromMM(float(hdef["y_mm"]))
            )
        )
        fp.Add(hole)
    if (
        len(pad_items) > 2
        and (not spec.get("dnp"))
        and (not any(k in lib_fp for k in ("Jack", "USB_C")))
    ):
        _, first = next(iter(pad_items))
        px, py = (float(first["x_mm"]), float(first["y_mm"]))
        pw, ph = (float(first["w_mm"]), float(first["h_mm"]))
        rad = min(pw, ph, dot_max_mm) * 0.5
        all_l = min(
            [-cw] + [float(p["x_mm"]) - float(p["w_mm"]) * 0.5 for _, p in pad_items]
        )
        all_r = max(
            [cw] + [float(p["x_mm"]) + float(p["w_mm"]) * 0.5 for _, p in pad_items]
        )
        all_t = min(
            [-ch] + [float(p["y_mm"]) - float(p["h_mm"]) * 0.5 for _, p in pad_items]
        )
        all_b = max(
            [ch] + [float(p["y_mm"]) + float(p["h_mm"]) * 0.5 for _, p in pad_items]
        )
        along_x = abs(px) / max(cw, 0.1) >= abs(py) / max(ch, 0.1)
        dx_m = (
            (all_l - 2.2 * rad if px <= 0.0 else all_r + 2.2 * rad) if along_x else px
        )
        dy_m = py if along_x else all_t - 2.2 * rad if py <= 0.0 else all_b + 2.2 * rad
        ctr = pcbnew.VECTOR2I(pcbnew.FromMM(dx_m), pcbnew.FromMM(dy_m))
        mark = pcbnew.PCB_SHAPE(fp)
        mark.SetShape(pcbnew.SHAPE_T_CIRCLE)
        mark.SetLayer(pcbnew.F_SilkS)
        mark.SetWidth(pcbnew.FromMM(0.12))
        mark.SetFilled(True)
        mark.SetStart(ctr)
        mark.SetEnd(pcbnew.VECTOR2I(ctr.x + pcbnew.FromMM(rad), ctr.y))
        fp.Add(mark)
    if spec.get("dnp"):
        fp.SetDNP(True)
    fp.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(x), pcbnew.FromMM(y)))
    if layer == "B.Cu":
        fp.Flip(fp.GetPosition(), False)
    return fp


def load_kicad_mod(
    *,
    board: pcbnew.BOARD,
    lib_fp: str,
    des: str,
    val: str,
    layer: str,
    x: float,
    y: float,
    pnets: dict[str, pcbnew.NETINFO_ITEM],
    custom_fps: dict[str, dict] | None,
    part_meta: dict | None = None,
    dot_max_mm=None,
) -> pcbnew.FOOTPRINT:
    meta = part_meta or {}
    if custom_fps and lib_fp in custom_fps:
        return build_declarative_footprint(
            board=board,
            lib_fp=lib_fp,
            spec=custom_fps[lib_fp],
            des=des,
            val=val,
            layer=layer,
            x=x,
            y=y,
            pnets=pnets,
            dot_max_mm=dot_max_mm,
        )
    mod_path = resolve_footprint_path(lib_fp)
    fp = pcbnew.FootprintLoad(str(mod_path.parent), mod_path.stem)
    fp.SetFPIDAsString(lib_fp)
    fp.SetReference(des)
    fp.SetValue(val)
    fp.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(x), pcbnew.FromMM(y)))
    board.Add(fp)
    if meta.get("dnp"):
        fp.SetDNP(True)
    if layer == "B.Cu":
        fp.Flip(fp.GetPosition(), False)
    if meta.get("strip_edge_cuts"):
        for gi in list(fp.GraphicalItems()):
            if gi.GetLayer() == pcbnew.Edge_Cuts:
                fp.Remove(gi)
    default_alias = {
        "G": "1",
        "S": "2",
        "D": "3",
        "A": "1",
        "K": "3",
        "C": "1",
        "a": "1",
        "b": "2",
    }
    alias = {
        **default_alias,
        **{str(k): str(v) for k, v in meta.get("pin_alias", {}).items()},
    }
    resolved = {alias.get(k, k): v for k, v in pnets.items()}
    for pad in fp.Pads():
        ni = resolved.get(pad.GetNumber())
        if ni is not None:
            pad.SetNet(ni)
    return fp


def build_pcb(
    *,
    parts: list[dict[str, str]],
    nets: dict[str, list[tuple[str, str]]],
    out_path: Path,
    fp_spec: dict,
    custom_fps=None,
    parts_meta=None,
) -> None:
    fp = fp_spec
    brd = fp["board"]
    dot_max_mm = float(fp["rules"]["*"]["pin1_dot_max_mm"])
    x0, y0 = (float(v) for v in brd["origin_mm"])
    bw, bh = (float(brd["width_mm"]), float(brd["height_mm"]))
    x1, y1 = (x0 + bw, y0 + bh)
    layers = list(brd["layers"])
    board = pcbnew.CreateEmptyBoard()
    board.SetCopperLayerCount(len(layers))
    net_items = {
        name: pcbnew.NETINFO_ITEM(board, name, idx)
        for idx, name in enumerate(nets.keys(), start=1)
    }
    for ni in net_items.values():
        board.Add(ni)
    pin_net = {
        (ref, pin): net_items[name]
        for name, nodes in nets.items()
        for ref, pin in nodes
    }
    comp_pins: dict[str, list[str]] = {}
    for nodes in nets.values():
        for ref, pin in nodes:
            comp_pins.setdefault(ref, []).append(pin)
    top_i = bot_i = 0
    for p in parts:
        des, val, fp_str, lcsc = (
            p["Designator"],
            p["Comment"],
            p["Footprint"],
            p["LCSC Part #"],
        )
        on_top = p["Side"].strip().lower() == "top"
        x, y = (
            (x1 + 8.7 + top_i % 10 * 8.0, y0 + 42.0 + top_i // 10 * 6.0)
            if on_top
            else (x0 + 42.3 + bot_i % 14 * 8.0, y1 + 24.0 + bot_i // 14 * 6.0)
        )
        top_i += 1 if on_top else 0
        bot_i += 0 if on_top else 1
        pnets = {
            pnum: pin_net[des, pnum]
            for pnum in comp_pins.get(des, ("1", "2"))
            if (des, pnum) in pin_net
        }
        fp_obj = load_kicad_mod(
            board=board,
            lib_fp=get_verified_footprint(des, fp_str),
            des=des,
            val=val,
            layer="F.Cu" if on_top else "B.Cu",
            x=x,
            y=y,
            pnets=pnets,
            custom_fps=custom_fps,
            part_meta=(parts_meta or {}).get(des),
            dot_max_mm=dot_max_mm,
        )
        _set_lcsc_field(fp_obj, lcsc)
    edge_ins = float(brd["fab_rules"]["edge_clearance_mm"])
    for ax, ay, bx, by in (
        (x0, y0, x1, y0),
        (x1, y0, x1, y1),
        (x1, y1, x0, y1),
        (x0, y1, x0, y0),
    ):
        seg = pcbnew.PCB_SHAPE(board)
        seg.SetShape(pcbnew.SHAPE_T_SEGMENT)
        seg.SetLayer(pcbnew.Edge_Cuts)
        seg.SetWidth(pcbnew.FromMM(0.16))
        seg.SetStart(pcbnew.VECTOR2I(pcbnew.FromMM(ax), pcbnew.FromMM(ay)))
        seg.SetEnd(pcbnew.VECTOR2I(pcbnew.FromMM(bx), pcbnew.FromMM(by)))
        board.Add(seg)
    for lname, ldef in brd["layer"].items():
        if isinstance(ldef, dict) and ldef.get("type") == "plane":
            lid = board.GetLayerID(lname)
            nname = str(ldef["net"])
            if lid >= 0 and nname in net_items:
                if not ldef["tracks"]:
                    board.SetLayerType(lid, pcbnew.LT_POWER)
                z = pcbnew.ZONE(board)
                z.SetLayer(lid)
                z.SetNet(net_items[nname])
                poly = z.Outline()
                poly.NewOutline()
                for px, py in (
                    (x0 + edge_ins, y0 + edge_ins),
                    (x1 - edge_ins, y0 + edge_ins),
                    (x1 - edge_ins, y1 - edge_ins),
                    (x0 + edge_ins, y1 - edge_ins),
                ):
                    poly.Append(pcbnew.FromMM(px), pcbnew.FromMM(py))
                board.Add(z)
    pcbnew.SaveBoard(str(out_path), board, True)


def _parse_cli() -> tuple[Path, Path]:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=Path, required=True)
    ap.add_argument("--out-board", type=Path, required=True)
    ns = ap.parse_args()
    return (ns.design, ns.out_board)


def main() -> None:
    design_p, out_path = _parse_cli()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from ssot import _iter_parts, load_design, schema_views

    data = load_design(design_p)
    fp_spec = schema_views(data)
    custom_fps = data.get("footprints", {})
    parts_meta = dict(_iter_parts(data))
    parts, nets = parse_ssot(design_p)
    build_pcb(
        parts=parts,
        nets=nets,
        out_path=out_path,
        fp_spec=fp_spec,
        custom_fps=custom_fps,
        parts_meta=parts_meta,
    )
    from generate_kicad_sch import build_netclass_defs, resolve_net_classes

    out_pro = out_path.with_suffix(".kicad_pro")
    net_settings = {
        "classes": build_netclass_defs(design_p),
        "meta": {"version": 4},
        "netclass_assignments": resolve_net_classes(design_p, nets),
    }
    out_pro.write_text(
        json.dumps(
            {
                "meta": {"filename": out_pro.name, "version": 3},
                "net_settings": net_settings,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {out_path} ({len(parts)} footprints staged cleanly, {len(nets)} nets)",
        flush=True,
    )


if __name__ == "__main__":
    main()
