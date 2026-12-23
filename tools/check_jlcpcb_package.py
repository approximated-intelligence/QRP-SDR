import csv
import re
import sys
from pathlib import Path
from typing import NamedTuple


def _parse_cli() -> tuple[Path, Path, bool]:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", type=Path, required=True)
    ap.add_argument("--design", type=Path, required=True)
    ap.add_argument("--placed-only", action="store_true")
    ns = ap.parse_args()
    return (ns.gen_dir, ns.design, ns.placed_only)


from ssot import exception_refs, fab_rules, load_design, pour_nets, project_meta

GEN_DIR, BOM_PATH, PLACED_ONLY = _parse_cli()
if not BOM_PATH.exists():
    sys.exit(f"FAILED (missing required design: {BOM_PATH})")
_DATA = load_design(BOM_PATH)
_META = project_meta(_DATA)
_FAB = fab_rules(_DATA)
BOARD_NAME = _META["name"]
POUR_NETS = pour_nets(_DATA)
OUT_DIR = GEN_DIR / "jlcpcb_out"
CPL_PATH = OUT_DIR / _META["cpl_file"]
DRC_PATH = GEN_DIR / "drc_report.rpt"
PCB_PATH = GEN_DIR / f"{BOARD_NAME}.kicad_pcb"


def _fp_view(design_p: Path) -> dict:
    from ssot import load_design, schema_views

    return (
        schema_views(load_design(design_p))
        if design_p.exists()
        else {
            "board": {},
            "macros": {},
            "rules": {},
            "isolation": {},
            "stitching": {},
            "net_rules": {},
        }
    )


def audit_trace_lengths(pcb_path: Path) -> list[str]:
    """Audits routed copper lengths and skew against net_rules in design."""
    if not pcb_path.exists():
        return [f"Missing input: {pcb_path}"]
    lengths: dict[str, float] = {}
    for s in parse_pcb_copper(pcb_path):
        if s.layer != "via" and s.net:
            lengths[s.net] = (
                lengths.get(s.net, 0.0)
                + ((s.x2 - s.x1) ** 2 + (s.y2 - s.y1) ** 2) ** 0.5
            )
    errs: list[str] = []
    _net_rules = _fp_view(BOM_PATH)["net_rules"]
    for rname, rdef in _net_rules.items():
        grp = [n for n in rdef["nets"] if n in lengths]
        if not grp:
            continue
        vals = [lengths[n] for n in grp]
        if "max_mm" in rdef and max(vals) > float(rdef["max_mm"]):
            errs.append(
                f"{pcb_path.name}: net_rules.{rname} {[round(v, 2) for v in vals]}mm > {float(rdef['max_mm']):g}mm"
            )
        if (
            "max_skew_mm" in rdef
            and len(vals) >= 2
            and (max(vals) - min(vals) > float(rdef["max_skew_mm"]))
        ):
            errs.append(
                f"{pcb_path.name}: net_rules.{rname} skew {max(vals) - min(vals):.2f}mm > {float(rdef['max_skew_mm']):g}mm"
            )
    return errs


def _load_board(pcb_path: Path):
    for dist_p in (
        "/usr/lib/python3/dist-packages",
        "/usr/local/lib/python3/dist-packages",
    ):
        if dist_p not in sys.path:
            sys.path.append(dist_p)
    import pcbnew

    return (pcbnew, pcbnew.LoadBoard(str(pcb_path)))


def audit_pcb_geometry(pcb_path: Path) -> list[str]:
    """Audits KiCad 10 BOARD tracks (>=0.09mm) and vias (0.40/0.20/0.09mm) via pcbnew."""
    if not pcb_path.exists():
        return [f"Missing PCB file for geometry audit: {pcb_path}"]
    pcbnew, board = _load_board(pcb_path)
    errs: list[str] = []
    tol = 0.0001
    thin_tracks: list[float] = []
    small_vias: list[str] = []
    for item in board.GetTracks():
        if item.Type() == pcbnew.PCB_TRACE_T:
            w_mm = pcbnew.ToMM(item.GetWidth())
            if w_mm + tol < _FAB["min_track_mm"]:
                thin_tracks.append(w_mm)
        elif item.Type() == pcbnew.PCB_VIA_T:
            dia, drl = (pcbnew.ToMM(item.GetWidth()), pcbnew.ToMM(item.GetDrill()))
            ring = (dia - drl) * 0.5
            if (
                dia + tol < _FAB["min_via_dia_mm"]
                or drl + tol < _FAB["min_via_drill_mm"]
                or ring + tol < _FAB["min_track_mm"]
            ):
                small_vias.append(f"size={dia:.3f}/drill={drl:.3f}/ring={ring:.3f}")
    if thin_tracks:
        errs.append(
            f"{pcb_path.name}: {len(thin_tracks)} track(s) below 0.09mm (min={min(thin_tracks):.4f}mm)"
        )
    if small_vias:
        errs.append(
            f"{pcb_path.name}: {len(small_vias)} via(s) violate 0.40/0.20/0.09mm limits: {small_vias[:5]}"
        )
    return errs


def audit_bom_pcb_footprints(
    bom_rows: dict[str, dict[str, str]], pcb_path: Path
) -> list[str]:
    """Verifies every populated BOM designator exists on BOARD via pcbnew."""
    if not pcb_path.exists():
        return [f"Missing input: {p}" for p in (pcb_path,) if not p.exists()]
    _, board = _load_board(pcb_path)
    pcb_fps = {
        fp.GetReference(): str(fp.GetFPIDAsString())
        for fp in board.GetFootprints()
        if fp.GetReference()
    }
    errs: list[str] = []
    pkg_tokens = (
        "0402",
        "0603",
        "0805",
        "1206",
        "1812",
        "2512",
        "SOT-23",
        "SOIC-8",
        "MSOP-10",
        "TSSOP-16",
        "WSON-8",
    )
    for ref, row in sorted(bom_rows.items()):
        if (row.get("DNP") or "").strip().upper() == "DNP":
            continue
        if ref not in pcb_fps:
            errs.append(f"{pcb_path.name}: BOM part {ref} missing from PCB")
            continue
        bom_fp, placed_fp = ((row.get("Footprint") or "").strip(), pcb_fps[ref])
        for tok in pkg_tokens:
            if (
                tok in bom_fp
                and tok not in placed_fp
                and (not (tok == "1206" and "1812" in placed_fp))
            ):
                errs.append(
                    f"{pcb_path.name}: {ref} BOM footprint {bom_fp!r} mismatches PCB {placed_fp!r}"
                )
    return errs


def parse_pcb_copper(pcb_path: Path) -> tuple[Seg, ...]:
    """Extracts all tracks and vias from BOARD via pcbnew."""
    pcbnew, board = _load_board(pcb_path)
    out: list[Seg] = []
    for item in board.GetTracks():
        if item.Type() == pcbnew.PCB_TRACE_T:
            st, en = (item.GetStart(), item.GetEnd())
            out.append(
                Seg(
                    net=item.GetNetname(),
                    layer=board.GetLayerName(item.GetLayer()),
                    x1=pcbnew.ToMM(st.x),
                    y1=pcbnew.ToMM(st.y),
                    x2=pcbnew.ToMM(en.x),
                    y2=pcbnew.ToMM(en.y),
                )
            )
        elif item.Type() == pcbnew.PCB_VIA_T:
            pos = item.GetPosition()
            x, y = (pcbnew.ToMM(pos.x), pcbnew.ToMM(pos.y))
            out.append(Seg(net=item.GetNetname(), layer="via", x1=x, y1=y, x2=x, y2=y))
    return tuple(out)


def audit_copper_parse_sanity(pcb_path: Path) -> list[str]:
    """Verifies routed copper segments exist and no arc tracks are present on BOARD."""
    if not pcb_path.exists():
        return [f"Missing input: {p}" for p in (pcb_path,) if not p.exists()]
    pcbnew, board = _load_board(pcb_path)
    errs: list[str] = []
    segs = [s for s in parse_pcb_copper(pcb_path) if s.layer != "via"]
    if not segs:
        errs.append(f"{pcb_path.name}: parse_pcb_copper found 0 routed track segments")
    arcs = sum(1 for item in board.GetTracks() if item.Type() == pcbnew.PCB_ARC_T)
    if arcs > 0:
        errs.append(f"{pcb_path.name}: {arcs} arc track(s) present")
    return errs


def audit_excellon_drill(drl_path: Path) -> list[str]:
    """Verifies Excellon drill file has valid tools >= 0.15mm and non-empty hit coordinates."""
    if not drl_path.exists():
        return [f"Missing drill file: {drl_path}"]
    txt = drl_path.read_text(encoding="utf-8")
    tools = [
        float(m.group(1)) for m in re.finditer("^T\\d+C([0-9.]+)", txt, re.MULTILINE)
    ]
    hits = re.findall("^X[0-9.-]+Y[0-9.-]+", txt, re.MULTILINE)
    errs: list[str] = []
    if not tools or not hits:
        errs.append(f"{drl_path.name}: missing drill tools or hit coordinates")
    elif min(tools) + 0.0001 < _FAB["min_via_drill_mm"]:
        errs.append(
            f"{drl_path.name}: drill tool below 0.15mm (min={min(tools):.3f}mm)"
        )
    return errs


def _board_box() -> tuple[float, float, float, float]:
    brd = _fp_view(BOM_PATH)["board"]
    x0, y0 = (float(v) for v in brd["origin_mm"])
    return (x0, y0, float(brd["width_mm"]), float(brd["height_mm"]))


def audit_edge_cuts(gm1_path: Path) -> list[str]:
    """Verifies Edge_Cuts Gerber bounding box matches [floorplan.board] width_mm x height_mm within 0.05mm."""
    import pcbnew

    if not gm1_path.exists():
        return [f"Missing Edge_Cuts Gerber: {gm1_path}"]
    txt = gm1_path.read_text(encoding="utf-8")
    xs = [
        pcbnew.ToMM(int(m.group(1)))
        for m in re.finditer("^X(-?\\d+)Y(-?\\d+)D0[12]\\*", txt, re.MULTILINE)
    ]
    ys = [
        pcbnew.ToMM(int(m.group(2)))
        for m in re.finditer("^X(-?\\d+)Y(-?\\d+)D0[12]\\*", txt, re.MULTILINE)
    ]
    if not xs or not ys:
        return [f"{gm1_path.name}: no outline coordinates found"]
    _, _, exp_w, exp_h = _board_box()
    w, h = (max(xs) - min(xs), max(ys) - min(ys))
    if abs(w - exp_w) > 0.05 or abs(h - exp_h) > 0.05:
        return [
            f"{gm1_path.name}: outline span {w:.2f}x{h:.2f}mm != {exp_w:.2f}x{exp_h:.2f}mm"
        ]
    return []


def audit_cpl_format(cpl_path: Path) -> list[str]:
    """Verifies JLCPCB CPL column headers and valid top/bottom sides."""
    errs: list[str] = []
    with cpl_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required_cols = {"Ref", "Val", "Package", "PosX", "PosY", "Rot", "Side"}
        if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
            return [
                f"{cpl_path.name}: missing required JLCPCB columns {sorted(required_cols)}"
            ]
        for row in reader:
            ref = (row.get("Ref") or "").strip()
            side = (row.get("Side") or "").strip().lower()
            if side not in ("top", "bottom"):
                errs.append(f"{cpl_path.name}: invalid Side={side!r} for {ref}")
    return errs


REQUIRED_GERBERS = (
    f"{BOARD_NAME}-F_Cu.gtl",
    f"{BOARD_NAME}-In1_Cu.g1",
    f"{BOARD_NAME}-In2_Cu.g2",
    f"{BOARD_NAME}-B_Cu.gbl",
    f"{BOARD_NAME}-F_Mask.gts",
    f"{BOARD_NAME}-B_Mask.gbs",
    f"{BOARD_NAME}-F_Silkscreen.gto",
    f"{BOARD_NAME}-B_Silkscreen.gbo",
    f"{BOARD_NAME}-Edge_Cuts.gm1",
    f"{BOARD_NAME}.drl",
)
NO_PICKPLACE_REFS = exception_refs(data=_DATA, tag="cpl", kind="skip")


class Seg(NamedTuple):
    net: str
    layer: str
    x1: float
    y1: float
    x2: float
    y2: float


def audit_digital_in_rf_zone(pcb_path: Path, cpl_path: Path) -> list[str]:
    """Enforces isolation trace_quiet_mm between emitter nets and susceptible parts."""
    if not (pcb_path.exists() and cpl_path.exists()):
        return [f"Missing input: {p}" for p in (pcb_path, cpl_path) if not p.exists()]
    fp = _fp_view(BOM_PATH)
    _half_grid = float(fp["board"]["grid_mm"]) * 0.5
    rules, macros = (fp["rules"], fp["macros"])
    with cpl_path.open(encoding="utf-8") as fh:
        rows = {(r.get("Ref") or "").strip(): r for r in csv.DictReader(fh)}
    net_bands: dict[str, set[str]] = {}
    for nname, toks in _DATA.get("nets", {}).items():
        if nname not in POUR_NETS:
            for tok in toks:
                ref = tok.split(".", 1)[0].strip()
                for m, pl in macros.items():
                    if ref in pl:
                        net_bands.setdefault(nname, set()).update(
                            rules.get(m, {}).get("emit", ())
                        )
    errs: list[str] = []
    segs = parse_pcb_copper(pcb_path)
    for iname, idef in fp["isolation"].items():
        q_mm, eband, sband = (
            float(idef["trace_quiet_mm"]),
            idef["emit"],
            idef["susceptible"],
        )
        max_inc = float(idef["max_incursion_mm"])
        if q_mm <= 0.0 or not eband or (not sband):
            continue
        spots = [
            (
                float(r["PosX"]),
                abs(float(r["PosY"])),
                "F.Cu" if r["Side"].strip() == "top" else "B.Cu",
            )
            for ref, r in rows.items()
            if ref in {r for m in idef["victims"] for r in macros[m]}
        ]
        inside: dict[str, float] = {}
        for s in segs:
            if eband in net_bands.get(s.net, ()):
                length = max(
                    ((s.x2 - s.x1) ** 2 + (s.y2 - s.y1) ** 2) ** 0.5,
                    0.5 if s.layer == "via" else 0.0,
                )
                n = int(length / _half_grid) + 1
                for k in range(n):
                    px, py = (
                        s.x1 + (s.x2 - s.x1) * (k + 0.5) / n,
                        s.y1 + (s.y2 - s.y1) * (k + 0.5) / n,
                    )
                    if any(
                        (
                            (s.layer == "via" or lyr == s.layer)
                            and abs(px - bx) < q_mm
                            and (abs(py - by) < q_mm)
                            for bx, by, lyr in spots
                        )
                    ):
                        inside[s.net] = inside.get(s.net, 0.0) + length / n
        errs.extend(
            (
                f"{pcb_path.name}: {eband} net {net} runs {mm:.1f}mm within {q_mm:g}mm of {sband} parts ({iname})"
                for net, mm in sorted(inside.items())
                if mm > max_inc
            )
        )
    return errs


def audit_tracks_off_planes(pcb_path: Path) -> list[str]:
    """Layers the design closes to tracks ("tracks": False) carry only their plane; a track there cuts it."""
    planes = {
        n
        for n, d in _fp_view(BOM_PATH)["board"]["layer"].items()
        if isinstance(d, dict) and d.get("tracks") is False
    }
    counts: dict[str, int] = {}
    for seg in parse_pcb_copper(pcb_path):
        if seg.layer in planes:
            counts[seg.layer] = counts.get(seg.layer, 0) + 1
    return [
        f"{pcb_path}: {n} track segments on plane layer {layer}"
        for layer, n in sorted(counts.items())
    ]


def audit_placement_rules(pcb_path: Path) -> list[str]:
    """Audits all placed footprints (including DNP mounting holes) against at, rot, ordering, min_mm, max_mm, and courtyard overlap."""
    if not pcb_path.exists():
        return [f"Missing input: {pcb_path}"]
    from autoplace_pcbnew import (
        extract_ordering_constraints,
        measure_footprint,
        overlaps,
    )
    from ssot import board_landmarks

    pcbnew, board = _load_board(pcb_path)
    fp_view = _fp_view(BOM_PATH)
    rules, macros = (fp_view["rules"], fp_view["macros"])
    star = rules.get("*", {})
    fps = {fp.GetReference(): fp for fp in board.GetFootprints() if fp.GetReference()}
    pos: dict[str, tuple[float, float]] = {}
    rot_deg: dict[str, float] = {}
    boxes: list[tuple[str, int, float, float, float, float, bool]] = []
    for ref, fp in fps.items():
        deg = float(fp.GetOrientationDegrees()) % 360.0
        _, _, w, h = measure_footprint(fp=fp, deg=deg, halo_mm=0.0)
        b = fp.GetBoundingBox()
        cx, cy = (pcbnew.ToMM(b.GetCenter().x), pcbnew.ToMM(b.GetCenter().y))
        pos[ref], rot_deg[ref] = ((cx, cy), deg)
        is_tht = any(
            p.GetAttribute() in (pcbnew.PAD_ATTRIB_PTH, pcbnew.PAD_ATTRIB_NPTH)
            for p in fp.Pads()
        )
        boxes.append((ref, fp.GetLayer(), cx, cy, w, h, is_tht))
    errs: list[str] = []
    for i, (ra, la, ax, ay, aw, ah, ta) in enumerate(boxes):
        for rb, lb, bx, by, bw, bh, tb in boxes[i + 1 :]:
            if (la == lb or ta or tb) and overlaps(
                ax=ax, ay=ay, aw=aw, ah=ah, bx=bx, by=by, bw=bw, bh=bh, pad=-0.05
            ):
                errs.append(
                    f"{pcb_path.name}: courtyard collision {ra}@({ax:.1f},{ay:.1f}) <-> {rb}@({bx:.1f},{by:.1f})"
                )
    for ra, rdef in rules.items():
        if ra == "*":
            continue
        if "at" in rdef:
            ins = (
                float(rdef["inset_mm"])
                if "inset_mm" in rdef
                else float(rdef["edge_inset_mm"])
                if "edge_inset_mm" in rdef
                else 0.0
            )
            lm = board_landmarks(data=_DATA, inset_mm=ins)
            if rdef["at"] in lm:
                tx, ty = lm[rdef["at"]]
                tol = (
                    float(
                        rdef["search_mm"] if "search_mm" in rdef else star["search_mm"]
                    )
                    + 1.0
                )
                tgt = str(rdef.get("anchor", ra))
                if tgt in pos and "row" not in rdef:
                    d_at = ((pos[tgt][0] - tx) ** 2 + (pos[tgt][1] - ty) ** 2) ** 0.5
                    if d_at > tol:
                        errs.append(
                            f"{pcb_path.name}: {tgt} at ({pos[tgt][0]:.1f},{pos[tgt][1]:.1f}) violates at={rdef['at']} ({tx:.1f},{ty:.1f}) tol={tol:g}mm"
                        )
        if "rot" in rdef:
            want_r = float(rdef["rot"]) % 360.0
            for tgt in macros.get(ra, [ra]):
                if (
                    tgt in rot_deg
                    and abs((rot_deg[tgt] - want_r + 180.0) % 360.0 - 180.0) > 1.0
                ):
                    errs.append(
                        f"{pcb_path.name}: {tgt} orientation {rot_deg[tgt]:g}deg != declared rot={want_r:g}deg"
                    )
        for bound_key, is_min in (("min_mm", True), ("max_mm", False)):
            bounds = rdef.get(bound_key)
            if not isinstance(bounds, dict):
                continue
            for rb, lim in bounds.items():
                if ra not in pos or rb not in pos:
                    errs.append(f"{pcb_path.name}: {ra}<->{rb} names unknown ref")
                    continue
                d = (
                    (pos[ra][0] - pos[rb][0]) ** 2 + (pos[ra][1] - pos[rb][1]) ** 2
                ) ** 0.5
                if is_min and d < float(lim) or (not is_min and d > float(lim)):
                    errs.append(
                        f"{pcb_path.name}: {ra}<->{rb} {d:.2f}mm violates {('>=' if is_min else '<=')} {float(lim):g}mm"
                    )
    for ra, rb, dkey, _ in extract_ordering_constraints(BOM_PATH, set(pos)):
        if dkey == "north_of" and pos[ra][1] >= pos[rb][1]:
            errs.append(
                f"{pcb_path.name}: {ra} ({pos[ra][1]:.1f}) not north_of {rb} ({pos[rb][1]:.1f})"
            )
        elif dkey == "south_of" and pos[ra][1] <= pos[rb][1]:
            errs.append(
                f"{pcb_path.name}: {ra} ({pos[ra][1]:.1f}) not south_of {rb} ({pos[rb][1]:.1f})"
            )
        elif dkey == "west_of" and pos[ra][0] >= pos[rb][0]:
            errs.append(
                f"{pcb_path.name}: {ra} ({pos[ra][0]:.1f}) not west_of {rb} ({pos[rb][0]:.1f})"
            )
        elif dkey == "east_of" and pos[ra][0] <= pos[rb][0]:
            errs.append(
                f"{pcb_path.name}: {ra} ({pos[ra][0]:.1f}) not east_of {rb} ({pos[rb][0]:.1f})"
            )
    return errs


def audit_ble_keepout_and_silkscreen(pcb_path: Path) -> list[str]:
    """Verifies design data keepout zones, 100% silkscreen designator coverage, and zero silk-to-pad/silk overlap."""
    from ssot import silkscreen_refs

    want_silk = silkscreen_refs(_DATA)
    if not pcb_path.exists():
        return [f"Missing input: {p}" for p in (pcb_path,) if not p.exists()]
    pcbnew, board = _load_board(pcb_path)
    errs: list[str] = []
    rules = _fp_view(BOM_PATH)["rules"]
    ko_refs = {r for r, d in rules.items() if isinstance(d.get("keepout"), dict)}
    rule_zones = [z for z in board.Zones() if z.GetIsRuleArea()]
    req_lyrs = (pcbnew.F_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu, pcbnew.B_Cu)
    for fp in board.GetFootprints():
        if fp.GetReference() in ko_refs:
            bpos = fp.GetPosition()
            if not any(
                all(z.GetLayerSet().Contains(l) for l in req_lyrs)
                and z.Outline().Distance(bpos) < pcbnew.FromMM(5.0)
                for z in rule_zones
            ):
                errs.append(
                    f"{pcb_path.name}: {fp.GetReference()} missing 4-layer keepout within 5.0mm"
                )
    pad_rects: list[tuple[float, float, float, float, int]] = []
    expected_refs: set[str] = set()
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        if ref and ref in want_silk:
            expected_refs.add(ref)
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            b = pad.GetBoundingBox()
            is_tht = pad.GetAttribute() in (
                pcbnew.PAD_ATTRIB_PTH,
                pcbnew.PAD_ATTRIB_NPTH,
            )
            lyr = (
                -1
                if is_tht
                else pcbnew.F_SilkS
                if fp.GetLayer() == pcbnew.F_Cu
                else pcbnew.B_SilkS
            )
            pad_rects.append(
                (
                    pcbnew.ToMM(b.GetLeft()),
                    pcbnew.ToMM(b.GetTop()),
                    pcbnew.ToMM(b.GetRight()),
                    pcbnew.ToMM(b.GetBottom()),
                    lyr,
                )
            )
    silk_rects: list[tuple[str, float, float, float, float, int]] = []
    for item in board.GetDrawings():
        if item.Type() == pcbnew.PCB_TEXT_T and item.GetLayer() in (
            pcbnew.F_SilkS,
            pcbnew.B_SilkS,
        ):
            tb = item.GetBoundingBox()
            tl, tt, tr, tb_y = (
                pcbnew.ToMM(tb.GetLeft()),
                pcbnew.ToMM(tb.GetTop()),
                pcbnew.ToMM(tb.GetRight()),
                pcbnew.ToMM(tb.GetBottom()),
            )
            slyr, lbl = (item.GetLayer(), item.GetText())
            if any(
                (
                    ply in (slyr, -1)
                    and (not (tr < pl or tl > pr or tb_y < pt or (tt > pb)))
                    for pl, pt, pr, pb, ply in pad_rects
                )
            ):
                errs.append(
                    f"{pcb_path.name}: silkscreen label {lbl!r} overlaps copper pad"
                )
            for olbl, ol, ot, or_, ob, olyr in silk_rects:
                if slyr == olyr and (
                    not (tr < ol or tl > or_ or tb_y < ot or (tt > ob))
                ):
                    errs.append(
                        f"{pcb_path.name}: silkscreen {lbl!r} overlaps {olbl!r}"
                    )
            silk_rects.append((lbl, tl, tt, tr, tb_y, slyr))
    missing_silk = sorted(expected_refs - {lbl for lbl, *_ in silk_rects})
    if missing_silk:
        errs.append(
            f"{pcb_path.name}: missing silkscreen designators for {missing_silk}"
        )
    return errs


def audit_pcb_extra_footprints(
    bom_rows: dict[str, dict[str, str]], pcb_path: Path
) -> list[str]:
    """Fails on PCB footprints that have no BOM row (mounting holes excepted)."""
    if not pcb_path.exists():
        return [f"Missing input: {pcb_path}"]
    _, board = _load_board(pcb_path)
    refs = {fp.GetReference() for fp in board.GetFootprints()}
    return [
        f"{pcb_path.name}: footprint {r} has no BOM row"
        for r in sorted(refs - set(bom_rows))
        if r and (not r in NO_PICKPLACE_REFS)
    ]


def audit_sides(
    bom_rows: dict[str, dict[str, str]], cpl_rows: dict[str, dict[str, str]]
) -> list[str]:
    """Fails when BOM Side disagrees with CPL Side, or a capacitor sits opposite its macro IC."""
    from ssot import resolve_ic_pins

    side = {r: (row.get("Side") or "").strip().lower() for r, row in bom_rows.items()}
    errs: list[str] = []
    for ref, row in sorted(cpl_rows.items()):
        got = (row.get("Side") or "").strip().lower()
        if side.get(ref) and side[ref] != got:
            errs.append(f"{ref}: BOM Side {side[ref]!r} but CPL Side {got!r}")
    ic_set = set(resolve_ic_pins(_DATA))
    macros = _fp_view(BOM_PATH)["macros"]
    macro_ic = {
        r: next((m for m in plist if m in ic_set), "")
        for plist in macros.values()
        for r in plist
    }
    for ref, row in sorted(bom_rows.items()):
        if not row.get("Footprint", "").startswith(("Capacitor_SMD:", "TestPoint:")):
            continue
        owner = macro_ic.get(ref, "")
        if owner and side.get(owner) and (side[ref] != side[owner]):
            errs.append(
                f"{ref} ({side[ref]}) is opposite its macro IC {owner} ({side[owner]}): via in the supply loop"
            )
    return errs


def main() -> None:
    if not GEN_DIR.exists():
        sys.exit(f"FAILED (directory not found: {GEN_DIR})")
    if PLACED_ONLY:
        placed = GEN_DIR / f"{BOARD_NAME}_placed.kicad_pcb"
        gate = audit_placement_rules(placed) + audit_ble_keepout_and_silkscreen(placed)
        if gate:
            sys.exit("PLACEMENT GATE FAILED:\n" + "\n".join(f"  - {e}" for e in gate))
        print(
            f"SUCCESS ({placed}): placement rules, keepouts and silkscreen verified.",
            flush=True,
        )
        return
    errors: list[str] = []
    warnings: list[str] = []
    for fname in REQUIRED_GERBERS:
        fpath = OUT_DIR / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            errors.append(f"Missing or empty fabrication file: {fpath}")
    if not BOM_PATH.exists() or not CPL_PATH.exists():
        sys.exit(f"FAILED (missing {BOM_PATH} or {CPL_PATH})")
    from ssot import bom_rows

    bom_rows = {r["Designator"]: r for r in bom_rows(BOM_PATH)}
    with CPL_PATH.open(encoding="utf-8") as fh:
        cpl_rows = {
            r["Ref"].strip(): r
            for r in csv.DictReader(fh)
            if (r.get("Ref") or "").strip()
            and (not r["Ref"].strip() in NO_PICKPLACE_REFS)
        }
    expected_cpl = {
        r
        for r, row in bom_rows.items()
        if not r in NO_PICKPLACE_REFS
        and (row.get("DNP") or "").strip().upper() != "DNP"
    }
    missing_in_cpl = sorted(expected_cpl - set(cpl_rows))
    extra_in_cpl = sorted(set(cpl_rows) - expected_cpl)
    if missing_in_cpl:
        errors.append(f"BOM parts missing from {CPL_PATH.name}: {missing_in_cpl}")
    if extra_in_cpl:
        errors.append(f"Extra parts in {CPL_PATH.name} not in BOM: {extra_in_cpl}")
    blank_passives: list[str] = []
    blank_actives: list[str] = []
    bad_lcsc: list[str] = []
    for ref, row in sorted(bom_rows.items()):
        if ref in NO_PICKPLACE_REFS or (row.get("DNP") or "").strip().upper() == "DNP":
            continue
        lcsc = (row.get("LCSC Part #") or "").strip()
        if not lcsc:
            if row["Footprint"].startswith(("Resistor_SMD:", "Capacitor_SMD:")):
                blank_passives.append(ref)
            else:
                blank_actives.append(f"{ref} ({row.get('Comment', '')})")
        elif not re.fullmatch("C\\d{4,}", lcsc):
            bad_lcsc.append(f"{ref} ({lcsc!r})")
        if "Side" in row:
            exp_side = (row.get("Side") or "").strip().lower()
            if exp_side not in ("top", "bottom"):
                errors.append(f"{BOM_PATH.name}: invalid Side={exp_side!r} for {ref}")
            elif ref in cpl_rows and cpl_rows[ref]["Side"].strip().lower() != exp_side:
                errors.append(
                    f"{CPL_PATH.name}: {ref} Side={cpl_rows[ref]['Side']!r} != BOM Side={exp_side!r}"
                )
    if bad_lcsc:
        errors.append(f"Malformed LCSC Part # entries in {BOM_PATH}: {bad_lcsc}")
    if blank_actives:
        errors.append(
            f"{len(blank_actives)} active/specialty part(s) have blank LCSC # (verify in JLCPCB BOM matcher): {blank_actives}"
        )
    if blank_passives:
        errors.append(
            f"{len(blank_passives)} R/C passive(s) have blank LCSC # (auto-matched to JLCPCB Basic parts on upload)"
        )
    out_of_bounds: list[str] = []
    bx0, by0, bw, bh = _board_box()
    for ref, row in sorted(cpl_rows.items()):
        x, y = (float(row["PosX"]), abs(float(row["PosY"])))
        if not (bx0 <= x <= bx0 + bw and by0 <= y <= by0 + bh):
            out_of_bounds.append(f"{ref}@({x:.2f}, {y:.2f})")
    if out_of_bounds:
        errors.append(
            f"Components outside {bw:g}x{bh:g}mm board outline: {out_of_bounds}"
        )
    if DRC_PATH.exists():
        from collections import Counter

        drc_txt = DRC_PATH.read_text(encoding="utf-8")
        if "** Found 0 unconnected pads **" not in drc_txt:
            errors.append(f"{DRC_PATH} does not confirm 0 unconnected pads")
        if "min hole 0.3000 mm" in drc_txt:
            errors.append(
                f"{DRC_PATH}: KiCad fell back to 0.30mm default hole rule (check .kicad_pro/.kicad_dru)"
            )
        err_codes = Counter(re.findall("^\\[([a-z0-9_]+)\\]:", drc_txt, re.MULTILINE))
        err_lines = [
            ln
            for ln in drc_txt.splitlines()
            if any(k in ln for k in ("; error", "; warning"))
        ]
        if err_lines:
            errors.append(
                f"{DRC_PATH} has {len(err_lines)} error(s): {dict(err_codes)}"
            )
        if "** Ignored checks **" in drc_txt:
            errors.append(f"{DRC_PATH} has ignored DRC checks")
        if "** Found 0 Footprint errors **" not in drc_txt:
            errors.append(f"{DRC_PATH} does not confirm 0 footprint errors")
    else:
        errors.append(f"Missing DRC report: {DRC_PATH}")
    erc_path = GEN_DIR / "erc_report.rpt"
    if erc_path.exists():
        erc_txt = erc_path.read_text(encoding="utf-8")
        if "** Found 0 errors **" not in erc_txt:
            errors.append(f"{erc_path} does not report 0 ERC errors")
        if "** Ignored checks:" in erc_txt:
            errors.append(f"{erc_path} still has ignored ERC checks")
    else:
        errors.append(f"Missing ERC report: {erc_path}")
    errors.extend(audit_ble_keepout_and_silkscreen(PCB_PATH))
    errors.extend(audit_pcb_geometry(PCB_PATH))
    errors.extend(audit_trace_lengths(PCB_PATH))
    errors.extend(audit_excellon_drill(OUT_DIR / f"{BOARD_NAME}.drl"))
    errors.extend(audit_edge_cuts(OUT_DIR / f"{BOARD_NAME}-Edge_Cuts.gm1"))
    errors.extend(audit_cpl_format(CPL_PATH))
    errors.extend(audit_bom_pcb_footprints(bom_rows, PCB_PATH))
    errors.extend(audit_pcb_extra_footprints(bom_rows, PCB_PATH))
    errors.extend(audit_placement_rules(PCB_PATH))
    errors.extend(audit_sides(bom_rows, cpl_rows))
    errors.extend(audit_digital_in_rf_zone(PCB_PATH, CPL_PATH))
    errors.extend(audit_tracks_off_planes(PCB_PATH))
    errors.extend(audit_copper_parse_sanity(PCB_PATH))
    print(
        f"Target: {GEN_DIR} | BOM: {len(bom_rows)} | CPL: {len(cpl_rows)} | Gerbers: {len(REQUIRED_GERBERS)}",
        flush=True,
    )
    if warnings:
        print("WARNINGS:", flush=True)
        for w in warnings:
            print(f"  - {w}", flush=True)
    if errors:
        print("FAILED:", flush=True)
        for e in errors:
            print(f"  - {e}", flush=True)
        sys.exit(1)
    print(
        f"SUCCESS ({GEN_DIR}): All Gerbers, drill, BOM, CPL, and DRC checks passed.",
        flush=True,
    )


if __name__ == "__main__":
    main()
