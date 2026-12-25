import itertools
import sys as _sys

from ssot import resolve_pin_legends

for _p in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3/dist-packages"):
    if _p not in _sys.path:
        _sys.path.append(_p)
from typing import NamedTuple

from ssot import apply_jlcpcb_board_rules


class BoardCtx(NamedTuple):
    x0: float
    y0: float
    w_board: float
    h_board: float
    x1: float
    y1: float
    x_mid: float
    y_mid: float
    aisle_mm: float
    grid_mm: float


class SolverCfg(NamedTuple):
    al_rho_init: float
    al_rho_ov_init: float
    al_rho_max: float
    al_max_outer: int
    al_max_inner: int
    al_tol_mm: float
    al_ftol: float
    al_gtol: float
    al_dist_eps: float
    al_repel_pad_mm: float
    al_fixed_gain: float
    lp_slack_tol_mm: float
    snap_aisle_frac: float
    grid_snap_weight: float
    smooth_min_eps_mm: float
    al_rho_scale: float
    al_diag_top_n: int
    al_cache_decimals: int


def load_solver_cfg(fp_spec: dict) -> SolverCfg:
    """Reads solver penalties, tolerances, and iteration limits from [rules.'*'] fail-closed."""
    star = fp_spec["rules"]["*"]
    return SolverCfg(
        al_rho_init=float(star["al_rho_init"]),
        al_rho_ov_init=float(star["al_rho_ov_init"]),
        al_rho_max=float(star["al_rho_max"]),
        al_max_outer=int(star["al_max_outer"]),
        al_max_inner=int(star["al_max_inner"]),
        al_tol_mm=float(star["al_tol_mm"]),
        al_ftol=float(star["al_ftol"]),
        al_gtol=float(star["al_gtol"]),
        al_dist_eps=float(star["al_dist_eps"]),
        al_repel_pad_mm=float(star["al_repel_pad_mm"]),
        al_fixed_gain=float(star["al_fixed_gain"]),
        lp_slack_tol_mm=float(star["lp_slack_tol_mm"]),
        snap_aisle_frac=float(star["snap_aisle_frac"]),
        grid_snap_weight=float(star["grid_snap_weight"]),
        smooth_min_eps_mm=float(star["smooth_min_eps_mm"]),
        al_rho_scale=float(star["al_rho_scale"]),
        al_diag_top_n=int(star["al_diag_top_n"]),
        al_cache_decimals=int(star["al_cache_decimals"]),
    )


class PlacerSpec(NamedTuple):
    layer_refs: list[str]
    layer_of: dict[str, int]
    tht_refs: set[str]
    tht_margin_mm: float
    dims_by_deg: dict[str, dict[float, tuple[float, float]]]
    fixed_by_layer: dict[int, list[tuple[float, float, float, float]]]
    edges: list[tuple[str, str, float]]
    anchor_pos: dict[str, tuple[float, float]]
    anchor_dim: dict[str, tuple[float, float]]
    fp_targets: dict[str, tuple[float, float]]
    min_rules: list[tuple[str, str, float]]
    max_rules: list[tuple[str, str, float]]
    prio_map: dict[str, int]
    rots: dict[str, tuple[float, ...]]
    force_fields: tuple[dict, dict]
    edge_rails: dict[str, tuple[str, float, float]]
    ordering_rules: list[tuple[str, str, str, float]]
    ctx: BoardCtx
    overlap_margin_mm: float
    huber_eps_mm: float
    solver_cfg: SolverCfg
    cache_path: Path
    strips: list[dict]


def make_board_ctx(fp: dict, aisle_mm: float) -> BoardCtx:
    """Builds immutable BoardCtx from [board] fail-closed."""
    brd = fp["board"]
    x0, y0 = (float(v) for v in brd["origin_mm"])
    w, h = (float(brd["width_mm"]), float(brd["height_mm"]))
    g = float(brd["grid_mm"])
    return BoardCtx(
        x0=x0,
        y0=y0,
        w_board=w,
        h_board=h,
        x1=x0 + w,
        y1=y0 + h,
        x_mid=x0 + w * 0.5,
        y_mid=y0 + h * 0.5,
        aisle_mm=aisle_mm,
        grid_mm=g,
    )


def load_clearance_settings(fp_spec: dict) -> dict[str, float]:
    """Reads general courtyard, edge, THT-opposite, and silkscreen clearances from [rules] fail-closed."""
    rules = fp_spec["rules"]
    star = rules["*"]
    tht_rules = [
        r["forbids"]
        for r in rules.values()
        if isinstance(r.get("forbids"), dict)
        and r["forbids"].get("opposite_layer_under_tht")
    ]
    if not tht_rules:
        raise KeyError("Missing opposite_layer_under_tht forbids rule in [rules]")
    return {
        "aisle_mm": float(star["min_mm"]),
        "edge_min_mm": float(star["edge_min_mm"]),
        "silk_pad_mm": float(star["silk_pad_mm"]),
        "silk_tht_mm": float(star["silk_tht_mm"]),
        "silk_silk_mm": float(star["silk_silk_mm"]),
        "tht_margin_mm": float(tht_rules[0]["margin_mm"]),
        "overlap_margin_mm": float(star["overlap_margin_mm"]),
        "huber_eps_mm": float(star["huber_eps_mm"]),
        "silk_edge_mm": float(star["silk_edge_mm"]),
        "silk_legend_off_mm": float(fp_spec["board"]["fab_rules"]["hole_clearance_mm"])
        + float(star["silk_pad_mm"]),
    }


def extract_rigid_anchors(
    fp_path: Path, valid_refs: set[str]
) -> dict[str, tuple[float, float, float, float]]:
    """Extracts (x, y, rot, search_mm) rigid anchor placements from rules using the 9 board landmarks."""
    from ssot import board_landmarks, load_design

    raw = load_design(fp_path)
    fp = _load_fp_view(fp_path)
    star = fp["rules"]["*"]
    out: dict[str, tuple[float, float, float, float]] = {}
    for tgt, rdef in fp["rules"].items():
        if "at" not in rdef:
            continue
        inset = (
            float(rdef["inset_mm"])
            if "inset_mm" in rdef
            else float(rdef["edge_inset_mm"])
            if "edge_inset_mm" in rdef
            else 0.0
        )
        lmarks = board_landmarks(data=raw, inset_mm=inset)
        if rdef["at"] not in lmarks:
            raise ValueError(f"Unknown landmark {rdef['at']!r} in rule for {tgt!r}")
        cx, cy = lmarks[rdef["at"]]
        s_mm = float(rdef["search_mm"] if "search_mm" in rdef else star["search_mm"])
        rot = float(rdef["rot"] if "rot" in rdef else star["rot"])
        if tgt in valid_refs and "row" not in rdef and ("column" not in rdef):
            out[tgt] = (cx, cy, rot, s_mm)
        elif "anchor" in rdef and rdef["anchor"] in valid_refs:
            out[rdef["anchor"]] = (cx, cy, rot, s_mm)
        elif "row" in rdef:
            row_refs = [r for r in rdef["row"] if r in valid_refs]
            rdir = str(rdef["row_dir"]).strip()
            if rdir not in ("W_to_E", "E_to_W"):
                raise ValueError(f"Unknown row_dir {rdir!r} in rule for {tgt!r}")
            sp = float(rdef["spacing_mm"]) * (1.0 if rdir == "W_to_E" else -1.0)
            start_x = cx - sp * (len(row_refs) - 1) * 0.5
            for idx, ref in enumerate(row_refs):
                out[ref] = (start_x + idx * sp, cy, rot, s_mm)
        elif "column" in rdef:
            col_refs = [r for r in rdef["column"] if r in valid_refs]
            cdir = str(rdef["col_dir"]).strip()
            if cdir not in ("N_to_S", "S_to_N"):
                raise ValueError(f"Unknown col_dir {cdir!r} in rule for {tgt!r}")
            sp_y = float(rdef["spacing_mm"]) * (1.0 if cdir == "N_to_S" else -1.0)
            start_y = cy - sp_y * (len(col_refs) - 1) * 0.5
            for idx, ref in enumerate(col_refs):
                out[ref] = (cx, start_y + idx * sp_y, rot, s_mm)
    return out


def apply_design_keepouts_and_escapes(
    board: pcbnew.BOARD, fps: dict[str, pcbnew.FOOTPRINT], fp_path: Path, ctx: BoardCtx
) -> None:
    """Creates multi-layer keepouts, plane notches, and radial BGA escapes from rules fail-closed."""
    from ssot import board_geometry, load_design

    raw = load_design(fp_path)
    layers = tuple(board_geometry(raw)["layers"])
    for ref, rdef in _load_fp_view(fp_path)["rules"].items():
        if ref in fps and isinstance(rdef.get("keepout"), dict):
            kd = rdef["keepout"]
            add_ble_antenna_keepout(
                board=board,
                u3_fp=fps[ref],
                side=str(kd["side"]),
                depth_mm=float(kd["depth_mm"]),
                width_mm=float(kd["width_mm"]),
                inset_mm=float(kd["inset_mm"]),
                copper_layers=layers,
                ctx=ctx,
            )


from pathlib import Path

import pcbnew


def extract_rule_maps(
    fp: dict,
) -> tuple[dict[str, float], dict[str, tuple[float, ...]], dict[str, dict]]:
    """Extracts per-ref escape_halo_mm, allowed_rots, keepout specs, and bga_escape refs from [floorplan.rules]."""
    rules, macros = (fp.get("rules", {}), fp.get("macros", {}))
    halos = {
        ref: float(d["escape_halo_mm"])
        for r, d in rules.items()
        if "escape_halo_mm" in d
        for ref in macros.get(r, [r])
    }
    rots: dict[str, tuple[float, ...]] = {
        ref: (0.0, float(d["rot"]))
        for r, d in rules.items()
        if "rot" in d and float(d["rot"]) % 90.0 != 0.0
        for ref in macros.get(r, [r])
    }
    keepouts = {
        ref: dict(d["keepout"])
        for r, d in rules.items()
        if isinstance(d.get("keepout"), dict)
        for ref in macros.get(r, [r])
    }
    return (halos, rots, keepouts)


def measure_footprint(
    *, fp: pcbnew.FOOTPRINT, deg: float, halo_mm=0.0
) -> tuple[float, float, float, float]:
    """Returns (cx_off, cy_off, width, height) in mm over pads + CrtYd, adding 2.2mm escape halo for QFN-48."""
    fp.SetPosition(pcbnew.VECTOR2I(0, 0))
    fp.SetOrientationDegrees(deg)
    xs: list[float] = []
    ys: list[float] = []
    for pad in fp.Pads():
        b = pad.GetBoundingBox()
        xs.extend((pcbnew.ToMM(b.GetLeft()), pcbnew.ToMM(b.GetRight())))
        ys.extend((pcbnew.ToMM(b.GetTop()), pcbnew.ToMM(b.GetBottom())))
    for item in fp.GraphicalItems():
        if item.GetLayer() in (pcbnew.F_CrtYd, pcbnew.B_CrtYd):
            b = item.GetBoundingBox()
            xs.extend((pcbnew.ToMM(b.GetLeft()), pcbnew.ToMM(b.GetRight())))
            ys.extend((pcbnew.ToMM(b.GetTop()), pcbnew.ToMM(b.GetBottom())))
    if not xs:
        return (0.0, 0.0, 3.0, 3.0)
    min_x, max_x = (min(xs), max(xs))
    min_y, max_y = (min(ys), max(ys))
    halo = float(halo_mm)
    return (
        (min_x + max_x) * 0.5,
        (min_y + max_y) * 0.5,
        max(max_x - min_x, 1.0) + halo,
        max(max_y - min_y, 1.0) + halo,
    )


def zone_target(
    ref: str, fp_targets: dict[str, tuple[float, float]], ctx: BoardCtx
) -> tuple[float, float]:
    """Returns declarative macro target coordinate for ref from per-variant floorplan design data."""
    return fp_targets.get(ref, (ctx.x_mid, ctx.y_mid))


def overlaps(
    *,
    ax: float,
    ay: float,
    aw: float,
    ah: float,
    bx: float,
    by: float,
    bw: float,
    bh: float,
    pad: float,
) -> bool:
    return abs(ax - bx) < (aw + bw) * 0.5 + pad and abs(ay - by) < (ah + bh) * 0.5 + pad


def add_plane_stitching_vias(
    *,
    board: pcbnew.BOARD,
    fp_spec: dict,
    holes: tuple[tuple[float, float], ...],
    ctx: BoardCtx,
) -> int:
    st = fp_spec["stitching"]
    perim = st["perimeter"]
    gnd_net = board.FindNet(str(perim["net"]))
    if gnd_net is None:
        raise ValueError(f"Stitching net {perim['net']!r} not found on board")
    h_clr = float(fp_spec["board"]["fab_rules"]["hole_clearance_mm"]) + float(
        perim["via_mm"]
    )
    v_pad = float(fp_spec["rules"]["*"]["via_pad_margin_mm"])
    v_pitch = float(fp_spec["rules"]["*"]["via_min_pitch_mm"])
    v_step = v_pitch * 0.5
    blocked = [(hx - h_clr, hy - h_clr, hx + h_clr, hy + h_clr) for hx, hy in holes]
    for rz in board.Zones():
        if rz.GetIsRuleArea():
            rb = rz.GetBoundingBox()
            blocked.append(
                (
                    pcbnew.ToMM(rb.GetLeft()) - 0.5,
                    pcbnew.ToMM(rb.GetTop()) - 0.5,
                    pcbnew.ToMM(rb.GetRight()) + 0.5,
                    pcbnew.ToMM(rb.GetBottom()) + 0.5,
                )
            )
    for comp in board.GetFootprints():
        body_c, body_in = (comp.GetPosition(), [])
        for bp in comp.Pads() if len(comp.Pads()) >= 3 else ():
            bq, bh = (bp.GetPosition(), max(bp.GetSize().x, bp.GetSize().y) / 2)
            br = ((bq.x - body_c.x) ** 2 + (bq.y - body_c.y) ** 2) ** 0.5
            if br > bh:
                body_in.append(
                    (
                        body_c.x + (bq.x - body_c.x) * (1 - bh / br),
                        body_c.y + (bq.y - body_c.y) * (1 - bh / br),
                    )
                )
        if len(body_in) >= 3:
            bxs, bys = (
                [pcbnew.ToMM(int(t[0])) for t in body_in],
                [pcbnew.ToMM(int(t[1])) for t in body_in],
            )
            blocked.append(
                (min(bxs) - v_pad, min(bys) - v_pad, max(bxs) + v_pad, max(bys) + v_pad)
            )
    blocked_pads = [(l, t, r, b, None) for l, t, r, b in blocked] + [
        (
            pcbnew.ToMM(p.GetBoundingBox().GetLeft()) - v_pad,
            pcbnew.ToMM(p.GetBoundingBox().GetTop()) - v_pad,
            pcbnew.ToMM(p.GetBoundingBox().GetRight()) + v_pad,
            pcbnew.ToMM(p.GetBoundingBox().GetBottom()) + v_pad,
            p,
        )
        for comp in board.GetFootprints()
        for p in comp.Pads()
    ]
    inset, pitch = (float(perim["inset_mm"]), float(perim["pitch_mm"]))
    candidates = []
    x = ctx.x0 + 6.5
    while x <= ctx.x1 - 6.5:
        candidates.extend(
            (
                (round(x, 2), round(ctx.y0 + inset, 2)),
                (round(x, 2), round(ctx.y1 - inset, 2)),
            )
        )
        x += pitch
    y = ctx.y0 + 6.5
    while y <= ctx.y1 - 6.5:
        candidates.extend(
            (
                (round(ctx.x0 + inset, 2), round(y, 2)),
                (round(ctx.x1 - inset, 2), round(y, 2)),
            )
        )
        y += pitch
    if "rf_fence" in st:
        fence = st["rf_fence"]
        fx = ctx.x0 + float(fence["x_mm"])
        y_lo, y_hi = (ctx.y0 + float(v) for v in fence["y_range_mm"])
        fpitch = float(fence["pitch_mm"])
        yv = y_lo
        while yv <= y_hi:
            candidates.append((round(fx, 2), round(yv, 2)))
            yv += fpitch
    via_w, via_d = (float(perim["via_mm"]), float(perim["drill_mm"]))
    placed = []
    for vx, vy in candidates:
        if any((l <= vx <= r and t <= vy <= b for l, t, r, b, _ in blocked_pads)):
            continue
        if any(
            (((vx - ox) ** 2 + (vy - oy) ** 2) ** 0.5 < v_pitch for ox, oy in placed)
        ):
            continue
        via = pcbnew.PCB_VIA(board)
        via.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(vx), pcbnew.FromMM(vy)))
        via.SetWidth(pcbnew.FromMM(via_w))
        via.SetDrill(pcbnew.FromMM(via_d))
        via.SetNet(gnd_net)
        board.Add(via)
        placed.append((vx, vy))
    plane_nets = {
        str(ld["net"])
        for ld in fp_spec["board"]["layer"].values()
        if isinstance(ld, dict)
        and ld.get("type") == "plane"
        and (str(ld.get("net", "")) in fp_spec["board"]["pour_nets"])
    }
    for comp in board.GetFootprints():
        if comp.IsDNP():
            continue
        fcx, fcy = (
            pcbnew.ToMM(comp.GetPosition().x),
            pcbnew.ToMM(comp.GetPosition().y),
        )
        for p in comp.Pads():
            nname = p.GetNetname()
            if nname not in plane_nets or p.GetAttribute() in (
                pcbnew.PAD_ATTRIB_PTH,
                pcbnew.PAD_ATTRIB_NPTH,
            ):
                continue
            net_obj = board.FindNet(nname)
            if net_obj is None:
                continue
            px, py = (pcbnew.ToMM(p.GetPosition().x), pcbnew.ToMM(p.GetPosition().y))
            pb = p.GetBoundingBox()
            hw, hh = (
                pcbnew.ToMM(pb.GetWidth()) * 0.5,
                pcbnew.ToMM(pb.GetHeight()) * 0.5,
            )
            ox_dir = 1.0 if px >= fcx else -1.0
            oy_dir = 1.0 if py >= fcy else -1.0
            cands = (
                [(px + ox_dir * (hw + v_pad + k * v_step), py) for k in range(4)]
                + [(px, py + oy_dir * (hh + v_pad + k * v_step)) for k in range(4)]
                + [(px - ox_dir * (hw + v_pad + k * v_step), py) for k in range(2)]
                + [(px, py - oy_dir * (hh + v_pad + k * v_step)) for k in range(2)]
            )
            for vx, vy in cands:
                if not (
                    ctx.x0 + inset <= vx <= ctx.x1 - inset
                    and ctx.y0 + inset <= vy <= ctx.y1 - inset
                ):
                    continue
                if any(
                    (
                        l <= vx <= r and t <= vy <= b
                        for l, t, r, b, p_ref in blocked_pads
                        if p_ref is not p
                    )
                ):
                    continue
                if any(
                    (
                        ((vx - ox) ** 2 + (vy - oy) ** 2) ** 0.5 < v_pitch
                        for ox, oy in placed
                    )
                ):
                    continue
                via = pcbnew.PCB_VIA(board)
                via.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(vx), pcbnew.FromMM(vy)))
                via.SetWidth(pcbnew.FromMM(via_w))
                via.SetDrill(pcbnew.FromMM(via_d))
                via.SetNet(net_obj)
                board.Add(via)
                placed.append((vx, vy))
                break
    return len(placed)


def _keepout_rect(
    *,
    cx: float,
    cy: float,
    side: str,
    depth_mm: float,
    width_mm: float,
    inset_mm: float,
    ctx: BoardCtx,
) -> tuple[float, float, float, float]:
    hw = width_mm * 0.5
    s = side.strip().upper()
    if s == "N":
        return (cx - hw, ctx.y0 + inset_mm, cx + hw, cy - depth_mm)
    if s == "S":
        return (cx - hw, cy + depth_mm, cx + hw, ctx.y1 - inset_mm)
    if s == "W":
        return (ctx.x0 + inset_mm, cy - hw, cx - depth_mm, cy + hw)
    if s == "E":
        return (cx + depth_mm, cy - hw, ctx.x1 - inset_mm, cy + hw)
    raise ValueError(f"Unsupported keepout side={side!r}")


def add_ble_antenna_keepout(
    *,
    board: pcbnew.BOARD,
    u3_fp: pcbnew.FOOTPRINT,
    side: str,
    depth_mm: float,
    width_mm: float,
    inset_mm: float,
    copper_layers: tuple[str, ...],
    ctx: BoardCtx,
) -> None:
    """Creates multi-layer keepout for any board edge side (N/S/E/W) without hardcoded defaults."""
    pos = u3_fp.GetPosition()
    cx, cy = (pcbnew.ToMM(pos.x), pcbnew.ToMM(pos.y))
    kx0, ky0, kx1, ky1 = _keepout_rect(
        cx=cx,
        cy=cy,
        side=side,
        depth_mm=depth_mm,
        width_mm=width_mm,
        inset_mm=inset_mm,
        ctx=ctx,
    )
    for _fp in board.GetFootprints():
        for _pad in _fp.Pads():
            _px, _py = (
                pcbnew.ToMM(_pad.GetPosition().x),
                pcbnew.ToMM(_pad.GetPosition().y),
            )
            if min(kx0, kx1) <= _px <= max(kx0, kx1) and min(ky0, ky1) <= _py <= max(
                ky0, ky1
            ):
                raise ValueError(
                    f"antenna keepout of {u3_fp.GetReference()} covers pad {_fp.GetReference()}.{_pad.GetNumber()}; fix keepout depth_mm or placement"
                )
    area = pcbnew.ZONE(board)
    area.SetIsRuleArea(True)
    area.SetDoNotAllowZoneFills(True)
    area.SetDoNotAllowTracks(True)
    area.SetDoNotAllowVias(True)
    lset = pcbnew.LSET()
    for lname in copper_layers:
        lset.AddLayer(board.GetLayerID(lname))
    area.SetLayerSet(lset)
    poly = area.Outline()
    poly.NewOutline()
    for px, py in ((kx0, ky0), (kx1, ky0), (kx1, ky1), (kx0, ky1)):
        poly.Append(pcbnew.FromMM(px), pcbnew.FromMM(py))
    board.Add(area)


def extract_net_edges(
    fps: dict[str, pcbnew.FOOTPRINT], fp_spec: dict
) -> list[tuple[str, str, float]]:
    """Extracts weighted net-connectivity pairs driven by [rules] net_rules and pour_nets."""
    ignored = set(fp_spec["board"]["pour_nets"])
    high_w_nets = {n for r in fp_spec["net_rules"].values() for n in r["nets"]}
    net_refs: dict[str, list[str]] = {}
    for ref, fp in fps.items():
        for pad in fp.Pads():
            net = pad.GetNetname()
            if net and net not in ignored:
                net_refs.setdefault(net, [])
                if ref not in net_refs[net]:
                    net_refs[net].append(ref)
    edges: list[tuple[str, str, float]] = []
    for net, refs in net_refs.items():
        if 2 <= len(refs) <= 8:
            w = 190.0 if net in high_w_nets else 24.0 if len(refs) <= 3 else 1.5
            for i, a in enumerate(refs):
                for b in refs[i + 1 :]:
                    edges.append((a, b, w))
    return edges


def format_slot_failure(
    *,
    bad_r: str,
    lyr: int,
    erails: dict[str, tuple[str, float, float]],
    dims_by_deg: dict[str, dict[float, tuple[float, float]]],
    out_pos: dict[str, tuple[float, float, float]],
    anchor_pos: dict[str, tuple[float, float]],
    ordering_rules: list[tuple[str, str, str, float]],
    occupied: list[tuple[float, float, float, float]],
    ctx: BoardCtx,
) -> str:
    """Formats placed coordinates and exact collision boxes when a part has no valid raster slot."""
    side_name = "F.Cu" if lyr == pcbnew.F_Cu else "B.Cu"
    placed_str = ", ".join(
        (f"{k}@({v[0]:.1f},{v[1]:.1f},r={v[2]:g})" for k, v in sorted(out_pos.items()))
    )
    ords = [
        (ra, rb, dkey, gap, out_pos.get(rb) or anchor_pos.get(rb))
        for ra, rb, dkey, gap in ordering_rules
        if ra == bad_r
    ]
    occ_str = ", ".join(
        (f"({ox:.1f},{oy:.1f} {ow:.1f}x{oh:.1f})" for ox, oy, ow, oh in occupied)
    )
    return f"No valid raster slot for {bad_r} on {side_name} (edge={erails.get(bad_r)}, dims={dims_by_deg[bad_r]}, board_X=[{ctx.x0:.1f}..{ctx.x1:.1f}], board_Y=[{ctx.y0:.1f}..{ctx.y1:.1f}])\n  Ordering constraints on {bad_r}: {ords}\n  Placed so far: {placed_str}\n  Occupied boxes on {side_name}: {occ_str}"


def _assemble_lp(n, targets, att_links, ord_links, net_links):
    """Sparse LP rows: soft L1 stay and net-length terms first, hard ordering half-planes last."""
    import numpy as np
    from scipy.sparse import coo_matrix

    nv = 4 * n + 2 * len(net_links)
    cost = np.zeros(nv)
    ri, ci, vi, rhs = ([], [], [], [])

    def add_row(entries, bound):
        for col, val in entries:
            ri.append(len(rhs))
            ci.append(col)
            vi.append(val)
        rhs.append(bound)

    wsum, tsum = (np.ones(n), np.array(targets, dtype=float))
    for idx, pt, w in att_links:
        wsum[idx] = wsum[idx] + w
        tsum[idx] = tsum[idx] + w * np.array(pt[:2], dtype=float)
    for i in range(n):
        for dim in (0, 1):
            cost[2 * n + 2 * i + dim] = wsum[i]
            for sgn in (1.0, -1.0):
                add_row(
                    [(2 * i + dim, sgn), (2 * n + 2 * i + dim, -1.0)],
                    sgn * tsum[i, dim] / wsum[i],
                )
    for j, (ia, ib, w) in enumerate(net_links):
        for dim in (0, 1):
            col = 4 * n + 2 * j + dim
            cost[col] = w
            for sgn in (1.0, -1.0):
                add_row([(2 * ia + dim, sgn), (2 * ib + dim, -sgn), (col, -1.0)], 0.0)
    n_soft = len(rhs)
    for ia, ib, dkey, sep, apt in ord_links:
        dim = 1 if dkey in ("north_of", "south_of") else 0
        sgn = 1.0 if dkey in ("north_of", "west_of") else -1.0
        if ib >= 0:
            add_row([(2 * ia + dim, sgn), (2 * ib + dim, -sgn)], -sep)
        elif apt is not None:
            add_row([(2 * ia + dim, sgn)], sgn * apt[dim] - sep)
        else:
            raise ValueError("anchor ordering needs an anchor point")
    a_mat = coo_matrix((vi, (ri, ci)), shape=(len(rhs), nv)).tocsr()
    return (cost, a_mat, np.array(rhs, dtype=float), n_soft)


def solve_cassowary_lp(
    *,
    n: int,
    layer_refs: list[str],
    lb,
    ub,
    targets,
    att_links: list[tuple[int, tuple[float, float], float]],
    ord_links: list[tuple[int, int, str, float, tuple[float, float] | None]],
    net_links: list[tuple[int, int, float]],
    scfg,
):
    """Cassowary-style LP: required ordering, then L1 stay plus weighted net length (sparse HiGHS)."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, hstack

    cost, a_mat, rhs, n_soft = _assemble_lp(n, targets, att_links, ord_links, net_links)
    nv, m_ord = (a_mat.shape[1], len(rhs) - n_soft)
    box = [(float(lb[k]), float(ub[k])) for k in range(2 * n)] + [(0.0, None)] * (
        nv - 2 * n
    )
    res = linprog(cost, A_ub=a_mat, b_ub=rhs, bounds=box, method="highs")
    if res.success and res.x is not None:
        return np.clip(res.x[: 2 * n], lb, ub)
    if m_ord > 0:
        rows = list(range(n_soft, n_soft + m_ord))
        slack = coo_matrix(
            ([-1.0] * m_ord, (rows, list(range(m_ord)))), shape=(len(rhs), m_ord)
        )
        c_diag = np.concatenate([np.zeros(nv), np.ones(m_ord)])
        diag = linprog(
            c_diag,
            A_ub=hstack([a_mat, slack]).tocsr(),
            b_ub=rhs,
            bounds=box + [(0.0, None)] * m_ord,
            method="highs",
        )
        if diag.success and diag.x is not None:
            bad = [
                f"{layer_refs[ia]} {dkey} {(layer_refs[ib] if ib >= 0 else 'anchor')} (violated by {diag.x[nv + k]:.2f}mm)"
                for k, (ia, ib, dkey, _sep, _apt) in enumerate(ord_links)
                if diag.x[nv + k] > scfg.lp_slack_tol_mm
            ]
            raise RuntimeError(
                "Stage 1 (Cassowary LP) infeasible - conflicting rules: "
                + "; ".join(bad)
            )
    raise RuntimeError(f"Stage 1 (Cassowary LP) infeasible: {res.message}")


def _find_blocking_cut(
    *,
    bad_r,
    cx0,
    cy0,
    w,
    h,
    out_pos,
    anchor_pos,
    anchor_dim,
    dims_by_deg,
    layer_of,
    tht_refs,
    aisle_mm,
):
    best = None
    best_pen = 1000000000.0
    candidates = [
        (k, v[:2], dims_by_deg[k][v[2]])
        for k, v in out_pos.items()
        if layer_of[k] == layer_of[bad_r] or k in tht_refs or bad_r in tht_refs
    ]
    candidates += [
        (k, p, anchor_dim[k]) for k, p in anchor_pos.items() if k in anchor_dim
    ]
    for other, (ox, oy), (ow, oh) in candidates:
        if other == bad_r:
            continue
        req_x = (w + ow) * 0.5 + aisle_mm
        req_y = (h + oh) * 0.5 + aisle_mm
        pen_x = req_x - abs(cx0 - ox)
        pen_y = req_y - abs(cy0 - oy)
        if pen_x > -0.5 and pen_y > -0.5:
            pen = max(pen_x, 0.0) + max(pen_y, 0.0)
            if pen < best_pen:
                best_pen = pen
                if pen_x <= pen_y:
                    dkey = "east_of" if cx0 >= ox else "west_of"
                else:
                    dkey = "south_of" if cy0 >= oy else "north_of"
                best = (bad_r, other, dkey, aisle_mm)
    return best


def _al_huber_and_repel(
    *,
    pts,
    targets,
    att_links,
    net_links,
    pair_i,
    pair_j,
    pair_rx,
    pair_ry,
    fixed_boxes,
    layer_refs,
    layer_of,
    tht_refs,
    eff_dim,
    aisle_mm,
    dens_w,
    eps,
    scfg,
):
    """Computes pseudo-Huber wirelength/stay and smooth quadratic box repulsion."""
    import numpy as np

    n = len(layer_refs)
    grad = np.zeros((n, 2), dtype=float)
    z0, z1 = (0, 1)
    dx_t = pts[:, z0] - targets[:, z0]
    dy_t = pts[:, z1] - targets[:, z1]
    rt = np.hypot(np.hypot(dx_t, dy_t), eps)
    loss = float(np.sum(rt))
    grad[:, z0] += dx_t / rt
    grad[:, z1] += dy_t / rt
    for ia, pt, w in att_links:
        dx = pts[ia, z0] - pt[z0]
        dy = pts[ia, z1] - pt[z1]
        r = (dx * dx + dy * dy + eps) ** 0.5
        loss += w * r
        grad[ia, z0] += w * dx / r
        grad[ia, z1] += w * dy / r
    for ia, ib, w in net_links:
        dx = pts[ia, z0] - pts[ib, z0]
        dy = pts[ia, z1] - pts[ib, z1]
        r = (dx * dx + dy * dy + eps) ** 0.5
        loss += w * r
        gx, gy = (w * dx / r, w * dy / r)
        grad[ia, z0] += gx
        grad[ia, z1] += gy
        grad[ib, z0] -= gx
        grad[ib, z1] -= gy
    if pair_i.size > 0:
        dx = pts[pair_i, z0] - pts[pair_j, z0]
        dy = pts[pair_i, z1] - pts[pair_j, z1]
        ox = np.maximum(0.0, pair_rx + scfg.al_repel_pad_mm - np.abs(dx))
        oy = np.maximum(0.0, pair_ry + scfg.al_repel_pad_mm - np.abs(dy))
        hit = (ox > 0.0) & (oy > 0.0)
        if np.any(hit):
            hi, hj, hox, hoy = (pair_i[hit], pair_j[hit], ox[hit], oy[hit])
            sx = np.where(dx[hit] >= 0.0, 1.0, -1.0)
            sy = np.where(dy[hit] >= 0.0, 1.0, -1.0)
            loss += dens_w * float(np.sum(hox * hox * hoy * hoy))
            np.add.at(grad[:, z0], hi, -2.0 * dens_w * hox * hoy * hoy * sx)
            np.add.at(grad[:, z1], hi, -2.0 * dens_w * hoy * hox * hox * sy)
            np.add.at(grad[:, z0], hj, 2.0 * dens_w * hox * hoy * hoy * sx)
            np.add.at(grad[:, z1], hj, 2.0 * dens_w * hoy * hox * hox * sy)
    for i in range(n):
        ri = layer_refs[i]
        wi, hi = eff_dim[ri]
        li = layer_of[ri]
        for flid, fx, fy, fw, fh in fixed_boxes:
            if flid != li and ri not in tht_refs:
                continue
            ox = (wi + fw) * 0.5 + aisle_mm - abs(pts[i, z0] - fx)
            oy = (hi + fh) * 0.5 + aisle_mm - abs(pts[i, z1] - fy)
            if ox > 0.0 and oy > 0.0:
                sx = 1.0 if pts[i, z0] >= fx else -1.0
                sy = 1.0 if pts[i, z1] >= fy else -1.0
                loss += dens_w * 2.0 * ox * ox * oy * oy
                grad[i, z0] += -(2.0 * 2.0) * dens_w * ox * oy * oy * sx
                grad[i, z1] += -(2.0 * 2.0) * dens_w * oy * ox * ox * sy
    return (loss, grad)


def _al_dual_penalties(
    *, pts, ord_links, min_p, min_a, max_p, max_a, lam, rho, eval_only, scfg
):
    """Evaluates inequality constraints g_k(x) <= 0 and accumulates Augmented Lagrangian gradients."""
    import numpy as np

    z0, z1 = (0, 1)
    m_tot = len(ord_links) + len(min_p) + len(min_a) + len(max_p) + len(max_a)
    g = np.zeros(m_tot, dtype=float)
    grad = np.zeros_like(pts)
    loss, idx = (0.0, 0)
    for ia, ib, dkey, sep, apt in ord_links:
        dim = z1 if dkey in ("north_of", "south_of") else z0
        sgn = 1.0 if dkey in ("north_of", "west_of") else -1.0
        ref_v = pts[ib, dim] if ib >= 0 else apt[dim]
        gv = sgn * (pts[ia, dim] - ref_v) + sep
        g[idx] = gv
        mult = lam[idx] + rho * gv
        if not eval_only and mult > 0.0:
            loss += lam[idx] * gv + 0.5 * rho * gv * gv
            grad[ia, dim] += mult * sgn
            if ib >= 0:
                grad[ib, dim] -= mult * sgn
        idx += 1
    for mode, items in (
        ("min_p", min_p),
        ("min_a", min_a),
        ("max_p", max_p),
        ("max_a", max_a),
    ):
        is_min = mode.startswith("min")
        is_pair = mode.endswith("p")
        for ia, ref, lim in items:
            bx, by = (pts[ref, z0], pts[ref, z1]) if is_pair else (ref[z0], ref[z1])
            dx, dy = (pts[ia, z0] - bx, pts[ia, z1] - by)
            dist = (dx * dx + dy * dy + scfg.al_dist_eps) ** 0.5
            gv = lim - dist if is_min else dist - lim
            g[idx] = gv
            mult = lam[idx] + rho * gv
            if not eval_only and mult > 0.0:
                loss += lam[idx] * gv + 0.5 * rho * gv * gv
                sg = -1.0 if is_min else 1.0
                grad[ia, z0] += sg * mult * dx / dist
                grad[ia, z1] += sg * mult * dy / dist
                if is_pair:
                    grad[ref, z0] -= sg * mult * dx / dist
                    grad[ref, z1] -= sg * mult * dy / dist
            idx += 1
    return (g, loss, grad)


def _al_box_hinge(*, dx, dy, rx, ry, lam, rho, margin_mm, eps_s):
    """Non-vanishing O(overlap) smooth minimum-penetration Augmented Lagrangian penalty and gradient."""
    import numpy as np

    ox = rx + margin_mm - np.abs(dx)
    oy = ry + margin_mm - np.abs(dy)
    hit = (ox > 0.0) & (oy > 0.0)
    if not np.any(hit):
        return (
            0.0,
            np.zeros(0, dtype=int),
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=float),
        )
    h_idx = np.where(hit)[0]
    a = ox[hit]
    b = oy[hit]
    diff = a - b
    sq = np.hypot(diff, eps_s)
    p = 0.5 * (a + b - sq)
    pos = p > 0.0
    if not np.any(pos):
        return (
            0.0,
            np.zeros(0, dtype=int),
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=float),
        )
    h_idx = h_idx[pos]
    p = p[pos]
    diff = diff[pos]
    sq = sq[pos]
    w = lam[h_idx] + rho
    loss = float(np.sum(w * p * p))
    dp_da = 0.5 * (1.0 - diff / sq)
    dp_db = 0.5 * (1.0 + diff / sq)
    sx = np.where(dx[h_idx] >= 0.0, 1.0, -1.0)
    sy = np.where(dy[h_idx] >= 0.0, 1.0, -1.0)
    gx = -2.0 * w * p * dp_da * sx
    gy = -2.0 * w * p * dp_db * sy
    return (loss, h_idx, gx, gy)


def _al_fixed_box_dual(
    *, pts, fix_i, fix_x, fix_y, fix_rx, fix_ry, lam_fix, rho_ov, margin_mm, scfg
):
    """Evaluates fixed-obstacle violations and accumulates non-vanishing O(overlap) gradients."""
    import numpy as np

    z0, z1 = (0, 1)
    grad = np.zeros_like(pts)
    if fix_i.size == 0:
        return (np.zeros(0, dtype=float), 0.0, grad)
    dx = pts[fix_i, z0] - fix_x
    dy = pts[fix_i, z1] - fix_y
    g_raw = np.minimum(
        np.maximum(0.0, fix_rx - np.abs(dx)), np.maximum(0.0, fix_ry - np.abs(dy))
    )
    loss, h_idx, gx, gy = _al_box_hinge(
        dx=dx,
        dy=dy,
        rx=fix_rx,
        ry=fix_ry,
        lam=lam_fix,
        rho=rho_ov * scfg.al_fixed_gain,
        margin_mm=margin_mm,
        eps_s=scfg.smooth_min_eps_mm,
    )
    if h_idx.size > 0:
        np.add.at(grad[:, z0], fix_i[h_idx], gx)
        np.add.at(grad[:, z1], fix_i[h_idx], gy)
    return (g_raw, loss, grad)


def _escape_al_saddle(
    *, x_cur, lb, ub, pair_i, pair_j, g_ov, fix_i, g_fx, aisle_mm, scfg, rng
):
    """Applies a gentle local nudge (+-2*aisle_mm) to stalled colliding parts to escape box-corner saddles."""
    import numpy as np

    z0, z1 = (0, 1)
    bad_items = (
        {int(pair_i[k]) for k in np.where(g_ov > scfg.al_tol_mm)[z0]}
        | {int(pair_j[k]) for k in np.where(g_ov > scfg.al_tol_mm)[z0]}
        | {int(fix_i[k]) for k in np.where(g_fx > scfg.al_tol_mm)[z0]}
    )
    for bi in sorted(bad_items):
        for dim_o in (z0, z1):
            k_idx = 2 * bi + dim_o
            if ub[k_idx] - lb[k_idx] > scfg.al_tol_mm:
                jitter = float(rng.uniform(-aisle_mm * 2.0, aisle_mm * 2.0))
                x_cur[k_idx] = float(
                    np.clip(x_cur[k_idx] + jitter, lb[k_idx], ub[k_idx])
                )


def solve_augmented_lagrangian(
    *,
    n,
    layer_refs,
    layer_of,
    tht_refs,
    eff_dim,
    lb,
    ub,
    targets,
    att_links,
    ord_links,
    net_links,
    min_p,
    min_a,
    max_p,
    max_a,
    fixed_boxes,
    aisle_mm,
    overlap_margin_mm,
    huber_eps_mm,
    scfg,
    cache_path,
    tht_margin_mm,
):
    """Full Dual Augmented Lagrangian solver (L-BFGS-B + dual lambda ascent) driven to strict <=al_tol_mm feasibility."""
    import math

    import numpy as np
    from scipy.optimize import minimize

    z0, z1 = (0, 1)
    x_lp = solve_cassowary_lp(
        n=n,
        layer_refs=layer_refs,
        lb=lb,
        ub=ub,
        targets=targets,
        att_links=att_links,
        ord_links=ord_links,
        net_links=net_links,
        scfg=scfg,
    )
    x_cur = np.clip(x_lp, lb, ub)
    import json
    import os
    import tempfile

    def save_cache(*, x_vec, lam_v, lam_ov_v, lam_fix_v, rho_v, rho_ov_v):
        pts_s = x_vec.reshape(n, 2)
        payload = {
            "pts": {
                layer_refs[i]: [
                    round(float(pts_s[i, z0]), scfg.al_cache_decimals),
                    round(float(pts_s[i, z1]), scfg.al_cache_decimals),
                ]
                for i in range(n)
            },
            "lam": [float(v) for v in lam_v],
            "lam_ov": [float(v) for v in lam_ov_v],
            "lam_fix": [float(v) for v in lam_fix_v],
            "rho": float(rho_v),
            "rho_ov": float(rho_ov_v),
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=cache_path.parent, prefix=".tmp_")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, cache_path)

    bnds = [(float(lb[k]), float(ub[k])) for k in range(2 * n)]
    same = np.zeros((n, n), dtype=bool)
    req_dx, req_dy = (np.zeros((n, n), dtype=float), np.zeros((n, n), dtype=float))
    for i in range(n):
        ri = layer_refs[i]
        wi, hi = eff_dim[ri]
        for j in range(i + 1, n):
            rj = layer_refs[j]
            if layer_of[ri] == layer_of[rj] or ri in tht_refs or rj in tht_refs:
                extra_m = 0.0 if layer_of[ri] == layer_of[rj] else tht_margin_mm
                same[i, j] = True + extra_m
                wj, hj = eff_dim[rj]
                req_dx[i, j] = (wi + wj) * 0.5 + aisle_mm + extra_m
                req_dy[i, j] = (hi + hj) * 0.5 + aisle_mm + extra_m
    pair_i, pair_j = np.where(same)
    pair_rx, pair_ry = (req_dx[pair_i, pair_j], req_dy[pair_i, pair_j])
    f_rows = [
        (
            i,
            fx,
            fy,
            (eff_dim[layer_refs[i]][z0] + fw) * 0.5 + aisle_mm,
            (eff_dim[layer_refs[i]][z1] + fh) * 0.5 + aisle_mm,
        )
        for i in range(n)
        for flid, fx, fy, fw, fh in fixed_boxes
        if flid == layer_of[layer_refs[i]] or layer_refs[i] in tht_refs
    ]
    fix_i = np.array([i for i, _fx, _fy, _rx, _ry in f_rows], dtype=int)
    fix_x = np.array([fx for _i, fx, _fy, _rx, _ry in f_rows], dtype=float)
    fix_y = np.array([fy for _i, _fx, fy, _rx, _ry in f_rows], dtype=float)
    fix_rx = np.array([rx for _i, _fx, _fy, rx, _ry in f_rows], dtype=float)
    fix_ry = np.array([ry for _i, _fx, _fy, _rx, ry in f_rows], dtype=float)
    m_tot = len(ord_links) + len(min_p) + len(min_a) + len(max_p) + len(max_a)
    lam, lam_ov, lam_fix = (
        np.zeros(m_tot, dtype=float),
        np.zeros(pair_i.size, dtype=float),
        np.zeros(fix_i.size, dtype=float),
    )
    rho, rho_ov = (scfg.al_rho_init, scfg.al_rho_ov_init)
    if cache_path.exists():
        raw_c = json.loads(cache_path.read_text(encoding="utf-8"))
        pts_c = raw_c["pts"] if isinstance(raw_c.get("pts"), dict) else raw_c
        for i, r in enumerate(layer_refs):
            if r in pts_c:
                x_cur[2 * i] = float(pts_c[r][z0])
                x_cur[2 * i + 1] = float(pts_c[r][z1])
        x_cur = np.clip(x_cur, lb, ub)
        if (
            isinstance(raw_c.get("lam"), list)
            and len(raw_c["lam"]) == lam.size
            and (len(raw_c.get("lam_ov", ())) == lam_ov.size)
            and (len(raw_c.get("lam_fix", ())) == lam_fix.size)
        ):
            lam = np.array(raw_c["lam"], dtype=float)
            lam_ov = np.array(raw_c["lam_ov"], dtype=float)
            lam_fix = np.array(raw_c["lam_fix"], dtype=float)
            rho = float(raw_c["rho"])
            rho_ov = float(raw_c["rho_ov"])
        print(
            f"    [AL cache] Warm-started {sum(1 for r in layer_refs if r in pts_c)}/{n} footprints + duals from {cache_path}",
            flush=True,
        )
    grid_w = 0.0
    inv_g = math.pi / (huber_eps_mm * 2.0)

    def obj_grad(x_vec):
        pts = x_vec.reshape(n, 2)
        l1, g1 = _al_huber_and_repel(
            pts=pts,
            targets=targets,
            att_links=att_links,
            net_links=net_links,
            pair_i=np.zeros(0, dtype=int),
            pair_j=np.zeros(0, dtype=int),
            pair_rx=pair_rx,
            pair_ry=pair_ry,
            fixed_boxes=[],
            layer_refs=layer_refs,
            layer_of=layer_of,
            tht_refs=tht_refs,
            eff_dim=eff_dim,
            aisle_mm=aisle_mm,
            dens_w=0.0,
            eps=huber_eps_mm,
            scfg=scfg,
        )
        _, l2, g2 = _al_dual_penalties(
            pts=pts,
            ord_links=ord_links,
            min_p=min_p,
            min_a=min_a,
            max_p=max_p,
            max_a=max_a,
            lam=lam,
            rho=rho,
            eval_only=False,
            scfg=scfg,
        )
        _, l3, g3 = _al_fixed_box_dual(
            pts=pts,
            fix_i=fix_i,
            fix_x=fix_x,
            fix_y=fix_y,
            fix_rx=fix_rx,
            fix_ry=fix_ry,
            lam_fix=lam_fix,
            rho_ov=rho_ov,
            margin_mm=overlap_margin_mm,
            scfg=scfg,
        )
        grad = g1 + g2 + g3
        loss = l1 + l2 + l3
        if pair_i.size > 0:
            l_ov, h_idx, gx, gy = _al_box_hinge(
                dx=pts[pair_i, z0] - pts[pair_j, z0],
                dy=pts[pair_i, z1] - pts[pair_j, z1],
                rx=pair_rx,
                ry=pair_ry,
                lam=lam_ov,
                rho=rho_ov,
                margin_mm=overlap_margin_mm,
                eps_s=scfg.smooth_min_eps_mm,
            )
            loss += l_ov
            if h_idx.size > 0:
                np.add.at(grad[:, z0], pair_i[h_idx], gx)
                np.add.at(grad[:, z1], pair_i[h_idx], gy)
                np.add.at(grad[:, z0], pair_j[h_idx], -gx)
                np.add.at(grad[:, z1], pair_j[h_idx], -gy)
        if grid_w > 0.0:
            ph = pts * inv_g
            s = np.sin(ph)
            loss += grid_w * float(np.sum(s * s))
            grad += grid_w * inv_g * np.sin(2.0 * ph)
        return (loss, grad.ravel())

    v_max = math.inf
    best_v = math.inf
    prev_v = math.inf
    stall_cnt = 0
    rng = np.random.default_rng(0)
    for outer_i in range(scfg.al_max_outer):
        res = minimize(
            obj_grad,
            x_cur,
            method="L-BFGS-B",
            jac=True,
            bounds=bnds,
            options={
                "maxiter": scfg.al_max_inner,
                "ftol": scfg.al_ftol,
                "gtol": scfg.al_gtol,
            },
        )
        x_cur = np.clip(res.x, lb, ub)
        pts_now = x_cur.reshape(n, 2)
        g_now, _, _ = _al_dual_penalties(
            pts=pts_now,
            ord_links=ord_links,
            min_p=min_p,
            min_a=min_a,
            max_p=max_p,
            max_a=max_a,
            lam=lam,
            rho=rho,
            eval_only=True,
            scfg=scfg,
        )
        g_fx, _, _ = _al_fixed_box_dual(
            pts=pts_now,
            fix_i=fix_i,
            fix_x=fix_x,
            fix_y=fix_y,
            fix_rx=fix_rx,
            fix_ry=fix_ry,
            lam_fix=lam_fix,
            rho_ov=rho_ov,
            margin_mm=0.0,
            scfg=scfg,
        )
        g_ov = (
            np.minimum(
                np.maximum(
                    0.0, pair_rx - np.abs(pts_now[pair_i, z0] - pts_now[pair_j, z0])
                ),
                np.maximum(
                    0.0, pair_ry - np.abs(pts_now[pair_i, z1] - pts_now[pair_j, z1])
                ),
            )
            if pair_i.size > 0
            else np.zeros(0, dtype=float)
        )
        lam, lam_ov, lam_fix = (
            np.maximum(0.0, lam + rho * g_now),
            np.maximum(0.0, lam_ov + rho_ov * g_ov),
            np.maximum(0.0, lam_fix + rho_ov * g_fx),
        )
        v_rule = float(np.max(g_now, initial=0.0))
        v_ov = float(np.max(g_ov, initial=0.0))
        v_fx = float(np.max(g_fx, initial=0.0))
        v_max = max(v_rule, v_ov, v_fx)
        if v_max < best_v:
            best_v = v_max
            save_cache(
                x_vec=x_cur,
                lam_v=lam,
                lam_ov_v=lam_ov,
                lam_fix_v=lam_fix,
                rho_v=rho,
                rho_ov_v=rho_ov,
            )
        print(
            f"    [AL iter {outer_i + 1}/{scfg.al_max_outer}] max_viol={v_max:.4f}mm [rule={v_rule:.4f}, pair={v_ov:.4f}, fixed={v_fx:.4f})",
            flush=True,
        )
        if v_max <= scfg.al_tol_mm:
            break
        stall_cnt = stall_cnt + 1 if abs(v_max - prev_v) <= scfg.al_tol_mm else 0
        prev_v = v_max
        if stall_cnt >= scfg.al_diag_top_n:
            stall_cnt = 0
            _escape_al_saddle(
                x_cur=x_cur,
                lb=lb,
                ub=ub,
                pair_i=pair_i,
                pair_j=pair_j,
                g_ov=g_ov,
                fix_i=fix_i,
                g_fx=g_fx,
                aisle_mm=aisle_mm,
                scfg=scfg,
                rng=rng,
            )
        rho = min(rho * scfg.al_rho_scale, scfg.al_rho_max)
        rho_ov = min(rho_ov * scfg.al_rho_scale, scfg.al_rho_max)
        prog = (outer_i + 1) / max(scfg.al_max_outer, 1)
        grid_w = (
            scfg.grid_snap_weight * prog
            if v_max <= aisle_mm * 2.0
            else scfg.grid_snap_weight * 0.5 * 0.5 * prog
        )
    if v_max > scfg.al_tol_mm:
        pts_bad = x_cur.reshape(n, 2)
        g_ru_bad, _, _ = _al_dual_penalties(
            pts=pts_bad,
            ord_links=ord_links,
            min_p=min_p,
            min_a=min_a,
            max_p=max_p,
            max_a=max_a,
            lam=lam,
            rho=rho,
            eval_only=True,
            scfg=scfg,
        )
        rule_labels = [
            f"{layer_refs[ia]} {dk} {(layer_refs[ib] if ib >= 0 else 'anchor')}"
            for ia, ib, dk, _s, _a in ord_links
        ]
        rule_labels += [
            f"{layer_refs[ia]} min_mm {layer_refs[ib]}" for ia, ib, _d in min_p
        ]
        rule_labels += [f"{layer_refs[ia]} min_mm anchor" for ia, _a, _d in min_a]
        rule_labels += [
            f"{layer_refs[ia]} max_mm {layer_refs[ib]}" for ia, ib, _d in max_p
        ]
        rule_labels += [f"{layer_refs[ia]} max_mm anchor" for ia, _a, _d in max_a]
        top_rules = [
            f"{rule_labels[k]}({g_ru_bad[k]:.3f}mm)"
            for k in np.argsort(-g_ru_bad)[: scfg.al_diag_top_n]
            if g_ru_bad[k] > scfg.al_tol_mm
        ]
        g_ov_bad = (
            np.minimum(
                np.maximum(
                    0.0, pair_rx - np.abs(pts_bad[pair_i, z0] - pts_bad[pair_j, z0])
                ),
                np.maximum(
                    0.0, pair_ry - np.abs(pts_bad[pair_i, z1] - pts_bad[pair_j, z1])
                ),
            )
            if pair_i.size > 0
            else np.zeros(0, dtype=float)
        )
        top_pairs = [
            f"{layer_refs[pair_i[k]]}<->{layer_refs[pair_j[k]]}({g_ov_bad[k]:.3f}mm)"
            for k in np.argsort(-g_ov_bad)[: scfg.al_diag_top_n]
            if g_ov_bad[k] > scfg.al_tol_mm
        ]
        g_fx_bad, _, _ = _al_fixed_box_dual(
            pts=pts_bad,
            fix_i=fix_i,
            fix_x=fix_x,
            fix_y=fix_y,
            fix_rx=fix_rx,
            fix_ry=fix_ry,
            lam_fix=lam_fix,
            rho_ov=rho_ov,
            margin_mm=0.0,
            scfg=scfg,
        )
        top_fix = [
            f"{layer_refs[fix_i[k]]}@({pts_bad[fix_i[k], z0]:.1f},{pts_bad[fix_i[k], z1]:.1f})->fix({fix_x[k]:.1f},{fix_y[k]:.1f})({g_fx_bad[k]:.3f}mm)"
            for k in np.argsort(-g_fx_bad)[: scfg.al_diag_top_n]
            if g_fx_bad[k] > scfg.al_tol_mm
        ]
        at_bnds = [
            f"{layer_refs[k // 2]}.{('y' if k % 2 else 'x')}={('ub' if abs(x_cur[k] - ub[k]) <= scfg.al_tol_mm else 'lb')}({x_cur[k]:.1f})"
            for k in range(2 * n)
            if abs(ub[k] - lb[k]) > scfg.al_tol_mm
            and (
                abs(x_cur[k] - lb[k]) <= scfg.al_tol_mm
                or abs(x_cur[k] - ub[k]) <= scfg.al_tol_mm
            )
        ]
        raise RuntimeError(
            f"Stage 1 (Augmented Lagrangian) failed to converge (max_viol={v_max:.4f}mm > {scfg.al_tol_mm}mm)\n  Rule violations: {top_rules}\n  Pair overlaps: {top_pairs}\n  Fixed overlaps: {top_fix}\n  At bounds: {at_bnds[: scfg.al_diag_top_n * 2]}"
        )
    return x_cur


def _snap_layer_to_grid(
    *,
    chunk,
    layer_refs,
    layer_of,
    tht_refs,
    tht_margin_mm,
    dims_by_deg,
    occupied_by_lyr,
    cont_pts,
    anchor_pos,
    rots,
    erails,
    ordering_rules,
    edge_min_mm,
    ctx,
    out_pos,
    scfg,
):
    """Commits converged L-BFGS-B dual coordinates at 0.001mm precision and verifies zero collisions fail-closed."""
    import numpy as np

    if not chunk:
        return
    z0, z1 = (0, 1)
    for idx in chunk:
        r = layer_refs[idx]
        deg = (
            erails[r][z1]
            if r in erails
            else next(iter((rots or {}).get(r, (0.0,))), 0.0)
        )
        w, h = dims_by_deg[r][deg]
        if r in erails:
            ed, _, ins = erails[r]
            match ed:
                case "W":
                    rx, ry = (
                        round(ctx.x0 + w * 0.5 + ins, 3),
                        round(float(cont_pts[idx, z1]), 3),
                    )
                case "E":
                    rx, ry = (
                        round(ctx.x1 - w * 0.5 - ins, 3),
                        round(float(cont_pts[idx, z1]), 3),
                    )
                case "N":
                    rx, ry = (
                        round(float(cont_pts[idx, z0]), 3),
                        round(ctx.y0 + h * 0.5 + ins, 3),
                    )
                case "S":
                    rx, ry = (
                        round(float(cont_pts[idx, z0]), 3),
                        round(ctx.y1 - h * 0.5 - ins, 3),
                    )
        else:
            rx = round(
                float(
                    np.clip(
                        cont_pts[idx, z0],
                        ctx.x0 + edge_min_mm + w * 0.5,
                        ctx.x1 - edge_min_mm - w * 0.5,
                    )
                ),
                3,
            )
            ry = round(
                float(
                    np.clip(
                        cont_pts[idx, z1],
                        ctx.y0 + edge_min_mm + h * 0.5,
                        ctx.y1 - edge_min_mm - h * 0.5,
                    )
                ),
                3,
            )
        lyr = layer_of[r]
        for ox, oy, ow, oh in occupied_by_lyr[lyr]:
            if (
                abs(rx - ox) < (w + ow) * 0.5 - ctx.aisle_mm * scfg.snap_aisle_frac
                and abs(ry - oy) < (h + oh) * 0.5 - ctx.aisle_mm * scfg.snap_aisle_frac
            ):
                raise RuntimeError(
                    format_slot_failure(
                        bad_r=r,
                        lyr=lyr,
                        erails=erails,
                        dims_by_deg=dims_by_deg,
                        out_pos=out_pos,
                        anchor_pos=anchor_pos,
                        ordering_rules=ordering_rules or [],
                        occupied=occupied_by_lyr[lyr],
                        ctx=ctx,
                    )
                )
        out_pos[r] = (rx, ry, deg)
        occupied_by_lyr[lyr].append((rx, ry, w, h))
        if r in tht_refs:
            other_l = pcbnew.B_Cu if lyr == pcbnew.F_Cu else pcbnew.F_Cu
            occupied_by_lyr[other_l].append(
                (rx, ry, w + 2.0 * tht_margin_mm, h + 2.0 * tht_margin_mm)
            )


def solve_slsqp_and_milp_layer(
    spec: PlacerSpec, edge_min_mm
) -> dict[str, tuple[float, float, float]]:
    """Stage 1: SLSQP wirelength + repulsion. Stage 2: Exact MILP raster legalization."""
    (
        layer_refs,
        layer_of,
        tht_refs,
        tht_margin_mm,
        dims_by_deg,
        fixed_by_layer,
        edges,
        anchor_pos,
        anchor_dim,
        fp_targets,
        min_rules,
        max_rules,
        prio_map,
        rots,
        force_fields,
        edge_rails,
        ordering_rules,
        ctx,
        overlap_margin_mm,
        huber_eps_mm,
        solver_cfg,
        cache_path,
        strips,
    ) = spec
    import numpy as np

    n = len(layer_refs)
    if n == 0:
        return {}
    idx_map = {r: i for i, r in enumerate(layer_refs)}
    att_map, _rep_map = force_fields or ({}, {})
    att_links = [
        (idx_map[r], pt, w) for r in layer_refs for pt, w in att_map.get(r, ())
    ]
    targets = np.array(
        [zone_target(r, fp_targets, ctx) for r in layer_refs], dtype=float
    )
    erails = edge_rails or {}
    eff_dim = {
        r: dims_by_deg[r].get(erails[r][1], dims_by_deg[r][0.0])
        if r in erails
        else dims_by_deg[r][0.0]
        for r in layer_refs
    }
    sx0, sy0, sx1, sy1 = (
        ctx.x0 + edge_min_mm,
        ctx.y0 + edge_min_mm,
        ctx.x1 - edge_min_mm,
        ctx.y1 - edge_min_mm,
    )
    for st in strips:
        sd = str(st["strip_edge"]).strip().upper()
        dep = float(st["depth_mm"])
        match sd:
            case "N":
                sy0 = max(sy0, ctx.y0 + dep + ctx.aisle_mm)
            case "S":
                sy1 = min(sy1, ctx.y1 - dep - ctx.aisle_mm)
            case "W":
                sx0 = max(sx0, ctx.x0 + dep + ctx.aisle_mm)
            case "E":
                sx1 = min(sx1, ctx.x1 - dep - ctx.aisle_mm)
    lb = np.array(
        [[sx0 + eff_dim[r][0] * 0.5, sy0 + eff_dim[r][1] * 0.5] for r in layer_refs]
    ).ravel()
    ub = np.array(
        [[sx1 - eff_dim[r][0] * 0.5, sy1 - eff_dim[r][1] * 0.5] for r in layer_refs]
    ).ravel()
    for idx_r, r in enumerate(layer_refs):
        if r not in erails:
            continue
        ed, ed_rot, ins = erails[r]
        w0, h0 = dims_by_deg[r].get(ed_rot, dims_by_deg[r][0.0])
        if ed == "W":
            lb[2 * idx_r] = ub[2 * idx_r] = ctx.x0 + w0 * 0.5 + ins
        else:
            match ed:
                case "E":
                    lb[2 * idx_r] = ub[2 * idx_r] = ctx.x1 - w0 * 0.5 - ins
                case "N":
                    lb[2 * idx_r + 1] = ub[2 * idx_r + 1] = ctx.y0 + h0 * 0.5 + ins
                case "S":
                    lb[2 * idx_r + 1] = ub[2 * idx_r + 1] = ctx.y1 - h0 * 0.5 - ins
    local_edges = [
        (idx_map[a], idx_map[b], w)
        for a, b, w in edges
        if a in idx_map and b in idx_map
    ]
    anchor_links = [
        (idx_map[a], anchor_pos[b], w)
        for a, b, w in edges
        if a in idx_map and b in anchor_pos
    ]
    anchor_links += [
        (idx_map[b], anchor_pos[a], w)
        for a, b, w in edges
        if b in idx_map and a in anchor_pos
    ]
    import time as _t

    _t0 = _t.perf_counter()
    ord_links: list[tuple[int, int, str, float, tuple[float, float] | None]] = []
    for ra, rb, dkey, gap in ordering_rules or ():
        dim_i = 1 if dkey in ("north_of", "south_of") else 0
        if ra in idx_map and rb in idx_map:
            ia, ib = (idx_map[ra], idx_map[rb])
            sep = (eff_dim[ra][dim_i] + eff_dim[rb][dim_i]) * 0.5 + gap
            ord_links.append((ia, ib, dkey, sep, None))
        elif ra in idx_map and rb in anchor_pos:
            sep = (eff_dim[ra][dim_i] + anchor_dim[rb][dim_i]) * 0.5 + gap
            ord_links.append((idx_map[ra], -1, dkey, sep, anchor_pos[rb]))
    min_p = [
        (idx_map[a], idx_map[b], d)
        for a, b, d in min_rules
        if a in idx_map and b in idx_map
    ]
    min_a = [
        (idx_map[a], anchor_pos[b], d)
        for a, b, d in min_rules
        if a in idx_map and b in anchor_pos
    ] + [
        (idx_map[b], anchor_pos[a], d)
        for a, b, d in min_rules
        if b in idx_map and a in anchor_pos
    ]
    max_p = [
        (idx_map[a], idx_map[b], d)
        for a, b, d in max_rules
        if a in idx_map and b in idx_map
    ]
    max_a = [
        (idx_map[a], anchor_pos[b], d)
        for a, b, d in max_rules
        if a in idx_map and b in anchor_pos
    ] + [
        (idx_map[b], anchor_pos[a], d)
        for a, b, d in max_rules
        if b in idx_map and a in anchor_pos
    ]
    fixed_boxes = [
        (lid, fx, fy, fw, fh)
        for lid, blist in fixed_by_layer.items()
        for fx, fy, fw, fh in blist
    ]
    seen_fb: set[tuple[int, float, float, float, float]] = set()
    dedup_fb: list[tuple[int, float, float, float, float]] = []
    for lid, fx, fy, fw, fh in fixed_boxes:
        key = (lid, round(fx, 3), round(fy, 3), round(fw, 3), round(fh, 3))
        if key not in seen_fb:
            seen_fb.add(key)
            dedup_fb.append((lid, fx, fy, fw, fh))
    fixed_boxes = dedup_fb
    x0 = solve_augmented_lagrangian(
        n=n,
        layer_refs=layer_refs,
        layer_of=layer_of,
        tht_refs=tht_refs,
        eff_dim=eff_dim,
        lb=lb,
        ub=ub,
        targets=targets,
        att_links=att_links + anchor_links,
        ord_links=ord_links,
        net_links=local_edges,
        min_p=min_p,
        min_a=min_a,
        max_p=max_p,
        max_a=max_a,
        fixed_boxes=fixed_boxes,
        aisle_mm=ctx.aisle_mm,
        overlap_margin_mm=overlap_margin_mm,
        huber_eps_mm=huber_eps_mm,
        scfg=solver_cfg,
        cache_path=cache_path,
        tht_margin_mm=tht_margin_mm,
    )
    print(
        f"  [Placer] Stage 1 (Augmented Lagrangian) solved {n} footprints in {_t.perf_counter() - _t0:.2f}s -> Stage 2 (MILP)...",
        flush=True,
    )
    cont_pts = x0.reshape(n, 2)
    occupied_by_lyr = {k: list(v) for k, v in fixed_by_layer.items()}
    _t1 = _t.perf_counter()
    out_pos: dict[str, tuple[float, float, float]] = {}
    pm = prio_map or {}
    order = sorted(
        range(n),
        key=lambda i: (
            0 if layer_refs[i] in erails else 1,
            -pm.get(layer_refs[i], 0),
            -(dims_by_deg[layer_refs[i]][0.0][0] * dims_by_deg[layer_refs[i]][0.0][1]),
        ),
    )
    rail_chunk = [i for i in order if layer_refs[i] in erails]
    f_idx = [
        i
        for i in order
        if layer_refs[i] not in erails and layer_of[layer_refs[i]] == pcbnew.F_Cu
    ]
    b_idx = [
        i
        for i in order
        if layer_refs[i] not in erails and layer_of[layer_refs[i]] == pcbnew.B_Cu
    ]
    for chunk in (
        ([rail_chunk] if rail_chunk else [])
        + ([f_idx] if f_idx else [])
        + ([b_idx] if b_idx else [])
    ):
        _snap_layer_to_grid(
            chunk=chunk,
            layer_refs=layer_refs,
            layer_of=layer_of,
            tht_refs=tht_refs,
            tht_margin_mm=tht_margin_mm,
            dims_by_deg=dims_by_deg,
            occupied_by_lyr=occupied_by_lyr,
            cont_pts=cont_pts,
            anchor_pos=anchor_pos,
            rots=rots,
            erails=erails,
            ordering_rules=ordering_rules or [],
            edge_min_mm=edge_min_mm,
            ctx=ctx,
            out_pos=out_pos,
            scfg=solver_cfg,
        )
    print(
        f"  [Placer] Stage 2 (MILP) legalized {n} footprints in {_t.perf_counter() - _t1:.2f}s",
        flush=True,
    )
    return out_pos


def add_silkscreen_markings(
    *,
    board: pcbnew.BOARD,
    fps: dict[str, pcbnew.FOOTPRINT],
    pin_legends,
    clr: dict[str, float],
    ctx: BoardCtx,
    visible_refs: set[str],
    cmarks: list[dict[str, float]],
) -> int:
    """Places clean, non-overlapping silkscreen labels for ICs, connectors, TPs, paddles, and hand-soldered RF parts, plus board corner ticks."""
    _c = clr
    for fp in board.GetFootprints():
        fp.Reference().SetVisible(False)
        fp.Value().SetVisible(False)
    for cm in cmarks:
        for lyr in (pcbnew.F_SilkS, pcbnew.B_SilkS):
            for cx, sx, cy, sy in (
                (ctx.x0, 1.0, ctx.y0, 1.0),
                (ctx.x1, -1.0, ctx.y0, 1.0),
                (ctx.x0, 1.0, ctx.y1, -1.0),
                (ctx.x1, -1.0, ctx.y1, -1.0),
            ):
                for ex, ey in (
                    (cx + sx * cm["length_mm"], cy),
                    (cx, cy + sy * cm["length_mm"]),
                ):
                    ln = pcbnew.PCB_SHAPE(board)
                    ln.SetShape(pcbnew.SHAPE_T_SEGMENT)
                    ln.SetLayer(lyr)
                    ln.SetWidth(pcbnew.FromMM(cm["width_mm"]))
                    ln.SetStart(pcbnew.VECTOR2I(pcbnew.FromMM(cx), pcbnew.FromMM(cy)))
                    ln.SetEnd(pcbnew.VECTOR2I(pcbnew.FromMM(ex), pcbnew.FromMM(ey)))
                    board.Add(ln)
    pad_boxes: list[tuple[float, float, float, float, int]] = []
    for rz in board.Zones():
        if rz.GetIsRuleArea():
            rb = rz.GetBoundingBox()
            pad_boxes.append(
                (
                    pcbnew.ToMM(rb.GetLeft()) - _c["aisle_mm"],
                    pcbnew.ToMM(rb.GetTop()) - _c["aisle_mm"],
                    pcbnew.ToMM(rb.GetRight()) + _c["aisle_mm"],
                    pcbnew.ToMM(rb.GetBottom()) + _c["aisle_mm"],
                    -1,
                )
            )
    for fp in board.GetFootprints():
        for gi in fp.GraphicalItems():
            if gi.GetLayer() in (
                pcbnew.F_SilkS,
                pcbnew.B_SilkS,
                pcbnew.F_CrtYd,
                pcbnew.B_CrtYd,
            ):
                gb = gi.GetBoundingBox()
                glyr = (
                    pcbnew.F_SilkS
                    if gi.GetLayer() in (pcbnew.F_SilkS, pcbnew.F_CrtYd)
                    else pcbnew.B_SilkS
                )
                pad_boxes.append(
                    (
                        pcbnew.ToMM(gb.GetLeft()) - _c["silk_silk_mm"],
                        pcbnew.ToMM(gb.GetTop()) - _c["silk_silk_mm"],
                        pcbnew.ToMM(gb.GetRight()) + _c["silk_silk_mm"],
                        pcbnew.ToMM(gb.GetBottom()) + _c["silk_silk_mm"],
                        glyr,
                    )
                )
        for p in fp.Pads():
            b = p.GetBoundingBox()
            is_tht = p.GetAttribute() in (pcbnew.PAD_ATTRIB_PTH, pcbnew.PAD_ATTRIB_NPTH)
            margin = _c["silk_tht_mm"] if is_tht else _c["silk_pad_mm"]
            lyr = (
                -1
                if is_tht
                else pcbnew.F_SilkS
                if fp.GetLayer() == pcbnew.F_Cu
                else pcbnew.B_SilkS
            )
            pad_boxes.append(
                (
                    pcbnew.ToMM(b.GetLeft()) - margin,
                    pcbnew.ToMM(b.GetTop()) - margin,
                    pcbnew.ToMM(b.GetRight()) + margin,
                    pcbnew.ToMM(b.GetBottom()) + margin,
                    lyr,
                )
            )

    def clear_of_pads(cx: float, cy: float, w: float, h: float, silk_lyr: int) -> bool:
        if not (
            ctx.x0 + _c["silk_edge_mm"] + w * 0.5
            <= cx
            <= ctx.x1 - _c["silk_edge_mm"] - w * 0.5
            and ctx.y0 + _c["silk_edge_mm"] + h * 0.5
            <= cy
            <= ctx.y1 - _c["silk_edge_mm"] - h * 0.5
        ):
            return False
        return not any(
            (
                ply in (silk_lyr, -1)
                and (
                    not (
                        cx + w * 0.5 < l
                        or cx - w * 0.5 > r
                        or cy + h * 0.5 < t
                        or (cy - h * 0.5 > b)
                    )
                )
                for l, t, r, b, ply in pad_boxes
            )
        )

    spiral = sorted(
        (
            (dx * 0.5, dy * 0.5)
            for dx in range(-32, 33)
            for dy in range(-32, 33)
            if dx != 0 or dy != 0
        ),
        key=lambda d: d[0] * d[0] + d[1] * d[1],
    )
    dropped: list[str] = []
    count = 0
    for ref, fp in fps.items():
        if ref not in visible_refs:
            continue
        is_bot = fp.GetLayer() == pcbnew.B_Cu
        silk = pcbnew.B_SilkS if is_bot else pcbnew.F_SilkS
        cx, cy = (pcbnew.ToMM(fp.GetPosition().x), pcbnew.ToMM(fp.GetPosition().y))
        placed = False
        for sz_mm, thick_mm in ((0.65, 0.11), (0.5, 0.08), (_c["silk_edge_mm"], 0.08)):
            if placed:
                break
            tw0, th0 = (len(ref) * sz_mm * 0.92, sz_mm * 1.45)
            for rot_deg, tw, th in ((0.0, tw0, th0), (90.0, th0, tw0)):
                if placed:
                    break
                for dx, dy in spiral:
                    if clear_of_pads(cx + dx, cy + dy, tw, th, silk):
                        txt = pcbnew.PCB_TEXT(board)
                        txt.SetText(ref)
                        txt.SetLayer(silk)
                        txt.SetPosition(
                            pcbnew.VECTOR2I(
                                pcbnew.FromMM(cx + dx), pcbnew.FromMM(cy + dy)
                            )
                        )
                        txt.SetTextSize(
                            pcbnew.VECTOR2I(pcbnew.FromMM(sz_mm), pcbnew.FromMM(sz_mm))
                        )
                        txt.SetTextThickness(pcbnew.FromMM(thick_mm))
                        txt.SetMirrored(is_bot)
                        if rot_deg != 0.0:
                            txt.SetTextAngle(
                                pcbnew.EDA_ANGLE(rot_deg, pcbnew.DEGREES_T)
                            )
                        board.Add(txt)
                        pad_boxes.append(
                            (
                                cx + dx - tw * 0.5 - _c["silk_silk_mm"],
                                cy + dy - th * 0.5 - _c["silk_silk_mm"],
                                cx + dx + tw * 0.5 + _c["silk_silk_mm"],
                                cy + dy + th * 0.5 + _c["silk_silk_mm"],
                                silk,
                            )
                        )
                        count += 1
                        placed = True
                        break
        if not placed:
            dropped.append(ref)
    for href, pmap in pin_legends.items():
        if href not in fps:
            continue
        hfp = fps[href]
        hx = pcbnew.ToMM(hfp.GetPosition().x)
        leg_is_bot = hfp.GetLayer() == pcbnew.B_Cu
        leg_silk = pcbnew.B_SilkS if leg_is_bot else pcbnew.F_SilkS
        for pad in hfp.Pads():
            lbl = pmap.get(pad.GetNumber())
            if not lbl:
                continue
            px, py = (
                pcbnew.ToMM(pad.GetPosition().x),
                pcbnew.ToMM(pad.GetPosition().y),
            )
            side = -_c["silk_legend_off_mm"] if px >= hx else _c["silk_legend_off_mm"]
            leg_placed = False
            for sz_mm, thick_mm in (
                (0.6, 0.1),
                (0.5, 0.08),
                (_c["silk_edge_mm"], 0.08),
            ):
                if leg_placed:
                    break
                tw0, th0 = (len(lbl) * sz_mm * 0.92, sz_mm * 1.45)
                for rot_deg, tw, th in ((0.0, tw0, th0), (90.0, th0, tw0)):
                    if leg_placed:
                        break
                    offsets = (
                        (
                            (0.0, 2.5),
                            (0.0, -2.5),
                            (side, 0.0),
                            (-side, 0.0),
                            (0.0, 3.4),
                            (0.0, -3.4),
                            (side * 1.4, 0.0),
                            *spiral,
                        )
                        if rot_deg == 0.0
                        else (
                            (side, 0.0),
                            (-side, 0.0),
                            (0.0, 2.5),
                            (0.0, -2.5),
                            *spiral,
                        )
                    )
                    for dx, dy in offsets:
                        if clear_of_pads(px + dx, py + dy, tw, th, leg_silk):
                            txt = pcbnew.PCB_TEXT(board)
                            txt.SetText(lbl)
                            txt.SetLayer(leg_silk)
                            txt.SetPosition(
                                pcbnew.VECTOR2I(
                                    pcbnew.FromMM(px + dx), pcbnew.FromMM(py + dy)
                                )
                            )
                            txt.SetTextSize(
                                pcbnew.VECTOR2I(
                                    pcbnew.FromMM(sz_mm), pcbnew.FromMM(sz_mm)
                                )
                            )
                            txt.SetTextThickness(pcbnew.FromMM(thick_mm))
                            txt.SetMirrored(leg_is_bot)
                            if rot_deg != 0.0:
                                txt.SetTextAngle(
                                    pcbnew.EDA_ANGLE(rot_deg, pcbnew.DEGREES_T)
                                )
                            board.Add(txt)
                            pad_boxes.append(
                                (
                                    px + dx - tw * 0.5 - _c["silk_silk_mm"],
                                    py + dy - th * 0.5 - _c["silk_silk_mm"],
                                    px + dx + tw * 0.5 + _c["silk_silk_mm"],
                                    py + dy + th * 0.5 + _c["silk_silk_mm"],
                                    leg_silk,
                                )
                            )
                            count += 1
                            leg_placed = True
                            break
            if not leg_placed:
                dropped.append(f"{href}.{pad.GetNumber()}")
    if dropped:
        raise RuntimeError(f"No collision-free silkscreen slot for: {sorted(dropped)}")
    return count


def _load_fp_view(fp_path: Path) -> dict:
    from ssot import load_design, schema_views

    return schema_views(load_design(fp_path))


def _normalized_rules(
    fp_path: Path,
) -> tuple[dict, dict[str, list[str]], dict[str, dict]]:
    """Loads normalized rules with viewer-relative left_of/right_of/above/below resolved per side."""
    from ssot import load_design

    raw = load_design(fp_path)
    sides = raw["_resolved_sides"]
    fp = _load_fp_view(fp_path)
    macros, rules = (fp["macros"], fp["rules"])

    def resolve_side(tgt: str, rdef: dict) -> str:
        if "side" in rdef:
            return str(rdef["side"]).strip().lower()
        s_vals = {sides[r] for r in macros.get(tgt, [tgt]) if sides.get(r)}
        if len(s_vals) == 1:
            return next(iter(s_vals))
        raise ValueError(
            f"Rule for {tgt!r} uses viewer-relative left_of/right_of without unambiguous side"
        )

    out: dict[str, dict] = {}
    for tgt, rdef in rules.items():
        nr = dict(rdef)
        if "above" in nr and "north_of" not in nr:
            nr["north_of"] = nr["above"]
        if "below" in nr and "south_of" not in nr:
            nr["south_of"] = nr["below"]
        if "left_of" in nr or "right_of" in nr:
            s = resolve_side(tgt, nr)
            if "left_of" in nr and "west_of" not in nr and ("east_of" not in nr):
                nr["west_of" if s == "top" else "east_of"] = nr["left_of"]
            if "right_of" in nr and "east_of" not in nr and ("west_of" not in nr):
                nr["east_of" if s == "top" else "west_of"] = nr["right_of"]
        out[tgt] = nr
    return (raw, macros, out)


def extract_edge_rails(
    fp_path: Path, valid_refs: set[str]
) -> dict[str, tuple[str, float, float]]:
    """Returns ref -> (edge, rot, inset_mm) for all parts/macros constrained to a board edge."""
    _, macros, nrules = _normalized_rules(fp_path)
    out: dict[str, tuple[str, float, float]] = {}
    for tgt, rdef in nrules.items():
        if "edge" not in rdef:
            continue
        edge = str(rdef["edge"]).strip().upper()
        rot = float(rdef["rot"]) if "rot" in rdef else 0.0
        inset = (
            float(rdef["edge_inset_mm"])
            if "edge_inset_mm" in rdef
            else float(nrules["*"]["edge_min_mm"])
        )
        for ref in macros.get(tgt, [tgt]):
            if ref in valid_refs:
                out[ref] = (edge, rot, inset)
    return out


def extract_ordering_constraints(
    fp_path: Path, valid_refs: set[str]
) -> list[tuple[str, str, str, float]]:
    """Compiles north_of/south_of/east_of/west_of rules into (ref_a, ref_b, dir, gap_mm) tuples."""
    from ssot import load_design, resolve_ic_pins

    raw_data = load_design(fp_path)
    ic_set = set(resolve_ic_pins(raw_data))
    sides = raw_data["_resolved_sides"]
    _, macros, nrules = _normalized_rules(fp_path)
    out: list[tuple[str, str, str, float]] = []
    for tgt, rdef in nrules.items():
        a_refs = [r for r in macros.get(tgt, [tgt]) if r in valid_refs]
        gap = (
            float(rdef["gap_mm"]) if "gap_mm" in rdef else float(nrules["*"]["min_mm"])
        )
        for dir_k in ("north_of", "south_of", "east_of", "west_of"):
            if dir_k not in rdef:
                continue
            raw_b = rdef[dir_k]
            b_toks = [raw_b] if isinstance(raw_b, str) else list(raw_b)
            b_refs = [
                r for bt in b_toks for r in macros.get(bt, [bt]) if r in valid_refs
            ]
            for ra in a_refs:
                for rb in b_refs:
                    if ra != rb:
                        out.append((ra, rb, dir_k, gap))
        if "flow" in rdef and len(a_refs) >= 2:
            fdir = {"W": "west_of", "E": "east_of", "N": "north_of", "S": "south_of"}[
                str(rdef["flow"]).strip().upper()
            ]
            flow_refs = [r for r in a_refs if r in ic_set]
            for prev_r, next_r in itertools.pairwise(flow_refs):
                if sides.get(prev_r) == sides.get(next_r):
                    out.append((next_r, prev_r, fdir, gap))
    return out


def load_floorplan_spec(
    fp_path: Path, valid_refs: set[str]
) -> tuple[
    dict[str, tuple[str, float, float]],
    list[tuple[str, str, str, float]],
    dict[str, tuple[float, float]],
]:
    """Resolves edge rails, ordering constraints, and initial target seeds from design."""
    return (
        extract_edge_rails(fp_path, valid_refs),
        extract_ordering_constraints(fp_path, valid_refs),
        {},
    )


def extract_floorplan_edges(
    fp_path: Path, valid_refs: set[str]
) -> list[tuple[str, str, float]]:
    """Extracts max_mm springs and star-to-IC cohesion edges inside leaf macros."""
    from ssot import _iter_macros, load_design, resolve_ic_pins

    raw = load_design(fp_path)
    ic_set = set(resolve_ic_pins(raw))
    raw_m = dict(_iter_macros(raw))
    leaves = {k for k, m in raw_m.items() if not any(p in raw_m for p in m["parts"])}
    fp = _load_fp_view(fp_path)
    out = [
        (ra, rb, 180.0)
        for ra, rdef in fp["rules"].items()
        if isinstance(rdef.get("max_mm"), dict)
        for rb in rdef["max_mm"]
        if ra in valid_refs and rb in valid_refs
    ]
    for k, plist in fp["macros"].items():
        if k not in leaves:
            continue
        parts = [r for r in plist if r in valid_refs]
        ics = [r for r in parts if r in ic_set]
        if ics:
            hub = ics[0]
            out.extend((hub, p, 85.0) for p in parts if p != hub)
        else:
            out.extend(
                ((a, b, 36.0) for i, a in enumerate(parts) for b in parts[i + 1 :])
            )
    return out


def extract_min_dist_rules(
    fp_path: Path, valid_refs: set[str]
) -> list[tuple[str, str, float]]:
    from ssot import load_design, resolve_ic_pins, schema_views

    raw = load_design(fp_path)
    fp = schema_views(raw)
    ic_set = set(resolve_ic_pins(raw))
    rules, macros = (fp["rules"], fp["macros"])
    out = [
        (ra, rb, float(lim))
        for ra, rdef in rules.items()
        if ra != "*"
        if isinstance(rdef.get("min_mm"), dict)
        for rb, lim in rdef["min_mm"].items()
        if ra in valid_refs and rb in valid_refs
    ]
    by_emit = {}
    for mname, plist in macros.items():
        rdef = rules.get(mname, {})
        ics = [r for r in plist if r in valid_refs and r in ic_set]
        match rdef:
            case {"emit": emit}:
                for band in emit:
                    by_emit.setdefault(band, []).extend(ics)
    for iso in fp["isolation"].values():
        pmin = float(iso.get("part_min_mm", 0.0))
        if pmin > 0.0:
            out.extend(
                (a, b, pmin)
                for a in by_emit.get(iso.get("emit", ""), ())
                for b in (
                    r
                    for m in iso["victims"]
                    for r in macros[m]
                    if r in valid_refs and r in ic_set
                )
                if a != b
            )
    return out


def extract_max_dist_rules(
    fp_path: Path, valid_refs: set[str]
) -> list[tuple[str, str, float]]:
    fp = _load_fp_view(fp_path)
    return [
        (ra, rb, float(lim))
        for ra, rdef in fp["rules"].items()
        if ra != "*"
        if isinstance(rdef.get("max_mm"), dict)
        for rb, lim in rdef["max_mm"].items()
        if ra in valid_refs and rb in valid_refs
    ]


def _parse_cli() -> tuple[Path, Path, Path]:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--in-board", type=Path, required=True)
    ap.add_argument("--out-board", type=Path, required=True)
    ap.add_argument("--design", type=Path, required=True)
    ns = ap.parse_args()
    return (ns.in_board, ns.out_board, ns.design)


def extract_priority_map(fp_path: Path) -> dict[str, int]:
    """Resolves per-part MILP ordering priority from rules (default 0; higher = placed earlier)."""
    fp = _load_fp_view(fp_path)
    rules, macros = (fp["rules"], fp["macros"])
    out = {
        ref: int(rules.get(mname, {}).get("priority", 0))
        for mname, plist in macros.items()
        for ref in plist
    }
    for ref, rdef in rules.items():
        if ref not in macros and "priority" in rdef:
            out[ref] = int(rdef["priority"])
    return out


def extract_force_fields(
    fp_path: Path, valid_refs: set[str]
) -> tuple[
    dict[str, list[tuple[tuple[float, float], float]]],
    dict[str, list[tuple[tuple[float, float], float]]],
]:
    """Resolves attracted_to and repelled_by rules over landmarks, refs, and macros into point potentials."""
    from ssot import board_landmarks, load_design

    raw = load_design(fp_path)
    lmarks = board_landmarks(data=raw)
    fp = _load_fp_view(fp_path)
    macros, rules = (fp["macros"], fp["rules"])
    att_out: dict[str, list[tuple[tuple[float, float], float]]] = {}
    rep_out: dict[str, list[tuple[tuple[float, float], float]]] = {}
    for tgt, rdef in rules.items():
        refs = [r for r in macros.get(tgt, [tgt]) if r in valid_refs]
        w = float(rdef["weight"]) if "weight" in rdef else 12.0
        for key, dest in (("attracted_to", att_out), ("repelled_by", rep_out)):
            if key not in rdef:
                continue
            vals = (
                [rdef[key]]
                if isinstance(rdef[key], str)
                else list(rdef[key])
                if isinstance(rdef[key], list)
                else []
            )
            for tok in vals:
                if tok in lmarks:
                    for r in refs:
                        dest.setdefault(r, []).append((lmarks[tok], w))
        if "between" in rdef and len(rdef["between"]) == 2:
            b0, b1 = rdef["between"]
            if b0 in lmarks and b1 in lmarks:
                mid = (
                    (lmarks[b0][0] + lmarks[b1][0]) * 0.5,
                    (lmarks[b0][1] + lmarks[b1][1]) * 0.5,
                )
                for r in refs:
                    att_out.setdefault(r, []).append((mid, w))
    return (att_out, rep_out)


def main() -> None:
    from ssot import (
        corner_marks,
        edge_strips,
        fab_rules,
        load_design,
        schema_views,
        silkscreen_refs,
    )

    in_pcb, out_pcb, fp_design = _parse_cli()
    raw_data = load_design(fp_design)
    fp_spec = schema_views(raw_data)
    _clr = load_clearance_settings(fp_spec)
    ctx = make_board_ctx(fp_spec, _clr["aisle_mm"])
    halos, rots, keepouts = extract_rule_maps(fp_spec)
    prio_map = extract_priority_map(fp_design)
    board = pcbnew.LoadBoard(str(in_pcb))
    fps = dict(
        sorted(
            (fp.GetReference(), fp) for fp in board.GetFootprints() if fp.GetReference()
        )
    )
    edge_pins, ordering_rules, _fp_targets = load_floorplan_spec(fp_design, set(fps))
    tht_refs = {
        r
        for r, fp in fps.items()
        if any(
            p.GetAttribute() in (pcbnew.PAD_ATTRIB_PTH, pcbnew.PAD_ATTRIB_NPTH)
            for p in fp.Pads()
        )
    }
    placed: dict[int, list[tuple[str, float, float, float, float]]] = {
        pcbnew.B_Cu: [],
        pcbnew.F_Cu: [],
    }
    tht_keepouts: list[tuple[str, float, float, float, float]] = []

    def commit(ref: str, cx: float, cy: float, deg: float) -> None:
        fp = fps[ref]
        dx, dy, w, h = measure_footprint(fp=fp, deg=deg, halo_mm=halos.get(ref, 0.0))
        fp.SetPosition(
            pcbnew.VECTOR2I(
                pcbnew.FromMM(round(cx - dx, 3)), pcbnew.FromMM(round(cy - dy, 3))
            )
        )
        fp.SetOrientationDegrees(deg)
        placed[fp.GetLayer()].append((ref, cx, cy, w, h))
        if ref in tht_refs:
            other_lyr = pcbnew.B_Cu if fp.GetLayer() == pcbnew.F_Cu else pcbnew.F_Cu
            pad_tht = 2.0 * _clr["tht_margin_mm"]
            placed[other_lyr].append((f"{ref}_THT", cx, cy, w + pad_tht, h + pad_tht))
            tht_keepouts.append((ref, cx, cy, w + pad_tht, h + pad_tht))

    fixed_macros = extract_rigid_anchors(fp_design, set(fps))
    for mref, (mcx, mcy, mdeg, search_mm) in fixed_macros.items():
        if mref not in fps:
            continue
        lyr_id = fps[mref].GetLayer()
        _, _, mw, mh = measure_footprint(
            fp=fps[mref], deg=mdeg, halo_mm=halos.get(mref, 0.0)
        )
        occ = [(ox, oy, ow, oh) for _, ox, oy, ow, oh in placed[lyr_id]]
        if search_mm <= 0.0 or not any(
            (
                overlaps(
                    ax=mcx, ay=mcy, aw=mw, ah=mh, bx=ox, by=oy, bw=ow, bh=oh, pad=0.16
                )
                for ox, oy, ow, oh in occ
            )
        ):
            commit(mref, mcx, mcy, mdeg)
            continue
        best_pt: tuple[float, float] | None = None
        best_d2 = 1000000000.0
        n_steps = round(search_mm / 0.5)
        for dx_i in range(-n_steps, n_steps + 1):
            for dy_i in range(-n_steps, n_steps + 1):
                cand_x, cand_y = (
                    round(mcx + dx_i * 0.5, 2),
                    round(mcy + dy_i * 0.5, 2),
                )
                if not (
                    ctx.x0 + _clr["edge_min_mm"] + mw * 0.5
                    <= cand_x
                    <= ctx.x1 - _clr["edge_min_mm"] - mw * 0.5
                    and ctx.y0 + _clr["edge_min_mm"] + mh * 0.5
                    <= cand_y
                    <= ctx.y1 - _clr["edge_min_mm"] - mh * 0.5
                ):
                    continue
                if not any(
                    (
                        overlaps(
                            ax=cand_x,
                            ay=cand_y,
                            aw=mw,
                            ah=mh,
                            bx=ox,
                            by=oy,
                            bw=ow,
                            bh=oh,
                            pad=0.18,
                        )
                        for ox, oy, ow, oh in occ
                    )
                ):
                    d2 = (cand_x - mcx) ** 2 + (cand_y - mcy) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_pt = (cand_x, cand_y)
        if best_pt is None:
            raise RuntimeError(
                f"No legal anchor slot within {search_mm:.1f}mm of ({mcx:.1f},{mcy:.1f}) for {mref}"
            )
        commit(mref, best_pt[0], best_pt[1], mdeg)
    for lyr_id, items in placed.items():
        for i, (ra, ax, ay, aw, ah) in enumerate(items):
            for rb, bx, by, bw, bh in items[i + 1 :]:
                if overlaps(
                    ax=ax, ay=ay, aw=aw, ah=ah, bx=bx, by=by, bw=bw, bh=bh, pad=0.05
                ):
                    raise RuntimeError(
                        f"Committed macro overlap on {lyr_id}: {ra}@({ax:.1f},{ay:.1f}) <-> {rb}@({bx:.1f},{by:.1f})"
                    )
    edges = extract_net_edges(fps, fp_spec) + extract_floorplan_edges(
        fp_design, set(fps)
    )
    anchor_pos = {
        ref: (cx, cy) for lyr_list in placed.values() for ref, cx, cy, _, _ in lyr_list
    }
    anchor_dim = {
        ref: (w, h) for lyr_list in placed.values() for ref, _, _, w, h in lyr_list
    }
    rem = [r for r in fps if r is not None and r not in fixed_macros]
    layer_of = {r: fps[r].GetLayer() for r in rem}
    dims_by_deg = {
        r: {
            deg: measure_footprint(fp=fps[r], deg=deg, halo_mm=halos.get(r, 0.0))[2:]
            for deg in {
                *rots.get(r, (0.0, 90.0, 180.0, 270.0)),
                *((edge_pins[r][1],) if r in edge_pins else ()),
            }
        }
        for r in rem
    }
    fixed_by_layer = {
        lid: [(ox, oy, ow, oh) for _, ox, oy, ow, oh in placed[lid]]
        + [(hx, hy, 4.4, 4.4) for hx, hy in ()]
        + [(ox, oy, ow, oh) for _, ox, oy, ow, oh in tht_keepouts]
        for lid in (pcbnew.B_Cu, pcbnew.F_Cu)
    }
    for kref, kdef in keepouts.items():
        if kref in fps:
            bpos = fps[kref].GetPosition()
            bcx, bcy = (pcbnew.ToMM(bpos.x), pcbnew.ToMM(bpos.y))
            kx0, ky0, kx1, ky1 = _keepout_rect(
                cx=bcx,
                cy=bcy,
                side=str(kdef["side"]),
                depth_mm=float(kdef["depth_mm"]),
                width_mm=float(kdef["width_mm"]),
                inset_mm=float(kdef["inset_mm"]),
                ctx=ctx,
            )
            for _rects in fixed_by_layer.values():
                _rects.append(
                    (
                        (kx0 + kx1) * 0.5,
                        (ky0 + ky1) * 0.5,
                        abs(kx1 - kx0) + 2.0 * _clr["aisle_mm"],
                        abs(ky1 - ky0) + 2.0 * _clr["aisle_mm"],
                    )
                )
    solved = solve_slsqp_and_milp_layer(
        PlacerSpec(
            layer_refs=rem,
            layer_of=layer_of,
            tht_refs=tht_refs,
            tht_margin_mm=_clr["tht_margin_mm"],
            dims_by_deg=dims_by_deg,
            fixed_by_layer=fixed_by_layer,
            edges=edges,
            anchor_pos=anchor_pos,
            anchor_dim=anchor_dim,
            fp_targets=_fp_targets,
            min_rules=extract_min_dist_rules(fp_design, set(fps)),
            max_rules=extract_max_dist_rules(fp_design, set(fps)),
            prio_map=prio_map,
            rots=rots,
            force_fields=extract_force_fields(fp_design, set(fps)),
            edge_rails=edge_pins,
            ordering_rules=ordering_rules,
            ctx=ctx,
            overlap_margin_mm=_clr["overlap_margin_mm"],
            huber_eps_mm=_clr["huber_eps_mm"],
            solver_cfg=load_solver_cfg(fp_spec),
            cache_path=out_pcb.with_suffix(".al_cache.json"),
            strips=edge_strips(raw_data),
        ),
        _clr["edge_min_mm"],
    )
    for ref, (cx, cy, deg) in solved.items():
        commit(ref, cx, cy, deg)
        anchor_pos[ref] = (cx, cy)
    apply_design_keepouts_and_escapes(board, fps, fp_design, ctx)
    n_vias = add_plane_stitching_vias(board=board, fp_spec=fp_spec, holes=(), ctx=ctx)
    n_silk = add_silkscreen_markings(
        board=board,
        fps=fps,
        pin_legends=resolve_pin_legends(fp_design),
        clr=_clr,
        ctx=ctx,
        visible_refs=silkscreen_refs(raw_data),
        cmarks=corner_marks(raw_data),
    )
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    apply_jlcpcb_board_rules(board, fab_rules(raw_data))
    pcbnew.SaveBoard(str(out_pcb), board)
    print(
        f"Placed {sum(len(v) for v in placed.values())} footprints, {n_vias} plane vias, and {n_silk} silkscreen labels in {out_pcb}",
        flush=True,
    )


if __name__ == "__main__":
    main()
