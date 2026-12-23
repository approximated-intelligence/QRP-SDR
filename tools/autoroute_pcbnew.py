import itertools
import json
import shutil
import sys as _sys

for _p in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3/dist-packages"):
    if _p not in _sys.path:
        _sys.path.append(_p)
from pathlib import Path

import pcbnew
from dsn_layers import restrict_net_layers
from sexpr import SExpr, emit_sexpr
from ssot import apply_jlcpcb_board_rules


def inject_dsn_keepouts(
    board: pcbnew.BOARD, dsn_path: Path, layer_names, fab: dict[str, float]
) -> None:
    """Appends rule and per-layer keepout nodes into Specctra DSN (structure ...) preserving KiCad DSN quoting."""
    if "(unit um)" not in dsn_path.read_text(encoding="utf-8"):
        raise ValueError(
            f"{dsn_path}: expected a Specctra DSN in um, as KiCad exports it"
        )
    _fr = fab
    extra_nodes: list[SExpr] = [
        [
            "rule",
            ["width", f"{(_fr['min_track_mm'] + 0.005) * 1000.0:g}"],
            ["clearance", f"{(_fr['min_clearance_mm'] + 0.015) * 1000.0:g}"],
        ]
    ]
    for z in board.Zones():
        if not z.GetIsRuleArea():
            continue
        poly = z.Outline()
        if poly.OutlineCount() == 0:
            continue
        pts = poly.Outline(0)
        coords: list[str] = []
        for i in range(pts.PointCount()):
            coords.extend(
                (
                    f"{pcbnew.ToMM(pts.CPoint(i).x) * 1000.0:.4f}",
                    f"{-pcbnew.ToMM(pts.CPoint(i).y) * 1000.0:.4f}",
                )
            )
        for lyr in layer_names:
            extra_nodes.append(["keepout", "", ["polygon", lyr, "0", *coords]])
    raw = dsn_path.read_text(encoding="utf-8")
    start = raw.find("(structure")
    if start < 0:
        return
    depth = 0
    end = -1
    in_quotes = False
    for idx in range(start, len(raw)):
        ch = raw[idx]
        if ch == '"' and (idx == 0 or raw[idx - 1] != "\\"):
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = idx
                    break
    if end < 0:
        return
    injected = "\n".join("    " + emit_sexpr(n) for n in extra_nodes)
    dsn_path.write_text(
        raw[:end] + "\n" + injected + "\n  " + raw[end:], encoding="utf-8"
    )


def export_dsn(pcb_path: Path, dsn_path: Path, design_path: Path) -> None:
    """Exports Specctra DSN with [board.fab_rules] track/clearance rules enforced."""
    from ssot import board_geometry, fab_rules, load_design

    if not design_path.exists():
        raise FileNotFoundError(f"Missing required design: {design_path}")
    data = load_design(design_path)
    fr = fab_rules(data)
    layers = tuple(board_geometry(data)["layers"])
    board = pcbnew.LoadBoard(str(pcb_path))
    ds = board.GetDesignSettings()
    ds.m_TrackMinWidth = pcbnew.FromMM(fr["min_track_mm"] + 0.005)
    ds.m_CopperEdgeClearance = pcbnew.FromMM(fr["edge_clearance_mm"])
    pcbnew.ExportSpecctraDSN(board, str(dsn_path))
    inject_dsn_keepouts(board, dsn_path, layers, fr)
    restrict_net_layers(board, dsn_path, data)


def _load_skew_groups(design_path: Path) -> tuple[tuple[tuple[str, ...], float], ...]:
    """Reads length-matching net groups and max_skew_mm from rules in design."""
    if not design_path.exists():
        raise FileNotFoundError(f"Missing required design: {design_path}")
    from ssot import load_design, schema_views

    nrules = schema_views(load_design(design_path))["net_rules"]
    return tuple(
        (tuple((str(n) for n in r.get("nets", ()))), float(r["max_skew_mm"]) * 0.24)
        for r in nrules.values()
        if len(r.get("nets", ())) >= 2 and "max_skew_mm" in r
    )


def match_net_group_lengths(board: pcbnew.BOARD, design_path: Path) -> None:
    from ssot import board_geometry, fab_rules, load_design

    _raw = load_design(design_path)
    _fr = fab_rules(_raw)
    _g = board_geometry(_raw)
    x_min, x_max, y_min, y_max = (
        _g["x0"] + (_fr["edge_clearance_mm"] + _fr["min_track_mm"]),
        _g["x1"] - (_fr["edge_clearance_mm"] + _fr["min_track_mm"]),
        _g["y0"] + (_fr["edge_clearance_mm"] + _fr["min_track_mm"]),
        _g["y1"] - (_fr["edge_clearance_mm"] + _fr["min_track_mm"]),
    )

    def seg_dist(
        *, px: float, py: float, ax: float, ay: float, bx: float, by: float
    ) -> float:
        vx, vy = (bx - ax, by - ay)
        wx, wy = (px - ax, py - ay)
        c2 = vx * vx + vy * vy
        t = 0.0 if c2 <= 1e-09 else max(0.0, min(1.0, (wx * vx + wy * vy) / c2))
        return ((ax + t * vx - px) ** 2 + (ay + t * vy - py) ** 2) ** 0.5

    def segs_clear(
        cand: list[tuple[float, float]],
        lyr: int,
        nname: str,
        skip_trk: pcbnew.PCB_TRACK,
    ) -> bool:
        for (ax, ay), (bx, by) in itertools.pairwise(cand):
            if not (
                x_min < ax < x_max
                and y_min < ay < y_max
                and (x_min < bx < x_max)
                and (y_min < by < y_max)
            ):
                return False
            samples = [
                (ax + (bx - ax) * k / 6.0, ay + (by - ay) * k / 6.0) for k in range(7)
            ]
            for item in board.GetTracks():
                if item is skip_trk or item.GetNetname() == nname:
                    continue
                if item.Type() == pcbnew.PCB_VIA_T:
                    vx, vy = (
                        pcbnew.ToMM(item.GetPosition().x),
                        pcbnew.ToMM(item.GetPosition().y),
                    )
                    if (
                        seg_dist(px=vx, py=vy, ax=ax, ay=ay, bx=bx, by=by)
                        < _fr["min_via_dia_mm"]
                    ):
                        return False
                elif item.Type() == pcbnew.PCB_TRACE_T and item.GetLayer() == lyr:
                    tx1, ty1 = (
                        pcbnew.ToMM(item.GetStart().x),
                        pcbnew.ToMM(item.GetStart().y),
                    )
                    tx2, ty2 = (
                        pcbnew.ToMM(item.GetEnd().x),
                        pcbnew.ToMM(item.GetEnd().y),
                    )
                    if any(
                        (
                            seg_dist(px=sx, py=sy, ax=tx1, ay=ty1, bx=tx2, by=ty2)
                            < _fr["min_clearance_mm"] + _fr["min_track_mm"]
                            for sx, sy in samples
                        )
                    ):
                        return False
                    for qx, qy in (
                        (tx1, ty1),
                        ((tx1 + tx2) * 0.5, (ty1 + ty2) * 0.5),
                        (tx2, ty2),
                    ):
                        if (
                            seg_dist(px=qx, py=qy, ax=ax, ay=ay, bx=bx, by=by)
                            < _fr["min_clearance_mm"] + _fr["min_track_mm"]
                        ):
                            return False
            for fp in board.GetFootprints():
                for p in fp.Pads():
                    if p.GetNetname() == nname:
                        continue
                    is_tht = p.GetAttribute() in (
                        pcbnew.PAD_ATTRIB_PTH,
                        pcbnew.PAD_ATTRIB_NPTH,
                    )
                    if not is_tht and fp.GetLayer() != lyr:
                        continue
                    b = p.GetBoundingBox()
                    pl, pt = (
                        pcbnew.ToMM(b.GetLeft())
                        - (_fr["min_clearance_mm"] + _fr["min_track_mm"]),
                        pcbnew.ToMM(b.GetTop())
                        - (_fr["min_clearance_mm"] + _fr["min_track_mm"]),
                    )
                    pr, pb = (
                        pcbnew.ToMM(b.GetRight())
                        + (_fr["min_clearance_mm"] + _fr["min_track_mm"]),
                        pcbnew.ToMM(b.GetBottom())
                        + (_fr["min_clearance_mm"] + _fr["min_track_mm"]),
                    )
                    if any((pl < sx < pr and pt < sy < pb for sx, sy in samples)):
                        return False
        return True

    groups = _load_skew_groups(design_path)
    for net_names, max_skew in groups:
        for _round in range(24):
            tracks_by_net: dict[str, list[pcbnew.PCB_TRACK]] = {
                n: [] for n in net_names
            }
            for trk in board.GetTracks():
                if (
                    trk.Type() == pcbnew.PCB_TRACE_T
                    and trk.GetNetname() in tracks_by_net
                ):
                    tracks_by_net[trk.GetNetname()].append(trk)
            lengths = {
                n: sum(pcbnew.ToMM(t.GetLength()) for t in ts)
                for n, ts in tracks_by_net.items()
                if ts
            }
            if len(lengths) < 2:
                break
            target_len = max(lengths.values())
            progressed = False
            for nname, cur_len in lengths.items():
                deficit = target_len - cur_len
                if deficit <= max_skew * (_fr["min_via_drill_mm"] * 2.0):
                    continue
                for trk in sorted(
                    tracks_by_net[nname], key=lambda t: t.GetLength(), reverse=True
                ):
                    if deficit <= max_skew * (_fr["min_via_drill_mm"] * 2.0):
                        break
                    x1, y1 = (
                        pcbnew.ToMM(trk.GetStart().x),
                        pcbnew.ToMM(trk.GetStart().y),
                    )
                    x2, y2 = (pcbnew.ToMM(trk.GetEnd().x), pcbnew.ToMM(trk.GetEnd().y))
                    seg_l = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
                    if seg_l < 0.24:
                        continue
                    ux, uy = ((x2 - x1) / seg_l, (y2 - y1) / seg_l)
                    nx, ny = (-uy, ux)
                    lyr, wid, net = (trk.GetLayer(), trk.GetWidth(), trk.GetNet())
                    span = min(_fr["min_via_dia_mm"], seg_l * _fr["min_via_dia_mm"])
                    mx, my = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
                    ax, ay = (mx - ux * span * 0.5, my - uy * span * 0.5)
                    bx, by = (mx + ux * span * 0.5, my + uy * span * 0.5)
                    placed = False
                    for depth in (
                        min(deficit * 0.5, 2.5),
                        1.6,
                        1.0,
                        0.6,
                        _fr["min_via_drill_mm"] * 2.0,
                        _fr["min_via_drill_mm"],
                    ):
                        if depth < 0.18 or placed:
                            continue
                        for sign in (1.0, -1.0):
                            pts = [
                                (x1, y1),
                                (ax, ay),
                                (ax + nx * depth * sign, ay + ny * depth * sign),
                                (bx + nx * depth * sign, by + ny * depth * sign),
                                (bx, by),
                                (x2, y2),
                            ]
                            if segs_clear(pts[1:-1], lyr, nname, trk):
                                board.Delete(trk)
                                for (sx, sy), (ex, ey) in itertools.pairwise(pts):
                                    nt = pcbnew.PCB_TRACK(board)
                                    nt.SetStart(
                                        pcbnew.VECTOR2I(
                                            pcbnew.FromMM(sx), pcbnew.FromMM(sy)
                                        )
                                    )
                                    nt.SetEnd(
                                        pcbnew.VECTOR2I(
                                            pcbnew.FromMM(ex), pcbnew.FromMM(ey)
                                        )
                                    )
                                    nt.SetWidth(wid)
                                    nt.SetLayer(lyr)
                                    nt.SetNet(net)
                                    board.Add(nt)
                                deficit -= 2.0 * depth
                                placed = True
                                progressed = True
                                break
            if not progressed:
                break


def import_ses(
    pcb_path: Path, ses_path: Path, out_pcb: Path, design_path: Path
) -> None:
    """Imports routed SES, strips <0.01 mm degenerate stubs, and refills planes."""
    from ssot import fab_rules, load_design

    _fr = fab_rules(load_design(design_path))
    shutil.copyfile(
        Path(out_pcb).with_suffix(".kicad_dru"),
        Path(pcb_path).with_suffix(".kicad_dru"),
    )
    board = pcbnew.LoadBoard(str(pcb_path))
    pcbnew.ImportSpecctraSES(board, str(ses_path))
    min_w = pcbnew.FromMM(_fr["min_track_mm"])
    for trk in board.GetTracks():
        if trk.Type() == pcbnew.PCB_TRACE_T and trk.GetWidth() < min_w:
            trk.SetWidth(min_w)
    min_l = pcbnew.FromMM(0.01)
    for trk in list(board.GetTracks()):
        if trk.Type() == pcbnew.PCB_TRACE_T and trk.GetLength() < min_l:
            board.Delete(trk)
    snap_tol = pcbnew.FromMM(0.01)
    vias_by_net: dict[int, list[pcbnew.VECTOR2I]] = {}
    for item in board.GetTracks():
        if item.Type() == pcbnew.PCB_VIA_T:
            vias_by_net.setdefault(item.GetNetCode(), []).append(item.GetPosition())
    for trk in board.GetTracks():
        if trk.Type() != pcbnew.PCB_TRACE_T:
            continue
        vlist = vias_by_net.get(trk.GetNetCode(), ())
        for vpos in vlist:
            if (trk.GetStart() - vpos).EuclideanNorm() <= snap_tol:
                trk.SetStart(vpos)
            if (trk.GetEnd() - vpos).EuclideanNorm() <= snap_tol:
                trk.SetEnd(vpos)
    match_net_group_lengths(board, design_path)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    apply_jlcpcb_board_rules(board, _fr)
    pro_path = Path(out_pcb).with_suffix(".kicad_pro")
    pro_before = (
        json.loads(pro_path.read_text(encoding="utf-8")) if pro_path.exists() else {}
    )
    pcbnew.SaveBoard(str(out_pcb), board)
    pro_after = (
        json.loads(pro_path.read_text(encoding="utf-8")) if pro_path.exists() else {}
    )
    pro_path.write_text(
        json.dumps({**pro_before, **pro_after}, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    p_dsn = sub.add_parser("dsn")
    p_dsn.add_argument("--in-board", type=Path, required=True)
    p_dsn.add_argument("--out-dsn", type=Path, required=True)
    p_dsn.add_argument("--design", type=Path, required=True)
    p_imp = sub.add_parser("import")
    p_imp.add_argument("--in-board", type=Path, required=True)
    p_imp.add_argument("--in-ses", type=Path, required=True)
    p_imp.add_argument("--out-board", type=Path, required=True)
    p_imp.add_argument("--design", type=Path, required=True)
    ns = ap.parse_args()
    if ns.stage == "dsn":
        ns.out_dsn.unlink(missing_ok=True)
        export_dsn(ns.in_board, ns.out_dsn, ns.design)
    else:
        import_ses(ns.in_board, ns.in_ses, ns.out_board, ns.design)


if __name__ == "__main__":
    main()
