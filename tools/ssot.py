"""Shared SSOT loader: the design modules in src (data in Python syntax, read with ast) and the
part and block library in src/library (tools/lib_loader.py)."""

import ast
import csv
import os
import tempfile
from pathlib import Path

from hier_netlist import FlatNetlist, compile_design
from lib_loader import load_library
from netlist_lang import Domain


def _data(*, path: Path, node: ast.expr) -> object:
    """Evaluates one design value: literals, lists, dicts with string keys, dict(key=value, ...)."""
    match node:
        case ast.Constant(value=v) if isinstance(v, (str, int, float, bool)):
            return v
        case ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=v)) if isinstance(
            v, (int, float)
        ):
            return -v
        case ast.List(elts=elts) | ast.Tuple(elts=elts):
            return [_data(path=path, node=e) for e in elts]
        case ast.Dict(keys=keys, values=values) if all(
            isinstance(k, ast.Constant) and isinstance(k.value, str) for k in keys
        ):
            return {
                str(k.value): _data(path=path, node=v)
                for k, v in zip(keys, values, strict=True)
                if isinstance(k, ast.Constant)
            }
        case ast.Call(func=ast.Name(id="dict"), args=[], keywords=kws) if all(
            k.arg for k in kws
        ):
            return {str(k.arg): _data(path=path, node=k.value) for k in kws}
    raise ValueError(
        f"{path}:{getattr(node, 'lineno', 0)}: not design data: {ast.unparse(node)}"
    )


def _read_design(path: Path) -> dict:
    """Reads a design module: top-level NAME = <data> statements only; nothing is imported or run."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: dict = {}
    for stmt in tree.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=value) if (
                name not in out
            ):
                out[name] = _data(path=path, node=value)
            case _:
                raise ValueError(
                    f"{path}:{stmt.lineno}: a design file holds only NAME = <data> lines, each once"
                )
    return out


def _iter_parts(data: dict) -> list[tuple[str, dict]]:
    raw = data.get("parts", {})
    if isinstance(raw, dict):
        return [(str(k).strip(), dict(v)) for k, v in raw.items()]
    return [(str(p["ref"]).strip(), dict(p)) for p in raw]


def _iter_macros(data: dict) -> list[tuple[str, dict]]:
    raw = data.get("macros", {})
    if isinstance(raw, dict):
        return [(str(k).strip(), dict(v)) for k, v in raw.items()]
    return [(str(m["name"]).strip(), dict(m)) for m in raw]


def _iter_rules(data: dict) -> list[tuple[str, dict]]:
    raw = data.get("rules", {})
    if isinstance(raw, dict):
        return [(str(k).strip(), dict(v)) for k, v in raw.items()]
    return [(str(r["name"]).strip(), dict(r)) for r in raw]


def _iter_exceptions(data: dict) -> list[tuple[str, dict]]:
    raw = data.get("exceptions", {})
    if isinstance(raw, dict):
        return [(str(k).strip(), dict(v)) for k, v in raw.items()]
    return [(str(e["name"]).strip(), dict(e)) for e in raw]


def resolve_macros(data: dict) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Recursively expands macros whose parts[] may reference either leaf parts or other macros."""
    raw_macros = {k: list(v.get("parts", ())) for k, v in _iter_macros(data)}
    nested_names = {
        tok for plist in raw_macros.values() for tok in plist if tok in raw_macros
    }

    def expand(mname: str, seen: set[str]) -> list[str]:
        if mname in seen:
            raise ValueError(f"Cyclic macro composition at {mname!r}")
        out: list[str] = []
        for tok in raw_macros[mname]:
            if tok in raw_macros:
                out.extend(expand(tok, seen | {mname}))
            else:
                out.append(tok)
        return out

    all_m = {name: expand(name, set()) for name in raw_macros}
    top_m = {name: parts for name, parts in all_m.items() if name not in nested_names}
    return (all_m, top_m)


def exception_refs(*, data: dict, tag: str, kind: str = "skip") -> set[str]:
    """Returns all leaf part refs covered by an exceptions entry containing tag in entry[kind]."""
    all_m, _ = resolve_macros(data)
    out: set[str] = set()
    for _, ex in _iter_exceptions(data):
        if tag in ex.get(kind, ()):
            for tgt in ex.get("applies_to", ()):
                out.update(all_m.get(tgt, [tgt]))
    return out


def fab_rules(data: dict) -> dict[str, float]:
    """Returns [board.fab_rules] manufacturing limits; fails closed if omitted."""
    brd = data.get("board") or data["floorplan"]["board"]
    fr = brd["fab_rules"]
    return {k: float(v) for k, v in fr.items()}


def _load_raw(*, design_path: Path, seen: set[Path] | None = None) -> dict:
    resolved = design_path.resolve()
    chain = seen or set()
    if resolved in chain:
        raise ValueError(f"Cyclic design extends detected at {design_path}")
    chain.add(resolved)
    data = _read_design(design_path)
    parents = data.get("extends")
    if not parents:
        return data
    merged: dict = {}
    for rel in [parents] if isinstance(parents, str) else list(parents):
        parent_p = (design_path.parent / f"{rel}.py").resolve()
        if not parent_p.exists():
            raise FileNotFoundError(
                f"{design_path}: extended base file not found: {parent_p}"
            )
        merged = _deep_merge(merged, _load_raw(design_path=parent_p, seen=set(chain)))
    return _deep_merge(merged, data)


def export_bom_csv(design_path: Path, out_csv: Path) -> None:
    """Exports JLCPCB-compatible BOM CSV from a design."""
    rows = bom_rows(design_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_csv.parent, prefix=".tmp_")
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "Designator",
                "Comment",
                "Footprint",
                "LCSC Part #",
                "DNP",
                "Side",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out_csv)


def discover_designs(*, src_dir: Path = Path("src")) -> list[Path]:
    """Discovers all concrete variant design modules in src_dir: those with a variant, a library and a board."""
    found: list[Path] = []
    for p in sorted(src_dir.glob("*.py")):
        raw = _read_design(p)
        if "variant" not in raw:
            continue
        merged = _load_raw(design_path=p)
        if "library" in merged and any(k in merged for k in ("board", "floorplan")):
            found.append(p)
    if not found:
        raise FileNotFoundError(
            f"No concrete variant design modules found in {src_dir}"
        )
    return found


def global_sourcing_map(design_path: Path) -> dict[str, dict[str, str]]:
    """Returns JLCPCB Global Sourcing part metadata declared in global_sourcing of a design."""
    data = load_design(design_path)
    out: dict[str, dict[str, str]] = {}
    for code, entry in data.get("global_sourcing", {}).items():
        c = str(code).strip()
        out[c] = {
            "code": c,
            "status": "OK",
            "basic": "global_sourcing",
            "stock": "GLOBAL_SRC",
            "mpn": str(entry.get("mpn", "")).strip(),
            "package": str(entry.get("package", "")).strip(),
            "title": str(entry.get("title", "")).strip(),
        }
    return out


def project_meta(data: dict) -> dict:
    """Returns [project] metadata; fails closed if required project keys are missing."""
    prj = data["project"]
    return {
        "name": str(prj["name"]),
        "cpl_file": str(prj["cpl_file"]),
        "upload_template": str(prj.get("upload_template", "src/UPLOAD_HOWTO.md.tpl")),
        "docs": list(prj.get("docs", ())),
        "banned_refs": set(prj.get("banned_refs", ())),
        "banned_nets": set(prj.get("banned_nets", ())),
        "pinout_aliases": {
            str(k).upper(): tuple(str(x).upper() for x in v)
            for k, v in prj.get("pinout_aliases", {}).items()
        },
    }


def pour_nets(data: dict) -> set[str]:
    """Returns high-fanout pour/plane nets from [board].pour_nets; fails closed if omitted."""
    brd = data.get("board") or data["floorplan"]["board"]
    nets = set(brd["pour_nets"])
    if not nets:
        raise ValueError("[board].pour_nets must be non-empty")
    return nets


def board_landmarks(
    *, data: dict, inset_mm: float = 0.0
) -> dict[str, tuple[float, float]]:
    """Computes the 9 canonical board landmarks (CENTER, N, S, E, W, NE, SE, SW, NW)."""
    g = board_geometry(data)
    x0, y0, x1, y1 = (
        g["x0"] + inset_mm,
        g["y0"] + inset_mm,
        g["x1"] - inset_mm,
        g["y1"] - inset_mm,
    )
    xm, ym = ((g["x0"] + g["x1"]) * 0.5, (g["y0"] + g["y1"]) * 0.5)
    return {
        "CENTER": (xm, ym),
        "N": (xm, y0),
        "S": (xm, y1),
        "E": (x1, ym),
        "W": (x0, ym),
        "NE": (x1, y0),
        "SE": (x1, y1),
        "SW": (x0, y1),
        "NW": (x0, y0),
    }


def schema_views(data: dict) -> dict:
    """Returns normalized board/macros/rules views from schema_version 2.0 keyed tables."""
    macros = resolve_macros(data)[0]
    rules, iso, stitch, nrules = ({}, {}, {}, {})
    for mname, m in _iter_macros(data):
        ent = {k: m[k] for k in ("domain", "emit", "susceptible") if k in m}
        if ent:
            rules[mname] = ent
    for rname, r in _iter_rules(data):
        if "type" in r and r["type"] not in (
            "stitch",
            "supply_filter",
            "forbid_net",
            "edge_strip",
            "corner_mark",
        ):
            raise ValueError(f"rule {rname!r}: unknown type {r['type']!r}")
        if r.get("type") == "stitch" and any(k in r for k in ("at", "edge", "row")):
            raise ValueError(
                f"rule {rname!r}: stitch rules cannot carry placement keys"
            )
        if r.get("type") in ("supply_filter", "forbid_net", "corner_mark"):
            continue
        ap = r.get("applies_to")
        props = {k: v for k, v in r.items() if k not in ("name", "applies_to")}
        if isinstance(ap, dict) and "emit" in ap and ("susceptible" in ap):
            iso[rname] = {"emit": ap["emit"], "susceptible": ap["susceptible"], **props}
        elif isinstance(ap, dict) and "nets" in ap:
            nrules[rname] = {"nets": ap["nets"], **props}
        elif isinstance(ap, list) and r.get("type") == "stitch":
            stitch[rname.removeprefix("stitch_")] = {"net": ap[0], **props}
        elif isinstance(ap, list):
            for tgt in ap:
                rules.setdefault(tgt, {}).update(props)
    brd = dict(data.get("board", {}))
    if isinstance(brd.get("layer"), dict):
        ordered = sorted(
            brd["layer"].items(), key=lambda kv: int(kv[1].get("order", 0))
        )
        brd.setdefault("layers", [k for k, v in ordered if "type" in v])
    elif "stackup" in brd:
        brd.setdefault("layers", [s["layer"] for s in brd["stackup"] if "layer" in s])
        brd.setdefault(
            "planes",
            {
                s["layer"]: s["net"]
                for s in brd["stackup"]
                if s.get("type") == "plane" and "net" in s
            },
        )
    for iname, idef in iso.items():
        if not {idef["emit"], idef["susceptible"]} <= {d.value for d in Domain}:
            raise ValueError(
                f"isolation rule {iname!r}: emit and susceptible must be one of {[d.value for d in Domain][1:]}"
            )
        idef["emitters"] = sorted(
            (m for m, r in rules.items() if idef["emit"] in r.get("emit", ()))
        )
        idef["victims"] = sorted(
            (
                m
                for m, r in rules.items()
                if r.get("domain") == idef["susceptible"]
                and idef["emit"] in r.get("susceptible", ())
            )
        )
    return {
        "board": brd,
        "macros": macros,
        "rules": rules,
        "isolation": iso,
        "stitching": stitch,
        "net_rules": nrules,
    }


def _deep_merge(base: dict, child: dict) -> dict:
    out = dict(base)
    for k, v in child.items():
        if k == "extends":
            continue
        if isinstance(out.get(k), dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


LIBRARY_PART_KEYS: tuple[str, ...] = (
    "dnp",
    "category",
    "spice_model",
    "spice_value",
    "pinouts",
    "legends",
    "polarity",
    "underside",
)


def board_netlist(*, data: dict, src_dir: Path) -> FlatNetlist:
    """Compiles the design's library (top block, optional block replacements) into the flat board netlist."""
    lib = dict(data["library"])
    defs = load_library(lib_dir=src_dir / str(lib.get("path", "library")))
    for old, new in dict(lib.get("replace", {})).items():
        if old not in defs or new not in defs:
            raise ValueError(
                f"[library.replace] names an unknown block: {old!r} -> {new!r}"
            )
        defs[old] = defs[new]
    return compile_design(
        defs=defs,
        top=str(lib["top"]),
        custom_fps=dict(data.get("footprints", {})),
        annotation=dict(dict(data.get("project", {})).get("annotation", {})),
    )


def library_board(*, data: dict, src_dir: Path) -> tuple[dict, dict, FlatNetlist]:
    """The flat parts and nets tables of the board netlist, in the form the tools read, and the netlist."""
    flat = board_netlist(data=data, src_dir=src_dir)
    parts = {
        ref: {
            "value": p.get("value", ""),
            "footprint": p["footprint"],
            "lcsc": p.get("lcsc", ""),
            **{k: p[k] for k in LIBRARY_PART_KEYS if p.get(k)},
        }
        for ref, p in sorted(flat.parts.items())
    }
    nets = {
        name: [
            f"{ref}.{pad}({flat.parts[ref]['pin_names'][pad]})"
            if flat.parts[ref]["pin_names"].get(pad, pad) != pad
            else f"{ref}.{pad}"
            for ref, _, pad in (t.partition(".") for t in toks)
        ]
        for name, toks in flat.nets.items()
    }
    return (parts, nets, flat)


def merge_block_data(*, data: dict, flat: FlatNetlist) -> None:
    """Adds the macros, rules and IC pin declarations of the library blocks to the design's own; a name the
    design also uses is an error."""
    for key, found in (
        ("macros", flat.macros),
        ("rules", flat.rules),
        ("pinouts", flat.pinouts),
    ):
        own = dict(data.get(key, {}))
        clash = sorted(set(own) & set(found))
        if clash:
            raise ValueError(
                f"{key} declared both in the design and in library blocks: {clash}"
            )
        data[key] = {**own, **found}


def load_design(design_path: Path) -> dict:
    """Loads a design with recursive extends, compiles its library netlist, and resolves effective top/bottom side per part."""
    data = _load_raw(design_path=design_path)
    if "library" not in data or "parts" in data or "nets" in data:
        raise ValueError(
            f"{design_path}: the netlist comes only from library (src/library); parts and nets are not accepted"
        )
    data["parts"], data["nets"], flat = library_board(
        data=data, src_dir=design_path.parent
    )
    merge_block_data(data=data, flat=flat)
    macros, _ = resolve_macros(data)
    by_dom: dict[str, list[str]] = {}
    for mname, m in _iter_macros(data):
        doms = m.get("domain", ())
        for d in [doms] if isinstance(doms, str) else doms:
            by_dom.setdefault(d, []).extend(macros[mname])
    ranked: dict[str, tuple[int, str]] = {}
    for _, r in _iter_rules(data):
        if "side" not in r:
            continue
        ap, side = (r.get("applies_to"), str(r["side"]).strip().lower())
        if isinstance(ap, dict) and "domain" in ap:
            doms = ap["domain"]
            tier, refs = (
                1,
                [
                    p
                    for d in ([doms] if isinstance(doms, str) else doms)
                    for p in by_dom.get(d, ())
                ],
            )
        elif isinstance(ap, list):
            tier, refs = (
                2 if any(t in macros for t in ap) else 3,
                [p for t in ap for p in macros.get(t, [t])],
            )
        else:
            continue
        for ref in refs:
            if ref not in ranked or tier >= ranked[ref][0]:
                ranked[ref] = (tier, side)
    data["_resolved_sides"] = {k: v[1] for k, v in ranked.items()}
    return data


def bom_rows(design_path: Path) -> list[dict[str, str]]:
    """Returns JLCPCB-compatible BOM row dicts from a design."""
    data = load_design(design_path)
    sides = data["_resolved_sides"]
    return [
        {
            "Designator": ref,
            "Comment": str(p.get("value", "")).strip(),
            "Footprint": str(p.get("footprint", "")).strip(),
            "LCSC Part #": str(p.get("lcsc", "")).strip(),
            "DNP": "DNP" if p.get("dnp") else "",
            "Side": sides.get(ref, ""),
        }
        for ref, p in _iter_parts(data)
    ]


def resolve_pin_legends(design_path: Path) -> dict[str, dict[str, str]]:
    """Returns ref -> pad -> silkscreen label: part labels and pin labels set in the library blocks."""
    data = load_design(design_path)
    rules = schema_views(data)["rules"]
    out: dict[str, dict[str, str]] = {}
    for ref, part in _iter_parts(data):
        raw_po = {**part.get("legends", {}), **part.get("pinouts", {})}
        pout = {str(k): str(v) for k, v in raw_po.items()}
        ovr = rules.get(ref, {}).get("legends")
        if isinstance(ovr, list):
            pout = {k: pout[k] for k in ovr if k in pout}
        elif isinstance(ovr, dict):
            pout.update({str(k): str(v) for k, v in ovr.items()})
        if pout:
            out[ref] = pout
    return out


def resolve_pin_groups(data: dict) -> dict[tuple[str, str], list[str]]:
    """Returns (ref, alias) -> [pad, ...] expansions from [pinouts] or parts[].pin_groups."""
    pinouts_sec = data.get("pinouts", {})
    out: dict[tuple[str, str], list[str]] = {}
    for ref, part in _iter_parts(data):
        grps = pinouts_sec.get(ref, {}).get("pin_groups") or part.get("pin_groups", {})
        for grp, pads in grps.items():
            out[ref, str(grp)] = [str(x) for x in pads]
    return out


def resolve_ic_pins(data: dict) -> dict[str, dict[str, dict[str, str]]]:
    """Returns ref -> pad -> {signal, role, target} from [pinouts] or parts[].pins."""
    pinouts_sec = data.get("pinouts", {})
    out: dict[str, dict[str, dict[str, str]]] = {}
    for ref, part in _iter_parts(data):
        pins = pinouts_sec.get(ref, {}).get("pins") or part.get("pins")
        if pins:
            out[ref] = {
                str(pad): {k: str(v) for k, v in spec.items()}
                for pad, spec in pins.items()
            }
    return out


def supply_rules(data: dict) -> list[dict]:
    """Returns supply_filter and forbid_net rules."""
    return [
        {"name": rname, **r}
        for rname, r in _iter_rules(data)
        if r.get("type") in ("supply_filter", "forbid_net")
    ]


def edge_strips(data: dict) -> list[dict]:
    """Returns edge_strip rules: board-edge bands reserved on every copper layer."""
    out = [
        {"name": rname, **r}
        for rname, r in _iter_rules(data)
        if r.get("type") == "edge_strip"
    ]
    for s in out:
        if (
            str(s["strip_edge"]).upper() not in ("N", "S", "E", "W")
            or float(s["depth_mm"]) <= 0.0
        ):
            raise ValueError(
                f"edge_strip {s['name']!r}: needs strip_edge in N/S/E/W and depth_mm > 0"
            )
    return out


def board_geometry(data: dict) -> dict:
    """Returns normalized origin, size, regions, and copper layers from [board]; fails closed."""
    brd = data.get("board") or data["floorplan"]["board"]
    x0, y0 = (float(v) for v in brd["origin_mm"])
    w, h = (float(brd["width_mm"]), float(brd["height_mm"]))
    regions = {
        k: (x0 + float(xy[0]), y0 + float(xy[1]))
        for k, xy in brd.get("regions", {}).items()
    }
    regions.setdefault("CENTER", (x0 + w * 0.5, y0 + h * 0.5))
    if isinstance(brd.get("layer"), dict):
        ordered = sorted(
            brd["layer"].items(), key=lambda kv: int(kv[1].get("order", 0))
        )
        layers = [k for k, v in ordered if "type" in v]
    else:
        layers = [s["layer"] for s in brd.get("stackup", ()) if "layer" in s] or list(
            brd["layers"]
        )
    return {
        "x0": x0,
        "y0": y0,
        "w": w,
        "h": h,
        "x1": x0 + w,
        "y1": y0 + h,
        "regions": regions,
        "layers": layers,
    }


import re as _re


def split_pin_token(pin_tok: str) -> str:
    """Strips optional trailing (SignalName) suffix from a net pin token."""
    m = _re.search("\\(([^)]+)\\)$", pin_tok)
    return pin_tok[: m.start()] if m else pin_tok


def apply_jlcpcb_board_rules(board, fab: dict[str, float]) -> None:
    """Applies [board.fab_rules] manufacturing limits directly to board DesignSettings."""
    import pcbnew

    ds = board.GetDesignSettings()
    ds.m_TrackMinWidth = pcbnew.FromMM(fab["min_track_mm"])
    ds.m_ViasMinSize = pcbnew.FromMM(fab["min_via_dia_mm"])
    ds.m_ViasMinDrill = pcbnew.FromMM(fab["min_via_drill_mm"])
    ds.m_MinThroughHole = pcbnew.FromMM(fab["min_via_drill_mm"])
    ds.m_ViasMinAnnularWidth = pcbnew.FromMM(fab["min_annular_mm"])
    ds.m_HoleClearance = pcbnew.FromMM(fab["hole_clearance_mm"])
    ds.m_HoleToHoleMin = pcbnew.FromMM(fab["hole_to_hole_mm"])
    ds.m_CopperEdgeClearance = pcbnew.FromMM(fab["edge_clearance_mm"])


def silkscreen_refs(data: dict) -> set[str]:
    """Resolves designators requiring silkscreen reference labels from [rules] and [exceptions]."""
    all_m, _ = resolve_macros(data)
    skip_exc = exception_refs(data=data, tag="silkscreen", kind="skip")
    parts = dict(_iter_parts(data))
    vis: dict[str, bool] = {ref: ref not in skip_exc for ref in parts}
    for _, r in _iter_rules(data):
        if "silkscreen" not in r:
            continue
        flag = bool(r["silkscreen"])
        ap = r.get("applies_to")
        if isinstance(ap, dict) and "footprint_prefix" in ap:
            pfxs = tuple(str(x) for x in ap["footprint_prefix"])
            for ref, pdef in parts.items():
                if ref not in skip_exc and str(pdef.get("footprint", "")).startswith(
                    pfxs
                ):
                    vis[ref] = flag
        elif isinstance(ap, list):
            for tgt in ap:
                for ref in all_m.get(tgt, [tgt]):
                    if ref in vis and ref not in skip_exc:
                        vis[ref] = flag
    return {ref for ref, show in vis.items() if show}


def corner_marks(data: dict) -> list[dict[str, float]]:
    """Returns corner_marks rule specs from [rules]."""
    return [
        {"length_mm": float(r["length_mm"]), "width_mm": float(r["width_mm"])}
        for _, r in _iter_rules(data)
        if r.get("type") == "corner_mark"
    ]
