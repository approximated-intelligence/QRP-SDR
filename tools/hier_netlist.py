"""Hierarchical netlist compiler for the parts and blocks library in src/library.

One namespace of parts. A part is one of:
    leaf        an orderable part: value, footprint, lcsc. Anything that is not a two-pin passive has a
                [pins] table, pad = [datasheet name, KiCad electrical type], listing every pad once.
    supply      supply = true: a virtual part with one global pin. Every connection to it shares one net
                named after the supply (Dirichlet: the potential is fixed). It drives power_in pins.
    no_connect  no_connect = true: a virtual part that gives every connection its own pin, so NC pins are
                never joined (Neumann: no current flows through the pin).
    block       a reusable circuit, one file each:
                    description = "..."
                    [ports]      IN = "what it is"   the block's own connection points, described
                    [junctions]  sk1 = "what it is"  named points inside the block (KiCad local labels)
                    REF = "<part>"                   one line per part or sub-block used
                    [REF]                            optional pin table of a used part:
                    <pin name> = "<point>"           one connection per line
                    [chains]     name = ["<point>", "R1", "this.sk1", "C2", "<point>"]
A point is OWNER.NAME: a pin of a used part (U1.OUT), a port of a used sub-block (i.OUT), or this.NAME for
the block's own ports and junctions, or global.NAME for a supply or for NC. A chain runs from point to
point through two-pin parts (entered at their first pad, left at their second) and this.NAME points. Statements that agree collapse; a pin tied to two supplies, or connected and global.NC, is an error.
Every pin of every part used must be connected or NC, every port must be used, every junction must join at
least two pins; this is checked per block, so each block is valid on its own.
Flattening follows KiCad: refs per sheet (sheet*step+n) or flat; a net is named by its supply, else by the
shallowest port on it (/<path>/<PORT>), else by a junction (/<path>/<junction>), else /<path>/Net-(<REF>-Pad<N>).
Compile state lives in an explicit Graph record that is passed around, never in module globals.
"""

import re
from itertools import pairwise
from typing import NamedTuple

AUTO_LEVEL = 1000000
JUNCTION_LEVEL = AUTO_LEVEL - 1
SUPPLY_LEVEL = -1
SELF = "this"
GLOBAL = "global"
RESERVED_BLOCK_KEYS: frozenset[str] = frozenset(
    {
        "description",
        "ports",
        "junctions",
        "chains",
        "silkscreen",
        "legends",
        "pinouts",
        "macros",
        "rules",
        "underside",
        "_src_path",
        "_src_line",
    }
)
SUB_BLOCK_RE = "^[a-z][a-z0-9_]*$"
PIN_TYPES: frozenset[str] = frozenset(
    {
        "input",
        "output",
        "bidirectional",
        "tri_state",
        "passive",
        "free",
        "unspecified",
        "power_in",
        "power_out",
        "open_collector",
        "open_emitter",
        "no_connect",
    }
)


def _seq(n: int) -> tuple[str, ...]:
    return tuple(str(i) for i in range(1, n + 1))


_STD_FOOTPRINT_PADS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("^Inductor_SMD:L_CommonMode", _seq(4)),
    ("^(Resistor_SMD|Capacitor_SMD|Inductor_SMD|LED_SMD|Diode_SMD):", _seq(2)),
    ("^TestPoint:", _seq(1)),
    ("^MountingHole:.*_Pad", _seq(1)),
    ("^MountingHole:", ()),
    ("^Package_TO_SOT_SMD:SOT-23$", _seq(3)),
    ("^Package_TO_SOT_SMD:(SOT-23-5|SOT-353_SC-70-5)$", _seq(5)),
    ("^Package_TO_SOT_SMD:SOT-23-6$", _seq(6)),
    ("^Oscillator:.*-4Pin_", _seq(4)),
)
_IC_PIN_COUNT_RE = "^Package_[A-Z_]+:[A-Za-z_]*?-(?P<n>[0-9]+)(?P<ep>-1EP)?_"
_HEADER_PIN_COUNT_RE = (
    "^Connector_PinHeader_[0-9.]+mm:PinHeader_(?P<r>[0-9])x(?P<c>[0-9]+)_"
)


def footprint_pads(*, footprint: str, custom_fps: dict) -> tuple[str, ...]:
    """Returns the pad numbers of a footprint; raises LookupError when the footprint name alone cannot tell."""
    if footprint in custom_fps:
        return tuple(str(k) for k in custom_fps[footprint]["pads"])
    for pat, pads in _STD_FOOTPRINT_PADS:
        if re.search(pat, footprint):
            return pads
    m_ic = re.search(_IC_PIN_COUNT_RE, footprint)
    if m_ic:
        return _seq(int(m_ic["n"]) + (1 if m_ic["ep"] else 0))
    m_hdr = re.search(_HEADER_PIN_COUNT_RE, footprint)
    if m_hdr:
        return _seq(int(m_hdr["r"]) * int(m_hdr["c"]))
    raise LookupError(footprint)


class FlatNetlist(NamedTuple):
    """Compiled board: parts by board ref (with pin_names and pin_types per pad), nets by KiCad name."""

    parts: dict[str, dict]
    nets: dict[str, list[str]]
    ref_of: dict[str, str]
    instance_refs: dict[str, list[str]]
    no_connects: list[str]
    supplies: dict[str, dict]
    port_types: dict[str, list[str]]
    instance_blocks: dict[str, str]
    macros: dict[str, dict]
    rules: dict[str, dict]
    pinouts: dict[str, dict]
    point_nets: dict[str, str]


class PinDecl(NamedTuple):
    """One declared IC pin while compiling: its target is a board point, a net node, or empty (own net)."""

    ref: str
    pad: str
    signal: str
    role: str
    point: str
    node: int


class Graph(NamedTuple):
    """Compile state: union-find over net nodes plus everything collected while expanding blocks."""

    parent: list[int]
    names: list[list[tuple[int, str]]]
    supply_node: dict[str, int]
    pins: list[tuple[str, str, int]]
    parts: dict[str, dict]
    ref_of: dict[str, str]
    instance_refs: dict[str, list[str]]
    counters: dict[str, int]
    no_connects: list[str]
    port_types: dict[str, list[str]]
    instance_blocks: dict[str, str]
    label_overrides: dict[str, str]
    macros: dict[str, dict]
    macro_of: dict[str, str]
    rules: dict[str, dict]
    pin_decls: list[PinDecl]
    point_nodes: dict[str, int]
    errors: list[str]


class Cfg(NamedTuple):
    defs: dict
    custom_fps: dict
    mode: str
    step: int


def new_graph() -> Graph:
    return Graph(
        parent=[],
        names=[],
        supply_node={},
        pins=[],
        parts={},
        ref_of={},
        instance_refs={},
        counters={},
        no_connects=[],
        port_types={},
        instance_blocks={},
        label_overrides={},
        macros={},
        macro_of={},
        rules={},
        pin_decls=[],
        point_nodes={},
        errors=[],
    )


def kind_of(defn: dict) -> str:
    """Returns "supply", "no_connect", "leaf" (has a footprint) or "block"."""
    if defn.get("supply"):
        return "supply"
    if defn.get("no_connect"):
        return "no_connect"
    return "leaf" if "footprint" in defn else "block"


def make_cfg(*, defs: dict, custom_fps: dict, annotation: dict) -> Cfg:
    """Validates [project.annotation] (mode sheet|flat, step) and the part definitions fail-closed."""
    bad = sorted(
        (
            n
            for n, d in defs.items()
            if kind_of(dict(d)) in ("supply", "no_connect")
            and (not re.fullmatch("[A-Z][A-Z0-9_]*", n))
        )
    )
    if bad:
        raise ValueError(f"supply and NC names must be upper case identifiers: {bad}")
    codes = sorted(
        (
            (str(d["lcsc"]), name)
            for name, d in defs.items()
            if kind_of(dict(d)) == "leaf" and d.get("lcsc")
        )
    )
    shared = sorted({c for (c, _), (d, _) in pairwise(codes) if c == d})
    if shared:
        raise ValueError(
            f"leaf parts share an LCSC code (one code is one physical part): {shared}"
        )
    mode = str(annotation.get("mode", "sheet"))
    step = int(annotation.get("step", 100))
    match mode:
        case "sheet" | "flat":
            return Cfg(defs=defs, custom_fps=custom_fps, mode=mode, step=step)
        case _:
            raise ValueError(
                f"[project.annotation] mode must be 'sheet' or 'flat', got {mode!r}"
            )


def node_new(*, g: Graph, level: int, name: str) -> int:
    """Creates a net node; an empty name marks an anonymous node."""
    g.parent.append(len(g.parent))
    g.names.append([(level, name)] if name else [])
    return len(g.parent) - 1


def node_find(*, g: Graph, a: int) -> int:
    while g.parent[a] != a:
        g.parent[a] = g.parent[g.parent[a]]
        a = g.parent[a]
    return a


def node_union(*, g: Graph, a: int, b: int) -> int:
    ra, rb = (node_find(g=g, a=a), node_find(g=g, a=b))
    if ra != rb:
        g.parent[rb] = ra
        g.names[ra].extend(g.names[rb])
        g.names[rb].clear()
    return ra


def supply(*, g: Graph, name: str) -> int:
    if name not in g.supply_node:
        g.supply_node[name] = node_new(g=g, level=SUPPLY_LEVEL, name=name)
    return g.supply_node[name]


def annotate(*, g: Graph, cfg: Cfg, prefix: str, sheet: int, idx: int) -> str:
    """Board ref for the idx-th part with this prefix on this sheet (sheet*step+idx, or a flat counter)."""
    match cfg.mode:
        case "sheet":
            if idx >= cfg.step:
                raise ValueError(
                    f"sheet {sheet} has more than {cfg.step - 1} {prefix} parts; raise annotation step"
                )
            return f"{prefix}{sheet * cfg.step + idx}"
        case _:
            g.counters[prefix] = g.counters.get(prefix, 0) + 1
            return f"{prefix}{g.counters[prefix]}"


class Pins(NamedTuple):
    """Pin interface of one used part: pads (leaf) or .PORT keys (block), names, types, pads usable by number."""

    pads: tuple[str, ...]
    names: dict[str, tuple[str, ...]]
    types: dict[str, str]
    numbered: frozenset[str]
    has_table: bool


def table_pins(*, where: str, name: str, table: dict, fp_pads: tuple[str, ...]) -> Pins:
    """Reads a [pins] table; every footprint pad must appear exactly once with a datasheet name and a KiCad type."""
    pads = tuple(str(k) for k in table)
    if fp_pads and set(pads) != set(fp_pads):
        missing = sorted(set(fp_pads) - set(pads))
        extra = sorted(set(pads) - set(fp_pads))
        raise ValueError(
            f"{where}: {name} [pins] must list every footprint pad once: missing {missing}, unknown {extra}"
        )
    names: dict[str, tuple[str, ...]] = {}
    types: dict[str, str] = {}
    pad_name: dict[str, str] = {}
    for pad, row in table.items():
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(
                f"{where}: {name} pin {pad} must be [name, type], got {row!r}"
            )
        pin_name, pin_type = (str(row[0]), str(row[1]))
        if pin_type not in PIN_TYPES:
            raise ValueError(
                f"{where}: {name} pin {pad} has type {pin_type!r}; use one of {sorted(PIN_TYPES)}"
            )
        names[pin_name] = (*names.get(pin_name, ()), str(pad))
        types[str(pad)] = pin_type
        pad_name[str(pad)] = pin_name
    clash = sorted((n for n, own in names.items() if n in pads and own != (n,)))
    if clash:
        raise ValueError(
            f"{where}: {name} pin names {clash} are also numbers of other pads"
        )
    numbered = frozenset(
        p for p in pads if len(names[pad_name[p]]) > 1 or pad_name[p] == p
    )
    return Pins(pads=pads, names=names, types=types, numbered=numbered, has_table=True)


def leaf_pins(*, cfg: Cfg, where: str, name: str, defn: dict) -> Pins:
    """Pins of a leaf part: its [pins] table, else its footprint's pads (all passive, usable by number)."""
    fp = str(defn["footprint"])
    try:
        fp_pads = footprint_pads(footprint=fp, custom_fps=cfg.custom_fps)
    except LookupError:
        fp_pads = ()
    if "pins" in defn:
        return table_pins(
            where=where, name=name, table=dict(defn["pins"]), fp_pads=fp_pads
        )
    if not fp_pads and (not fp.startswith("MountingHole:")):
        raise ValueError(
            f"{where}: cannot infer pads of {name} ({fp!r}); add a [pins] table to its definition"
        )
    return Pins(
        pads=fp_pads,
        names={},
        types=dict.fromkeys(fp_pads, "passive"),
        numbered=frozenset(fp_pads),
        has_table=False,
    )


class Scope(NamedTuple):
    """Binding context of one block instance; pin keys are (ref, pad) for leaves and (ref, .PORT) for blocks."""

    where: str
    path: tuple[str, ...]
    pins_of: dict[str, Pins]
    node_of: dict[tuple[str, str], int]
    own_ports: dict[str, int]
    junctions: dict[str, int]
    junction_uses: dict[str, int]
    touched: set[tuple[str, str]]
    nc: set[tuple[str, str]]
    ports_used: set[str]


class Point(NamedTuple):
    """A resolved chain or table point: kind is "pins", "node", "supply" or "nc"."""

    kind: str
    keys: tuple[tuple[str, str], ...]
    node: int
    name: str


def pin_keys(
    *, scope: Scope, ref: str, pin: str, ctx: str
) -> tuple[tuple[str, str], ...]:
    """Resolves a pin of a used part: a datasheet name (all pads of that name), a pad number, or a port."""
    if ref not in scope.pins_of:
        raise ValueError(f"{scope.where}: {ctx}: {ref!r} is not a part of this block")
    p = scope.pins_of[ref]
    if pin in p.names:
        return tuple((ref, pad) for pad in p.names[pin])
    if pin in p.numbered:
        return ((ref, pin),)
    if pin in p.pads:
        named = sorted((n for n, pads in p.names.items() if pin in pads))
        raise ValueError(
            f"{scope.where}: {ctx}: write pad {pin} of {ref} by its pin name {named}"
        )
    raise ValueError(f"{scope.where}: {ctx}: {ref} has no pin {pin!r}")


def resolve(*, g: Graph, cfg: Cfg, scope: Scope, tok: str, ctx: str) -> Point:
    """Resolves one point of a connection or chain."""
    tok = tok.strip()
    if "." in tok:
        owner, pin = tok.split(".", 1)
        if owner == GLOBAL:
            match (
                kind_of(dict(cfg.defs.get(pin, {}))) if pin in cfg.defs else "unknown"
            ):
                case "supply":
                    return Point(
                        kind="supply", keys=(), node=supply(g=g, name=pin), name=tok
                    )
                case "no_connect":
                    return Point(kind="nc", keys=(), node=-1, name=tok)
                case _:
                    raise ValueError(
                        f"{scope.where}: {ctx}: {tok!r}: {pin!r} is not a supply or NC declared in the parts library"
                    )
        if owner == SELF:
            if pin in scope.junctions:
                return Point(kind="node", keys=(), node=scope.junctions[pin], name=tok)
            if pin not in scope.own_ports:
                raise ValueError(
                    f"{scope.where}: {ctx}: {tok!r} is neither a declared port nor a declared junction"
                )
            scope.ports_used.add(pin)
            return Point(kind="node", keys=(), node=scope.own_ports[pin], name=tok)
        keys = pin_keys(scope=scope, ref=owner, pin=pin, ctx=ctx)
        return Point(kind="pins", keys=keys, node=scope.node_of[keys[0]], name=tok)
    raise ValueError(
        f"{scope.where}: {ctx}: {tok!r} is not REF.PIN, this.NAME or global.NAME"
    )


def join(*, g: Graph, scope: Scope, a: Point, b: Point, ctx: str) -> None:
    """Puts two points on one net, or marks pins NC."""
    match (a.kind, b.kind):
        case ["nc", "pins"] | ["pins", "nc"]:
            keys = a.keys if a.kind == "pins" else b.keys
            scope.nc.update(keys)
            g.no_connects.extend(
                (
                    path_name(
                        path=scope.path,
                        ref=r,
                        pin=pin_name(pins=scope.pins_of[r], pad=p),
                    )
                    for r, p in keys
                )
            )
        case ["nc", _] | [_, "nc"]:
            raise ValueError(f"{scope.where}: {ctx}: only pins can be NC")
        case _:
            for pt in (a, b):
                scope.touched.update(pt.keys)
                local = pt.name.removeprefix(f"{SELF}.")
                if pt.kind == "node" and local in scope.junctions:
                    scope.junction_uses[local] = scope.junction_uses.get(local, 0) + 1
            for key in (*a.keys, *b.keys):
                node_union(g=g, a=a.node, b=scope.node_of[key])
            node_union(g=g, a=a.node, b=b.node)


def pin_name(*, pins: Pins, pad: str) -> str:
    """Datasheet name of a pad (or the port name of a sub-block key); the pad number if it has none."""
    return next(
        (n for n, pads in pins.names.items() if pad in pads), pad.removeprefix(".")
    )


def path_name(*, path: tuple[str, ...], ref: str, pin: str) -> str:
    """Readable pin address: /a/b/REF.PIN, or REF.PIN in the top block."""
    return f"/{'/'.join(path)}/{ref}.{pin}" if path else f"{ref}.{pin}"


def described(*, where: str, block: dict, key: str) -> dict[str, str]:
    """Reads [ports] or [junctions]: name = "one-line description"."""
    table = block.get(key, {})
    if not isinstance(table, dict) or not all(
        isinstance(v, str) for v in table.values()
    ):
        raise ValueError(
            f"{where}: [{key}] maps each name to a one-line description, got {table!r}"
        )
    return {str(k): str(v) for k, v in table.items()}


def place(
    *,
    g: Graph,
    cfg: Cfg,
    block: dict,
    path: tuple[str, ...],
    where: str,
    stack: tuple[str, ...],
) -> Scope:
    """Annotates leaf parts, expands sub-blocks, and creates one node per pin; the root block is sheet 0."""
    sheet = g.counters.get("_sheet", 0) + 1 if path else 0
    g.counters["_sheet"] = max(sheet, g.counters.get("_sheet", 0))
    inst_key = "/".join(path)
    g.instance_refs[inst_key] = []
    per_prefix: dict[str, int] = {}
    declared = described(where=where, block=block, key="ports")
    junctions = described(where=where, block=block, key="junctions")
    both = sorted(set(declared) & set(junctions))
    if both:
        raise ValueError(f"{where}: names are both a port and a junction: {both}")
    scope = Scope(
        where=where,
        path=path,
        pins_of={},
        node_of={},
        own_ports={
            p: node_new(g=g, level=len(path), name=f"/{inst_key}/{p}") for p in declared
        },
        junctions={
            j: node_new(g=g, level=JUNCTION_LEVEL, name=f"/{inst_key}/{j}")
            for j in junctions
        },
        junction_uses={},
        touched=set(),
        nc=set(),
        ports_used=set(),
    )
    uses = {k: v for k, v in block.items() if k not in RESERVED_BLOCK_KEYS}
    for ref, use in uses.items():
        name = str(use) if isinstance(use, str) else str(dict(use).get("part", ""))
        if not name:
            raise ValueError(
                f'{where}: {ref} must be REF = "<part>" or a table with part = "<part>"'
            )
        if name not in cfg.defs:
            raise ValueError(f"{where}: {ref} uses unknown part {name!r}")
        defn = dict(cfg.defs[name])
        match kind_of(defn):
            case "supply" | "no_connect":
                raise ValueError(
                    f"{where}: {ref} uses {name!r}, which is connected to by name, not placed"
                )
            case "leaf":
                prefix = re.match("^[A-Z]+", ref)
                if not prefix:
                    raise ValueError(
                        f"{where}: part ref {ref!r} must start with an upper-case KiCad prefix (R, C, U, ...)"
                    )
                per_prefix[prefix.group(0)] = per_prefix.get(prefix.group(0), 0) + 1
                gref = annotate(
                    g=g,
                    cfg=cfg,
                    prefix=prefix.group(0),
                    sheet=sheet,
                    idx=per_prefix[prefix.group(0)],
                )
                pins = leaf_pins(cfg=cfg, where=where, name=name, defn=defn)
                scope.pins_of[ref] = pins
                for pad in pins.pads:
                    scope.node_of[ref, pad] = node_new(
                        g=g,
                        level=AUTO_LEVEL,
                        name=f"/{inst_key}/Net-({gref}-Pad{pad})"
                        if inst_key
                        else f"Net-({gref}-Pad{pad})",
                    )
                    g.pins.append((gref, pad, scope.node_of[ref, pad]))
                g.ref_of[f"{inst_key}/{ref}" if inst_key else ref] = gref
                g.instance_refs[inst_key].append(gref)
                pin_names = {p: n for n, pads in pins.names.items() for p in pads}
                g.parts[gref] = {
                    **{k: v for k, v in defn.items() if k != "pins"},
                    "part": name,
                    "pin_names": {p: pin_names.get(p, p) for p in pins.pads},
                    "pin_types": dict(pins.types),
                    "_path": f"/{inst_key}",
                    "_local_ref": ref,
                    **(
                        {"pinouts": dict(block["silkscreen"][ref])}
                        if ref in block.get("silkscreen", {})
                        else {}
                    ),
                    **(
                        {"legends": {pins.pads[0]: block["legends"][ref]}}
                        if ref in block.get("legends", {})
                        else {}
                    ),
                    **(
                        {"underside": block["underside"][ref]}
                        if ref in block.get("underside", {})
                        else {}
                    ),
                }
            case _:
                if not re.fullmatch(SUB_BLOCK_RE, ref) or ref in (SELF, GLOBAL):
                    raise ValueError(
                        f"{where}: sub-block ref {ref!r} must be a lower-case name other than this and global"
                    )
                ports = expand(g=g, cfg=cfg, name=name, path=(*path, ref), stack=stack)
                g.label_overrides.update(
                    flat_labels(
                        prefix="/".join((*path, ref)),
                        labels=dict(block.get("legends", {}).get(ref, {})),
                    )
                )
                scope.pins_of[ref] = Pins(
                    pads=tuple("." + p for p in ports),
                    names={p: ("." + p,) for p in ports},
                    types={"." + p: "/".join(t) for p, (_, t) in ports.items()},
                    numbered=frozenset(),
                    has_table=True,
                )
                scope.node_of.update({(ref, "." + p): n for p, (n, _) in ports.items()})
                g.instance_refs[inst_key].extend(
                    g.instance_refs["/".join((*path, ref))]
                )
    return scope


def chain_links(
    *, g: Graph, cfg: Cfg, scope: Scope, chain: str, toks: list, seen: dict[str, str]
) -> None:
    """Walks one chain: point, then two-pin parts and this.NAME points, then a point."""
    ctx = f"chain {chain}"
    if len(toks) < 2 or not all(isinstance(t, str) for t in toks):
        raise ValueError(
            f"{scope.where}: {ctx} must list at least two points as strings, got {toks!r}"
        )
    prev = resolve(g=g, cfg=cfg, scope=scope, tok=toks[0], ctx=ctx)
    for tok in toks[1:-1]:
        if tok.startswith(f"{SELF}."):
            here = resolve(g=g, cfg=cfg, scope=scope, tok=tok, ctx=ctx)
            join(g=g, scope=scope, a=prev, b=here, ctx=ctx)
            prev = here
            continue
        p = scope.pins_of.get(tok)
        if p is None or p.has_table or len(p.pads) != 2:
            raise ValueError(
                f"{scope.where}: {ctx}: {tok!r} in the middle of a chain must be a two-pin part or this.NAME"
            )
        if tok in seen:
            raise ValueError(
                f"{scope.where}: {tok} sits in the middle of two chains: {seen[tok]} and {chain}"
            )
        seen[tok] = chain
        first, second = (
            Point(
                kind="pins",
                keys=((tok, pad),),
                node=scope.node_of[tok, pad],
                name=f"{tok}.{pad}",
            )
            for pad in p.pads
        )
        join(g=g, scope=scope, a=prev, b=first, ctx=ctx)
        prev = second
    join(
        g=g,
        scope=scope,
        a=prev,
        b=resolve(g=g, cfg=cfg, scope=scope, tok=toks[-1], ctx=ctx),
        ctx=ctx,
    )


def connect(*, g: Graph, cfg: Cfg, scope: Scope, block: dict) -> None:
    """Applies every pin-table line and every chain of the block."""
    uses = {k: v for k, v in block.items() if k not in RESERVED_BLOCK_KEYS}
    for ref, use in uses.items():
        if isinstance(use, str):
            continue
        for pin, target in dict(use).items():
            if pin == "part":
                continue
            ctx = f"[{ref}] {pin}"
            if not isinstance(target, str):
                raise TypeError(
                    f"{scope.where}: {ctx} must be one point, got {target!r}"
                )
            here = Point(
                kind="pins",
                keys=(keys := pin_keys(scope=scope, ref=ref, pin=pin, ctx=ctx)),
                node=scope.node_of[keys[0]],
                name=f"{ref}.{pin}",
            )
            there = resolve(g=g, cfg=cfg, scope=scope, tok=target, ctx=ctx)
            join(g=g, scope=scope, a=here, b=there, ctx=ctx)
    chains = block.get("chains", {})
    if not isinstance(chains, dict):
        raise TypeError(
            f"{scope.where}: [chains] maps chain names to lists of points, got {chains!r}"
        )
    seen: dict[str, str] = {}
    for chain, toks in chains.items():
        chain_links(
            g=g, cfg=cfg, scope=scope, chain=str(chain), toks=list(toks), seen=seen
        )


def expand(
    *, g: Graph, cfg: Cfg, name: str, path: tuple[str, ...], stack: tuple[str, ...]
) -> dict[str, tuple[int, list[str]]]:
    """Expands one block instance recursively; returns, per port, its net node and the types of the pins on it inside."""
    try:
        block = dict(cfg.defs[name])
        src_loc = (
            f"{block['_src_path']}:{block.get('_src_line', 1)}: "
            if "_src_path" in block
            else ""
        )
        inst_label = "/" + "/".join(path) if path else "/"
        where = f"{src_loc}{inst_label} ({name})"
        if name in stack:
            raise ValueError(f"cyclic block nesting: {' -> '.join((*stack, name))}")
        g.instance_blocks["/" + "/".join(path)] = name
        scope = place(
            g=g, cfg=cfg, block=block, path=path, where=where, stack=(*stack, name)
        )
        connect(g=g, cfg=cfg, scope=scope, block=block)
        unused = sorted(set(scope.own_ports) - scope.ports_used)
        if unused:
            raise ValueError(f"{where}: declared ports never used: {unused}")
        lonely = sorted(j for j in scope.junctions if scope.junction_uses.get(j, 0) < 2)
        if lonely:
            raise ValueError(
                f"{where}: junctions must be used by at least two connections: {lonely}"
            )
        both = sorted((f"{r}.{p}" for r, p in scope.nc & scope.touched))
        if both:
            raise ValueError(f"{where}: pins both connected and NC: {both}")
        loose = sorted(
            (
                f"{r}.{p.removeprefix('.')}"
                for r, pins in scope.pins_of.items()
                for p in pins.pads
                if (r, p) not in scope.touched | scope.nc
            )
        )
        if loose:
            raise ValueError(f"{where}: pins neither connected nor NC: {loose}")
        inside_nc = sorted(
            (
                f"{r}.{p}"
                for r, p in scope.touched
                if scope.pins_of[r].types.get(p) == "no_connect"
            )
        )
        if inside_nc:
            raise ValueError(
                f"{where}: pins of type no_connect may only go to NC: {inside_nc}"
            )
        declare(g=g, scope=scope, block=block)
        inst = "/".join(path)
        g.point_nodes.update(
            {
                f"/{inst}/{p}" if inst else f"/{p}": n
                for p, n in {**scope.own_ports, **scope.junctions}.items()
            }
        )
        ports: dict[str, tuple[int, list[str]]] = {}
        for pname, node in scope.own_ports.items():
            root = node_find(g=g, a=node)
            types = sorted(
                {
                    scope.pins_of[r].types[p]
                    for (r, p), n in scope.node_of.items()
                    if node_find(g=g, a=n) == root
                }
            )
            ports[pname] = (node, types)
            g.port_types[f"/{'/'.join(path)}/{pname}"] = types
        return ports
    except ValueError as _err:
        g.errors.append(str(_err))
        return {}


def board_name(*, g: Graph, scope: Scope, sym: object) -> object:
    """Turns a symbol of a macro, rule or pin target into its board name (ref, REF.PAD, macro); walks lists
    and dicts; plain values pass through."""
    match sym:
        case list():
            return [board_name(g=g, scope=scope, sym=s) for s in sym]
        case dict():
            return {
                board_name(g=g, scope=scope, sym=k): board_name(g=g, scope=scope, sym=v)
                for k, v in sym.items()
            }
        case tuple() if type(sym).__name__ == "Sym":
            return sym_name(g=g, scope=scope, path=str(sym[0]))
    return sym


def sym_name(*, g: Graph, scope: Scope, path: str) -> str:
    inst = "/".join(scope.path)
    key = f"{inst}/{path}" if inst else path
    base, _, pad = key.partition(".")
    if not pad and key in g.ref_of:
        return g.ref_of[key]
    if not pad and key in g.macro_of:
        return g.macro_of[key]
    if pad and base in g.ref_of:
        return f"{g.ref_of[base]}.{pad}"
    head, _, pin = key.rpartition("/")
    if not pad and head in g.ref_of:
        names = g.parts[g.ref_of[head]]["pin_names"]
        pads = [p for p, n in names.items() if pin in (p, n)]
        if pads:
            return f"{g.ref_of[head]}.{pads[0]}"
    raise ValueError(f"{scope.where}: {path} names no part, pin or macro")


def declare(*, g: Graph, scope: Scope, block: dict) -> None:
    """Collects the block's macros, rules and IC pin declarations under board names. A rule is named by its
    block use (rx/mixer/place_u1); a macro keeps its own name, which must be unique on the board."""
    inst = "/".join(scope.path)
    for name, macro in dict(block.get("macros", {})).items():
        if name in g.macros:
            raise ValueError(
                f"{scope.where}: macro {name} is declared twice on the board"
            )
        g.macros[name] = {
            k: board_name(g=g, scope=scope, sym=v) for k, v in dict(macro).items()
        }
        g.macro_of[f"{inst}/{name}" if inst else name] = name
    for local, rule in dict(block.get("rules", {})).items():
        name = f"{inst}/{local}" if inst else local
        g.rules[name] = {
            k: board_name(g=g, scope=scope, sym=v) for k, v in dict(rule).items()
        }
    for ref, pins in dict(block.get("pinouts", {})).items():
        gref = g.ref_of[f"{inst}/{ref}" if inst else ref]
        for pin, decl in dict(pins).items():
            pads = scope.pins_of[ref].names.get(pin, (pin,))
            target = decl["target"]
            node = -1
            point = ""
            if type(target).__name__ == "Sym" and str(target[0]).startswith(SELF + "."):
                own = str(target[0]).removeprefix(SELF + ".")
                node = {**scope.own_ports, **scope.junctions}[own]
            elif target != "":
                point = str(board_name(g=g, scope=scope, sym=target))
            g.pin_decls.extend(
                PinDecl(
                    ref=gref,
                    pad=str(pad),
                    signal=str(decl["signal"]),
                    role=str(decl["role"]),
                    point=point,
                    node=node,
                )
                for pad in pads
            )


def pin_targets(*, g: Graph, nets: dict[str, list[str]]) -> dict[str, dict]:
    """IC pin declarations as ref -> {pins: pad -> {signal, role, target}}; the target is the given point,
    the net of the given port or junction, or else the pin's own net."""
    net_of = {tok: name for name, toks in nets.items() for tok in toks}
    out: dict[str, dict] = {}
    for d in g.pin_decls:
        if d.point:
            target = d.point
        elif d.node >= 0:
            target = min(g.names[node_find(g=g, a=d.node)])[1]
        else:
            target = net_of.get(f"{d.ref}.{d.pad}", "")
        out.setdefault(d.ref, {"pins": {}})["pins"][d.pad] = {
            "signal": d.signal,
            "role": d.role,
            "target": target,
        }
    return out


def collect_nets(*, g: Graph) -> dict[str, list[str]]:
    """Groups pins by union-find root; the lowest-level name wins (ties: first in sort order). Lone pads form no net."""
    members: dict[int, list[str]] = {}
    for gref, pad, node in g.pins:
        members.setdefault(node_find(g=g, a=node), []).append(f"{gref}.{pad}")
    nets: dict[str, list[str]] = {}
    for root, toks in members.items():
        supplies = sorted({n for lvl, n in g.names[root] if lvl == SUPPLY_LEVEL})
        if len(supplies) > 1:
            raise ValueError(f"supplies shorted together: {supplies} ({toks})")
        level, name = min(g.names[root])
        if level == AUTO_LEVEL and len(toks) == 1:
            continue
        nets[name] = sorted(toks)
    return nets


def name_probes(
    *, parts: dict[str, dict], nets: dict[str, list[str]]
) -> dict[str, dict]:
    """Leaf parts with probe = true (test points, touch pads) take the name of the net on their pad 1 as value."""
    net_of = {tok: name for name, toks in nets.items() for tok in toks}
    return {
        ref: {**p, "value": net_of[f"{ref}.1"]}
        if p.get("probe") and f"{ref}.1" in net_of
        else p
        for ref, p in parts.items()
    }


def flat_labels(*, prefix: str, labels: dict) -> dict[str, str]:
    """Flattens a sub-block's silkscreen labels {REF: text, sub: {REF: text}} into instance-path keys."""
    out: dict[str, str] = {}
    for key, val in labels.items():
        if isinstance(val, dict):
            out.update(flat_labels(prefix=f"{prefix}/{key}", labels=val))
        else:
            out[f"{prefix}/{key}"] = str(val)
    return out


def apply_labels(*, g: Graph) -> None:
    """Sets the part labels that a parent block gives to parts inside its sub-blocks; the parent wins."""
    for key, text in g.label_overrides.items():
        if key not in g.ref_of:
            raise ValueError(f"silkscreen names an unknown part: /{key}")
        part = g.parts[g.ref_of[key]]
        part["legends"] = {next(iter(part["pin_names"])): text}


def compile_design(
    *, defs: dict, top: str, custom_fps: dict, annotation: dict
) -> FlatNetlist:
    """Expands the top block into a flat, KiCad-named netlist; the top block has no ports."""
    cfg = make_cfg(defs=defs, custom_fps=custom_fps, annotation=annotation)
    if top not in defs or kind_of(dict(defs[top])) != "block":
        raise ValueError(f"top block {top!r} is not a block definition")
    if dict(defs[top]).get("ports"):
        raise ValueError(f"top block {top!r} must not declare ports")
    g = new_graph()
    expand(g=g, cfg=cfg, name=top, path=(), stack=())
    if g.errors:
        unique_errs = list(dict.fromkeys(g.errors))
        raise ValueError(
            f"{len(unique_errs)} compile error(s):\n  " + "\n  ".join(unique_errs)
        )
    apply_labels(g=g)
    nets = collect_nets(g=g)
    return FlatNetlist(
        parts=name_probes(parts=g.parts, nets=nets),
        nets=nets,
        ref_of=g.ref_of,
        instance_refs=g.instance_refs,
        no_connects=sorted(g.no_connects),
        supplies={n: dict(d) for n, d in defs.items() if kind_of(dict(d)) == "supply"},
        port_types=g.port_types,
        instance_blocks=g.instance_blocks,
        macros=g.macros,
        rules=g.rules,
        pinouts=pin_targets(g=g, nets=nets),
        point_nets={
            key: min(g.names[node_find(g=g, a=node)])[1]
            for key, node in g.point_nodes.items()
        },
    )
