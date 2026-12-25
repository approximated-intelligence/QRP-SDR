"""Reads the part and block library in src/library with ast, never by importing or running it.

The result is one namespace of definitions, each a plain dict, in the form tools/hier_netlist.py compiles:

    part    {"description", "value", "footprint", "lcsc", ..., "pins": {pad number: [datasheet name, type]}}
    supply  {"description", "supply": True, "voltage"}        (an attribute of class global_)
    NC      {"description", "no_connect": True}                (global_.NC)
    block   {"description", "ports": {}, "junctions": {}, "chains": {name: [point, part, ..., point]},
             REF: "<part>" | {"part": "<part or block>", <pin or port>: "<point>", ...}}

Points come out as OWNER.NAME strings: this.NAME for the block's own ports and junctions, global.NAME for
supplies and NC, REF.<datasheet name or pad> for part pins, ref.PORT for sub-block ports.

Accepted statements, anything else is an error naming file and line:

    part files   from netlist_lang import ...; class NAME(<Part base>, <keywords>): PIN = Pin(number, type[, "name"])
                 class global_: NAME = Supply("...", voltage="...") | NAME = NoConnect("...")
    block files  from netlist_lang|parts|blocks import ...; __doc__ = "..."
                 NAME = Port("...") | Junction("...") | <Part>("...") | Chain("...", <operands>)
                 @description("...") class REF(<Part>): PIN = <point>
                 @description("...") class ref(SubBlock, block=<block>): PORT = <point>
                 NAME = Macro(<members>, domain=, emit=, susceptible=, cluster=) | Rule(<fields>)
                 <pin or point>.pinout("SIGNAL", Role.X[, target]) on a pin line or a part pin in a chain

Names must be defined before they are used, as in Python. A block definition also carries "pinouts"
({REF: {pad: {"signal", "role", "target"}}}), "macros" and "rules", each keyed by the local name.
"""

import ast
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

from netlist_lang import Domain, Underside

PART_BASES: frozenset[str] = frozenset({"Part", "TwoPin", "Probe", "Mechanical"})
PART_KEYWORDS: frozenset[str] = frozenset(
    {
        "value",
        "footprint",
        "lcsc",
        "pass_power",
        "spice_model",
        "spice_value",
        "category",
        "dnp",
        "probe",
        "underside",
    }
)
MACRO_KEYWORDS: frozenset[str] = frozenset({"domain", "emit", "susceptible", "cluster"})
IMPORT_SOURCES: frozenset[str] = frozenset({"netlist_lang", "parts", "blocks"})
SUPPLY_CLASS = "global_"
BASE_PINS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "TwoPin": MappingProxyType({"P1": "1", "P2": "2"}),
        "Probe": MappingProxyType({"P1": "1"}),
        "Mechanical": MappingProxyType({}),
    }
)


class Pins(NamedTuple):
    """How a part's Python pin names resolve: to a datasheet name (all its pads) or to one pad."""

    by_ident: dict[str, str]
    base: str
    first_pad: dict[str, str]


def fail(*, path: Path, node: ast.AST, msg: str) -> ValueError:
    return ValueError(f"{path}:{getattr(node, 'lineno', 0)}: {msg}")


def literal(*, path: Path, node: ast.AST, kind: type) -> str | int | bool:
    match node:
        case ast.Constant(value=str() | int() | bool() as value) if isinstance(
            value, kind
        ):
            return value
    raise fail(path=path, node=node, msg=f"expected a {kind.__name__} literal")


def call_of(node: ast.AST) -> tuple[str, list[ast.expr], dict[str, ast.expr]]:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return (node.func.id, node.args, {k.arg or "": k.value for k in node.keywords})
    return ("", [], {})


def decorators(
    *, path: Path, node: ast.ClassDef, allowed: set[str]
) -> dict[str, ast.Call]:
    """Returns a class's decorator calls by name: @description("..."), @annotate("..."), @silkscreen(...)."""
    out: dict[str, ast.Call] = {}
    for dec in node.decorator_list:
        name, _, _ = call_of(dec)
        if name not in allowed or name in out or (not isinstance(dec, ast.Call)):
            raise fail(
                path=path,
                node=dec,
                msg=f"{node.name}: decorators are {sorted(allowed)}, each at most once",
            )
        out[name] = dec
    return out


def label_of(node: ast.expr) -> tuple[ast.expr, ast.expr | None]:
    """Splits X.silkscreen("label") into X and the label node; anything else has no label."""
    value, calls = peel(node)
    if "pinout" in calls:
        return (node, None)
    return (value, calls["silkscreen"].args[0] if "silkscreen" in calls else None)


def peel(node: ast.expr) -> tuple[ast.expr, dict[str, ast.Call]]:
    """Splits X.silkscreen("label").pinout("SIG", Role.X) (either order, each at most once) into X and the calls."""
    calls: dict[str, ast.Call] = {}
    while (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and (node.func.attr in ("silkscreen", "pinout"))
        and (node.func.attr not in calls)
        and (not node.keywords)
    ):
        calls[node.func.attr] = node
        node = node.func.value
    return (node, calls)


def text_of(*, path: Path, dec: ast.Call) -> str:
    if len(dec.args) != 1 or dec.keywords:
        raise fail(path=path, node=dec, msg="expected one text argument")
    return str(literal(path=path, node=dec.args[0], kind=str))


def labels_of(*, path: Path, dec: ast.Call) -> dict:
    """Reads @silkscreen(REF="label", sub_block={"REF": "label"}, ...) into a nested dict."""
    if dec.args:
        raise fail(path=path, node=dec, msg='silkscreen takes REF="label" keywords')
    return {kw.arg or "": label_tree(path=path, node=kw.value) for kw in dec.keywords}


def label_tree(*, path: Path, node: ast.expr) -> str | dict:
    if not isinstance(node, ast.Dict):
        return str(literal(path=path, node=node, kind=str))
    out: dict = {}
    for key, val in zip(node.keys, node.values, strict=True):
        if key is None:
            raise fail(path=path, node=node, msg="no ** in silkscreen labels")
        out[str(literal(path=path, node=key, kind=str))] = label_tree(
            path=path, node=val
        )
    return out


def check_import(*, path: Path, node: ast.stmt) -> bool:
    if isinstance(node, ast.ImportFrom):
        if node.module not in IMPORT_SOURCES and (
            not str(node.module).startswith("parts.")
        ):
            raise fail(
                path=path, node=node, msg=f"import from {node.module!r} is not allowed"
            )
        return True
    return False


def pad_of(*, path: Path, node: ast.expr) -> str:
    """A pad number: an int, or a string for named pads such as "A1"."""
    is_int = isinstance(node, ast.Constant) and isinstance(node.value, int)
    return str(literal(path=path, node=node, kind=int if is_int else str))


def underside_of(*, path: Path, node: ast.expr) -> str:
    """Underside.X in a part header or a part use, as the member's value; plain strings are refused."""
    match node:
        case ast.Attribute(value=ast.Name(id="Underside"), attr=attr) if (
            attr in Underside.__members__
        ):
            return Underside[attr].value
    raise fail(
        path=path,
        node=node,
        msg=f"expected Underside.X, X one of {[u.name for u in Underside]}",
    )


def read_part_class(*, path: Path, node: ast.ClassDef) -> tuple[dict, Pins]:
    bases = [b.id for b in node.bases if isinstance(b, ast.Name)]
    if len(bases) != 1 or bases[0] not in PART_BASES:
        raise fail(
            path=path,
            node=node,
            msg=f"part {node.name} must derive from one of {sorted(PART_BASES)}",
        )
    defn: dict = {}
    decs = decorators(path=path, node=node, allowed={"description", "annotate"})
    if "description" in decs:
        defn["description"] = text_of(path=path, dec=decs["description"])
    if "annotate" in decs:
        defn["audit"] = text_of(path=path, dec=decs["annotate"])
    for kw in node.keywords:
        if kw.arg == "underside":
            defn["underside"] = underside_of(path=path, node=kw.value)
            continue
        if kw.arg not in PART_KEYWORDS:
            raise fail(path=path, node=kw, msg=f"unknown part keyword {kw.arg!r}")
        kind = bool if kw.arg in ("pass_power", "dnp", "probe") else str
        defn[kw.arg] = literal(path=path, node=kw.value, kind=kind)
    if bases[0] == "Part" and "underside" not in defn:
        raise fail(
            path=path,
            node=node,
            msg=f"part {node.name} needs underside=Underside.CLOSED, TIES or OPEN",
        )
    if not defn.get("footprint"):
        raise fail(path=path, node=node, msg=f"part {node.name} has no footprint")
    rows: list[tuple[str, str, str, str]] = []
    for stmt in node.body:
        if isinstance(stmt, ast.Pass):
            continue
        name, args, _ = (
            call_of(stmt.value) if isinstance(stmt, ast.Assign) else ("", [], {})
        )
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            raise fail(
                path=path,
                node=stmt,
                msg="a part body holds only Pin lines: pad, type and an optional datasheet name",
            )
        if (
            name != "Pin"
            or len(args) not in (2, 3)
            or (not isinstance(args[1], ast.Name))
        ):
            raise fail(
                path=path,
                node=stmt,
                msg="expected Pin with pad, type and an optional datasheet name",
            )
        ident = stmt.targets[0].id
        if any(r[0] == ident for r in rows):
            raise fail(
                path=path,
                node=stmt,
                msg=f"{node.name}.{ident} is listed twice; give its pads as one tuple",
            )
        dname = (
            str(literal(path=path, node=args[2], kind=str)) if len(args) == 3 else ident
        )
        pads = args[0].elts if isinstance(args[0], ast.Tuple) else [args[0]]
        rows.extend((ident, pad_of(path=path, node=p), dname, args[1].id) for p in pads)
    polarity: dict[str, str] = {}
    for stmt in node.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            for kw in stmt.value.keywords:
                match kw:
                    case ast.keyword(
                        arg="polarity",
                        value=ast.Attribute(
                            value=ast.Name(id="Polarity"),
                            attr="ANODE" | "CATHODE" as pol,
                        ),
                    ):
                        first = stmt.value.args[0]
                        polarity.update(
                            {
                                pad_of(path=path, node=p): pol.lower()
                                for p in (
                                    first.elts
                                    if isinstance(first, ast.Tuple)
                                    else [first]
                                )
                            }
                        )
                    case _:
                        raise fail(
                            path=path,
                            node=kw,
                            msg="Pin takes one keyword: polarity=Polarity.ANODE or Polarity.CATHODE",
                        )
    if polarity:
        defn["polarity"] = polarity
    by_ident: dict[str, str] = dict(BASE_PINS.get(bases[0], {}))
    if rows:
        defn["pins"] = {pad: [dname, kind] for _, pad, dname, kind in rows}
        if len(defn["pins"]) != len(rows):
            raise fail(path=path, node=node, msg=f"part {node.name} lists a pad twice")
        for ident, pad, dname, _ in rows:
            same_ident = [r for r in rows if r[0] == ident]
            if len({r[2] for r in same_ident}) != 1:
                raise fail(
                    path=path,
                    node=node,
                    msg=f"{node.name}.{ident} names two datasheet pins",
                )
            shared = [r for r in rows if r[2] == dname]
            by_ident[ident] = dname if len(same_ident) == len(shared) else pad
    first_pad = dict(BASE_PINS.get(bases[0], {}))
    for _, pad, dname, _ in reversed(rows):
        first_pad[dname] = pad
        first_pad[pad] = pad
    return (defn, Pins(by_ident=by_ident, base=bases[0], first_pad=first_pad))


def read_supplies(*, path: Path, node: ast.ClassDef) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for stmt in node.body:
        name, args, kws = (
            call_of(stmt.value) if isinstance(stmt, ast.Assign) else ("", [], {})
        )
        if not (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.targets[0], ast.Name)
            and args
        ):
            raise fail(
                path=path,
                node=stmt,
                msg="class global_ holds only Supply(...) and NoConnect(...)",
            )
        desc = literal(path=path, node=args[0], kind=str)
        match name:
            case "Supply":
                volt = literal(path=path, node=kws["voltage"], kind=str)
                out[stmt.targets[0].id] = {
                    "description": desc,
                    "supply": True,
                    "voltage": volt,
                }
            case "NoConnect":
                out[stmt.targets[0].id] = {"description": desc, "no_connect": True}
            case _:
                raise fail(
                    path=path, node=stmt, msg=f"unexpected {name}() in class global_"
                )
    return out


def load_parts(*, parts_dir: Path) -> tuple[dict[str, dict], dict[str, Pins]]:
    defs: dict[str, dict] = {}
    pins: dict[str, Pins] = {}
    for path in sorted(parts_dir.glob("*.py")):
        if path.name == "__init__.py":
            continue
        for node in ast.parse(
            path.read_text(encoding="utf-8"), filename=str(path)
        ).body:
            if check_import(path=path, node=node):
                continue
            if isinstance(node, ast.ClassDef) and node.name == SUPPLY_CLASS:
                defs |= read_supplies(path=path, node=node)
            elif isinstance(node, ast.ClassDef):
                if node.name in defs:
                    raise fail(
                        path=path, node=node, msg=f"part {node.name} is defined twice"
                    )
                defs[node.name], pins[node.name] = read_part_class(path=path, node=node)
            else:
                raise fail(
                    path=path,
                    node=node,
                    msg="a part file holds only imports and classes",
                )
    return (defs, pins)


class BlockSrc(NamedTuple):
    """One block file while it is read: what each top-level name is."""

    path: Path
    tree: ast.Module


def operands(node: ast.expr) -> list[ast.expr]:
    """Flattens a chain expression in source order, whatever the operators and their precedence."""
    if isinstance(node, ast.BinOp):
        return [*operands(node.left), *operands(node.right)]
    return [node]


class Ctx(NamedTuple):
    path: Path
    own: set[str]
    part_of: dict[str, str]
    blocks: set[str]
    pins: dict[str, Pins]
    macros: set[str]


class Sym(NamedTuple):
    """A name in a macro, rule or pin target: a part (REF), a part pin (REF.PAD), a macro, or a path through
    sub-block uses (lo/pll_clock, tx/lpf/J1, rx/trsw/Q1.G); tools/hier_netlist.py turns it into a board name."""

    path: str


def chain_of(node: ast.expr) -> list[str]:
    match node:
        case ast.Name(id=name):
            return [name]
        case ast.Attribute(value=inner, attr=attr):
            head = chain_of(inner)
            return [*head, attr] if head else []
    return []


def sym_of(*, ctx: Ctx, node: ast.expr) -> Sym:
    """A part, part pin, sub-block path or macro named by symbol in a macro, rule or pin target."""
    names = chain_of(node)
    head = names[0] if names else ""
    if names == [head] and (head in ctx.macros or head in ctx.part_of):
        return Sym(head)
    if names == [head] and head in ctx.own:
        return Sym(f"this.{head}")
    if len(names) == 2 and head in ctx.part_of and (ctx.part_of[head] in ctx.pins):
        by_ident = ctx.pins[ctx.part_of[head]].by_ident
        if names[1] in by_ident:
            return Sym(
                f"{head}.{ctx.pins[ctx.part_of[head]].first_pad.get(by_ident[names[1]], by_ident[names[1]])}"
            )
    if len(names) >= 2 and ctx.part_of.get(head, "") in ctx.blocks:
        return Sym("/".join(names))
    raise fail(
        path=ctx.path,
        node=node,
        msg=f"not a part, pin or macro of this block: {ast.unparse(node)}",
    )


def value_of(*, ctx: Ctx, node: ast.expr) -> object:
    """A rule value: literals, tuples and dicts of them, and symbols (parts, pins, macros)."""
    match node:
        case ast.Constant(value=str() | int() | float() | bool() as value):
            return value
        case ast.UnaryOp(
            op=ast.USub(), operand=ast.Constant(value=int() | float() as value)
        ):
            return -value
        case ast.Tuple(elts=elts) | ast.List(elts=elts):
            return [value_of(ctx=ctx, node=e) for e in elts]
        case ast.Dict(keys=keys, values=values) if None not in keys:
            return {
                value_of(ctx=ctx, node=k): value_of(ctx=ctx, node=v)
                for k, v in zip(keys, values, strict=True)
                if k is not None
            }
        case ast.Attribute(value=ast.Name(id="global_"), attr=attr):
            return attr
    return sym_of(ctx=ctx, node=node)


def domain_of(*, ctx: Ctx, node: ast.expr) -> str:
    """Domain.X in a Macro keyword, as the member's value; NONE and plain strings are refused."""
    match node:
        case ast.Attribute(value=ast.Name(id="Domain"), attr=attr) if (
            attr in Domain.__members__ and attr != "NONE"
        ):
            return Domain[attr].value
    raise fail(
        path=ctx.path,
        node=node,
        msg=f"expected Domain.X, X one of {[d.name for d in Domain][1:]}",
    )


def domain_kw(*, ctx: Ctx, key: str, node: ast.expr) -> object:
    """A Macro keyword value: cluster is a string, domain one Domain, emit and susceptible a tuple of them."""
    match (key, node):
        case ["domain", _]:
            return domain_of(ctx=ctx, node=node)
        case ["emit" | "susceptible", ast.Tuple(elts=elts)]:
            return [domain_of(ctx=ctx, node=e) for e in elts]
        case ["cluster", _]:
            return literal(path=ctx.path, node=node, kind=str)
    raise fail(
        path=ctx.path,
        node=node,
        msg=f"bad Macro {key}=; use domain=Domain.X, emit/susceptible=(Domain.X, ...), cluster=str",
    )


def pinout_of(*, ctx: Ctx, call: ast.Call) -> dict:
    """Reads .pinout("SIGNAL", Role.X[, target]) on a pin line."""
    match call.args:
        case [
            ast.Constant(value=str() as signal),
            ast.Attribute(value=ast.Name(id="Role"), attr=role),
            *rest,
        ] if len(rest) <= 1:
            return {
                "signal": signal,
                "role": role,
                "target": value_of(ctx=ctx, node=rest[0]) if rest else "",
            }
    raise fail(
        path=ctx.path,
        node=call,
        msg='expected .pinout("SIGNAL", Role.X) with at most one target',
    )


def part_pin(*, ctx: Ctx, node: ast.expr) -> tuple[str, str]:
    """REF and pin name (datasheet name or pad) when node is a pin of a part used in this block, else empty."""
    match node:
        case ast.Attribute(value=ast.Name(id=ref), attr=attr) if (
            ctx.part_of.get(ref, "") in ctx.pins
            and attr in ctx.pins[ctx.part_of[ref]].by_ident
        ):
            return (ref, ctx.pins[ctx.part_of[ref]].by_ident[attr])
    return ("", "")


def point(*, ctx: Ctx, node: ast.expr, allow_part: bool) -> str:
    match node:
        case ast.Name(id=name) if name in ctx.own:
            return f"this.{name}"
        case ast.Name(id=name) if (
            allow_part and name in ctx.part_of and (ctx.part_of[name] in ctx.pins)
        ):
            if ctx.pins[ctx.part_of[name]].base != "TwoPin":
                raise fail(
                    path=ctx.path,
                    node=node,
                    msg=f"{name} is not a two-pin part; name one of its pins",
                )
            return name
        case ast.Attribute(value=ast.Name(id="global_"), attr=attr):
            return f"global.{attr}"
        case ast.Attribute(value=ast.Name(id=ref), attr=attr) if ref in ctx.part_of:
            part = ctx.part_of[ref]
            if part in ctx.blocks:
                return f"{ref}.{attr}"
            by_ident = ctx.pins[part].by_ident
            if attr not in by_ident:
                raise fail(
                    path=ctx.path, node=node, msg=f"{ref} ({part}) has no pin {attr}"
                )
            return f"{ref}.{by_ident[attr]}"
    raise fail(path=ctx.path, node=node, msg=f"not a point: {ast.unparse(node)}")


def table(
    *,
    ctx: Ctx,
    node: ast.ClassDef,
    part: str,
    labels: dict[str, dict[str, str]],
    pinouts: dict[str, dict[str, dict]],
) -> dict[str, str]:
    """Reads a pin or port table. .silkscreen("label") labels the nearest pad: in a pin table the line's own
    pin (P1 = UART_RX.silkscreen("RX")), in a port table the part pin it names (JACK = J1.T.silkscreen("DIT"))."""
    out: dict[str, str] = {"part": part}
    is_block = part in ctx.blocks
    for stmt in node.body:
        if isinstance(stmt, ast.Pass):
            continue
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            raise fail(
                path=ctx.path, node=stmt, msg="a table holds only NAME = <point> lines"
            )
        name = stmt.targets[0].id
        if not is_block:
            by_ident = ctx.pins[part].by_ident
            if name not in by_ident:
                raise fail(
                    path=ctx.path,
                    node=stmt,
                    msg=f"{node.name} ({part}) has no pin {name}",
                )
            name = by_ident[name]
        value, calls = peel(stmt.value)
        label = calls["silkscreen"].args[0] if "silkscreen" in calls else None
        if "pinout" in calls and part_pin(ctx=ctx, node=value)[0]:
            ref, pin = part_pin(ctx=ctx, node=value)
            pinouts.setdefault(ref, {})[pin] = pinout_of(ctx=ctx, call=calls["pinout"])
        elif "pinout" in calls:
            if is_block:
                raise fail(
                    path=ctx.path,
                    node=stmt,
                    msg="in a port table, .pinout() goes on a part pin",
                )
            pinouts.setdefault(node.name, {})[name] = pinout_of(
                ctx=ctx, call=calls["pinout"]
            )
        if label is not None:
            text = str(literal(path=ctx.path, node=label, kind=str))
            ref, pad = (
                node.name,
                ctx.pins[part].first_pad[name] if not is_block else "",
            )
            if is_block:
                owner = value.value if isinstance(value, ast.Attribute) else value
                if not (
                    isinstance(value, ast.Attribute)
                    and isinstance(owner, ast.Name)
                    and (ctx.part_of.get(owner.id, "") in ctx.pins)
                ):
                    raise fail(
                        path=ctx.path,
                        node=stmt,
                        msg="in a port table, .silkscreen() goes on a part pin",
                    )
                ref = owner.id
                pins = ctx.pins[ctx.part_of[ref]]
                if value.attr not in pins.by_ident:
                    raise fail(
                        path=ctx.path, node=stmt, msg=f"{ref} has no pin {value.attr}"
                    )
                pad = pins.first_pad[pins.by_ident[value.attr]]
            labels.setdefault(ref, {})[pad] = text
        tok = point(ctx=ctx, node=value, allow_part=False)
        if out.get(name, tok) != tok:
            raise fail(
                path=ctx.path, node=stmt, msg=f"{node.name}.{name} is connected twice"
            )
        out[name] = tok
    return out


def head_keywords(
    *, path: Path, node: ast.ClassDef, allowed: set[str]
) -> dict[str, ast.expr]:
    kws = {k.arg or "": k.value for k in node.keywords}
    if set(kws) - allowed:
        raise fail(
            path=path,
            node=node,
            msg=f"unexpected keywords {sorted(set(kws) - allowed)}",
        )
    return kws


def read_block(
    *,
    src: BlockSrc,
    part_defs: dict[str, dict],
    pins: dict[str, Pins],
    blocks: set[str],
) -> dict:
    path = src.path
    defn: dict = {
        "ports": {},
        "junctions": {},
        "chains": {},
        "silkscreen": {},
        "legends": {},
        "pinouts": {},
        "macros": {},
        "rules": {},
    }
    first_line = src.tree.body[0].lineno if src.tree.body else 1
    defn["_src_path"] = (
        src.path.relative_to(Path.cwd())
        if src.path.is_relative_to(Path.cwd())
        else src.path
    ).as_posix()
    defn["_src_line"] = first_line
    own: set[str] = set()
    part_of: dict[str, str] = {}
    seen: set[str] = set()
    for node in src.tree.body:
        if check_import(path=path, node=node):
            continue
        if isinstance(node, ast.ClassDef):
            name = node.name
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name = node.targets[0].id
        else:
            raise fail(path=path, node=node, msg="unexpected statement in a block file")
        if name in seen:
            raise fail(path=path, node=node, msg=f"name {name!r} is defined twice")
        seen.add(name)
        ctx = Ctx(
            path=path,
            own=own,
            part_of=part_of,
            blocks=blocks,
            pins=pins,
            macros=set(defn["macros"]),
        )
        if isinstance(node, ast.ClassDef):
            bases = [b.id for b in node.bases if isinstance(b, ast.Name)]
            if bases == ["SubBlock"]:
                kws = head_keywords(path=path, node=node, allowed={"block"})
                decs = decorators(
                    path=path, node=node, allowed={"description", "silkscreen"}
                )
                if "silkscreen" in decs:
                    defn["legends"][name] = labels_of(path=path, dec=decs["silkscreen"])
                blk = kws.get("block")
                if not (isinstance(blk, ast.Name) and blk.id in blocks):
                    raise fail(
                        path=path,
                        node=node,
                        msg=f"sub-block {name} needs block=<a block module>",
                    )
                part_of[name] = blk.id
                defn[name] = table(
                    ctx=ctx,
                    node=node,
                    part=blk.id,
                    labels=defn["silkscreen"],
                    pinouts=defn["pinouts"],
                )
            elif len(bases) == 1 and bases[0] in part_defs and (bases[0] in pins):
                kws = head_keywords(path=path, node=node, allowed={"underside"})
                if "underside" in kws:
                    order = [u.value for u in Underside]
                    under = underside_of(path=path, node=kws["underside"])
                    if order.index(under) > order.index(
                        str(part_defs[bases[0]].get("underside", order[0]))
                    ):
                        raise fail(
                            path=path,
                            node=node,
                            msg=f"{name} may only narrow {bases[0]}'s underside",
                        )
                    defn.setdefault("underside", {})[name] = under
                decorators(path=path, node=node, allowed={"description"})
                part_of[name] = bases[0]
                defn[name] = table(
                    ctx=ctx,
                    node=node,
                    part=bases[0],
                    labels=defn["silkscreen"],
                    pinouts=defn["pinouts"],
                )
            else:
                raise fail(
                    path=path,
                    node=node,
                    msg=f"class {name} must use a part or SubBlock as its base",
                )
            continue
        value = node.value
        if name == "__doc__":
            defn["description"] = literal(path=path, node=value, kind=str)
            continue
        value, label = label_of(value)
        func, args, kws = call_of(value)
        if label is not None and func not in pins:
            raise fail(path=path, node=node, msg="only a part use takes .silkscreen()")
        match func:
            case "Port" | "Junction":
                defn["ports" if func == "Port" else "junctions"][name] = literal(
                    path=path, node=args[0], kind=str
                )
                own.add(name)
            case "Macro":
                defn["macros"][name] = {
                    "parts": [sym_of(ctx=ctx, node=a) for a in args],
                    **{k: domain_kw(ctx=ctx, key=k, node=v) for k, v in kws.items()},
                }
                if set(kws) - MACRO_KEYWORDS:
                    raise fail(
                        path=path,
                        node=node,
                        msg=f"Macro keywords are {sorted(MACRO_KEYWORDS)}",
                    )
            case "Rule":
                if args:
                    raise fail(path=path, node=node, msg="Rule takes keywords only")
                defn["rules"][name] = {
                    k: value_of(ctx=ctx, node=v) for k, v in kws.items()
                }
            case "Chain":
                if len(args) != 2:
                    raise fail(path=path, node=node, msg="Chain(description, operands)")
                literal(path=path, node=args[0], kind=str)
                toks = []
                for raw in operands(args[1]):
                    o, calls = peel(raw)
                    if set(calls) - {"pinout"} or (
                        calls and (not part_pin(ctx=ctx, node=o)[0])
                    ):
                        raise fail(
                            path=path,
                            node=o,
                            msg="in a chain, only a part pin takes .pinout()",
                        )
                    if calls:
                        ref, pin = part_pin(ctx=ctx, node=o)
                        defn["pinouts"].setdefault(ref, {})[pin] = pinout_of(
                            ctx=ctx, call=calls["pinout"]
                        )
                    toks.append(point(ctx=ctx, node=o, allow_part=True))
                defn["chains"][name] = toks
            case part if part in pins:
                if len(args) != 1:
                    raise fail(
                        path=path, node=node, msg=f"{name} = {part}(description)"
                    )
                part_of[name] = part
                defn[name] = part
                if label is not None:
                    defn["legends"][name] = literal(path=path, node=label, kind=str)
            case _:
                raise fail(
                    path=path,
                    node=node,
                    msg=f"unexpected value for {name}: {ast.unparse(value)}",
                )
    for key in (
        "ports",
        "junctions",
        "chains",
        "silkscreen",
        "legends",
        "pinouts",
        "macros",
        "rules",
    ):
        if not defn[key]:
            del defn[key]
    return defn


def load_library(*, lib_dir: Path) -> dict[str, dict]:
    """Reads parts/*.py and blocks/*.py into one namespace of definitions."""
    defs, pins = load_parts(parts_dir=lib_dir / "parts")
    srcs = {
        p.stem: BlockSrc(
            path=p, tree=ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        )
        for p in sorted((lib_dir / "blocks").glob("*.py"))
        if p.name != "__init__.py"
    }
    clash = sorted(set(srcs) & set(defs))
    if clash:
        raise ValueError(f"block names clash with part names: {clash}")
    for name, src in srcs.items():
        defs[name] = read_block(src=src, part_defs=defs, pins=pins, blocks=set(srcs))
    return defs
