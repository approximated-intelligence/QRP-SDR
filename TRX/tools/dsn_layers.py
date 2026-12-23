"""Route layers per net for the Specctra DSN: a net keeps to the side of its parts; plane nets and the board's
declared crossings may use every routing layer. Before that, each side must be routable without crossings:
side_graph models every part as a ring of its pins in their real order and every net as a star, and what the
body lets through follows the part's underside (Underside): CLOSED is a solid wheel, TIES joins the part's own
same-net pins under the body, OPEN also lets any net pass between the rows. Planarity of that graph means the
side can be routed on one layer whatever the placement. CLOSED bodies become DSN keepouts on their side."""

import itertools
import math
from pathlib import Path

import networkx as nx
import pcbnew
from sexpr import SExpr, emit_sexpr, parse_sexpr


def has_body_pad(fp: pcbnew.FOOTPRINT) -> bool:
    """A pad near the body centre (an exposed or thermal pad): nothing can run under such a body."""
    c = fp.GetPosition()
    d = sorted(
        math.dist((p.GetPosition().x, p.GetPosition().y), (c.x, c.y)) for p in fp.Pads()
    )
    return len(d) >= 4 and d[0] < 0.5 * d[len(d) // 2]


def underside_of(fp: pcbnew.FOOTPRINT, parts: dict[str, dict]) -> str:
    """The part's Underside value; parts with fewer than three pads have no body to route through."""
    if len(fp.Pads()) < 3:
        return "closed"
    ref = fp.GetReference()
    if "underside" not in parts.get(ref, {}):
        raise ValueError(
            f"{ref}: a part with three or more pads needs underside=Underside.X in its library header"
        )
    under = str(parts[ref]["underside"])
    if under != "closed" and has_body_pad(fp):
        raise ValueError(
            f"{ref}: underside {under!r} on a footprint with a pad under its body"
        )
    return under


def faces(n: int, chords: list[tuple[int, int]]) -> list[list[int]]:
    """The faces a ring of n pins is cut into by non-crossing chords (index pairs a < b)."""
    out: list[list[int]] = []

    def cut(lo: int, hi: int) -> None:
        inner = [c for c in chords if lo <= c[0] and c[1] <= hi and c != (lo, hi)]
        outer = {
            c[0]: c
            for c in inner
            if not any(o != c and o[0] <= c[0] and c[1] <= o[1] for o in inner)
        }
        face, i = [lo], lo
        while i < hi:
            if i in outer:
                cut(*outer[i])
                i = outer[i][1]
            else:
                i += 1
            face.append(i)
        out.append(sorted(set(face)))

    cut(0, n - 1)
    return out


def side_graph(
    board: pcbnew.BOARD, side: int, skip: frozenset[str], parts: dict[str, dict]
) -> nx.Graph:
    """Parts on one side as rings of their pins in angular order, nets as stars; nets in skip left out."""
    g = nx.Graph()
    for fp in board.GetFootprints():
        if fp.GetLayer() != side:
            continue
        under, ref, c = underside_of(fp, parts), fp.GetReference(), fp.GetPosition()
        pads = sorted(
            (p for p in fp.Pads() if p.GetNetname() and p.GetNetname() not in skip),
            key=lambda p: math.atan2(p.GetPosition().y - c.y, p.GetPosition().x - c.x),
        )
        nodes = [f"{ref}.{p.GetNumber()}#{i}" for i, p in enumerate(pads)]
        chords: list[tuple[int, int]] = []
        if under != "closed" and len(pads) >= 3:
            groups: dict[str, list[int]] = {}
            for i, p in enumerate(pads):
                groups.setdefault(p.GetNetname(), []).append(i)
            for net, idx in groups.items():
                pairs = list(itertools.pairwise(idx))
                if all(
                    not (a < e < b < f or e < a < f < b)
                    for a, b in pairs
                    for e, f in chords
                ):
                    chords += pairs
                    nodes = [
                        f"net:{net}" if i in idx else n for i, n in enumerate(nodes)
                    ]
        for node, pad in zip(nodes, pads, strict=True):
            if node != f"net:{pad.GetNetname()}":
                g.add_edge(node, f"net:{pad.GetNetname()}")
        if len(pads) < 3:
            g.add_edges_from((f"part:{ref}", n) for n in nodes)
            continue
        at = [(p.GetPosition().x, p.GetPosition().y) for p in pads]
        steps = [math.dist(at[i], at[(i + 1) % len(at)]) for i in range(len(at))]
        g.add_edges_from(
            (nodes[i], nodes[(i + 1) % len(nodes)])
            for i, s in enumerate(steps)
            if nodes[i] != nodes[(i + 1) % len(nodes)]
            and not (under == "open" and s > 1.5 * min(steps))
        )
        if under != "open":
            for k, face in enumerate(faces(len(nodes), chords)):
                g.add_edges_from((f"part:{ref}:{k}", nodes[i]) for i in face)
    return g


def forced_crossings(
    board: pcbnew.BOARD, side: int, skip: frozenset[str], parts: dict[str, dict]
) -> list[str]:
    """Nets whose removal makes the side planar (greedy over Kuratowski subgraphs: an upper bound)."""
    dropped: list[str] = []
    while True:
        g = side_graph(board, side, skip | frozenset(dropped), parts)
        planar, cert = nx.check_planarity(g, counterexample=True)
        if planar:
            return dropped
        nets = sorted(str(v)[4:] for v in cert.nodes if str(v).startswith("net:"))
        fixes = [
            n
            for n in nets
            if nx.check_planarity(
                side_graph(board, side, skip | frozenset([*dropped, n]), parts)
            )[0]
        ]
        dropped.append(
            fixes[0] if fixes else min(nets, key=lambda n: (g.degree(f"net:{n}"), n))
        )


def node_span(raw: str, head: str) -> tuple[int, int]:
    """Start and end of the first (head ...) node in raw, skipping parentheses inside quotes."""
    start = raw.index(f"({head}")
    depth, quoted = (0, False)
    for idx in range(start, len(raw)):
        quoted ^= raw[idx] == '"'
        depth += 0 if quoted else {"(": 1, ")": -1}.get(raw[idx], 0)
        if depth == 0:
            return start, idx + 1
    raise ValueError(f"DSN: unbalanced ({head} ...)")


def body_keepouts(
    board: pcbnew.BOARD, parts: dict[str, dict], routing: list[str]
) -> list[SExpr]:
    """A keepout on its side inside the pads of every CLOSED part with three or more pads."""
    out: list[SExpr] = []
    for fp in board.GetFootprints():
        if len(fp.Pads()) < 3 or underside_of(fp, parts) != "closed":
            continue
        c, inner = fp.GetPosition(), []
        for p in fp.Pads():
            q, half = (
                p.GetPosition(),
                max(p.GetSize().x, p.GetSize().y) / 2 + pcbnew.FromMM(0.1),
            )
            r = math.dist((q.x, q.y), (c.x, c.y))
            if r > half:
                inner.append(
                    (
                        c.x + (q.x - c.x) * (1 - half / r),
                        c.y + (q.y - c.y) * (1 - half / r),
                    )
                )
        if len(inner) < 3:
            continue
        inner.sort(key=lambda t: math.atan2(t[1] - c.y, t[0] - c.x))
        area = (
            sum(
                x0 * y1 - x1 * y0
                for (x0, y0), (x1, y1) in zip(inner, inner[1:] + inner[:1], strict=True)
            )
            / 2
        )
        if abs(area) < pcbnew.FromMM(0.1) ** 2:
            continue
        coords = [
            f"{v:.4f}"
            for x, y in inner
            for v in (pcbnew.ToMM(int(x)) * 1000.0, -pcbnew.ToMM(int(y)) * 1000.0)
        ]
        layer = routing[0] if fp.GetLayer() == pcbnew.F_Cu else routing[-1]
        out.append(["keepout", "", ["polygon", layer, "0", *coords]])
    return out


def restrict_net_layers(board: pcbnew.BOARD, dsn_path: Path, data: dict) -> None:
    """Splits each DSN net class by the copper layers its nets may use (use_layer): a net stays on the side of
    its pads; plane nets and the board's declared crossings may use every routing layer, so a declared net with
    pads on one side may still hop. Fails on an undeclared net with pads on both sides, a declared net that is
    not on the board, or a side that is not planar. Adds the CLOSED body keepouts to the structure."""
    from ssot import board_geometry

    brd, parts = data["board"], dict(data["parts"])
    routing = [
        n for n in board_geometry(data)["layers"] if brd["layer"][n].get("tracks", True)
    ]
    plane_nets = {
        str(d["net"])
        for d in brd["layer"].values()
        if isinstance(d, dict) and d.get("tracks") is False
    }
    crossings = {str(n) for n in brd["crossings"]}
    sides: dict[str, set[str]] = {}
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            if pad.GetNetname():
                sides.setdefault(pad.GetNetname(), set()).add(
                    routing[0] if fp.GetLayer() == pcbnew.F_Cu else routing[-1]
                )
    undeclared = sorted(
        n for n, s in sides.items() if len(s) > 1 and n not in plane_nets | crossings
    )
    unknown = sorted(crossings - set(sides))
    if undeclared or unknown:
        raise ValueError(
            f"board crossings: undeclared side changes {undeclared}, declared but not on the board {unknown}"
        )
    skip = frozenset(plane_nets | crossings)
    forced = {
        name: forced_crossings(board, layer, skip, parts)
        for name, layer in (("top", pcbnew.F_Cu), ("bottom", pcbnew.B_Cu))
    }
    if any(forced.values()):
        raise ValueError(
            "board crossings: these nets cannot be routed on their side without a crossing; declare the chosen ones"
            f" in board['crossings'], or change pin order, underside or sides: {forced}"
        )
    allowed = {n: tuple(routing) if n in skip else tuple(s) for n, s in sides.items()}
    raw = dsn_path.read_text(encoding="utf-8")
    start, end = node_span(raw, "network")
    network = parse_sexpr(raw[start:end])[0]
    if not isinstance(network, list):
        raise TypeError(f"{dsn_path}: (network ...) is not a list")
    out: list[SExpr] = [network[0]]
    for node in network[1:]:
        if not (isinstance(node, list) and node[0] == "class"):
            out.append(node)
            continue
        nets = [n for n in node[2:] if isinstance(n, str)]
        body = [n for n in node[2:] if isinstance(n, list)]
        groups: dict[tuple[str, ...], list[str]] = {}
        for n in nets:
            groups.setdefault(allowed.get(n, tuple(routing)), []).append(n)
        for lyrs, members in groups.items() if groups else [((), [])]:
            circuit: list[SExpr] = [
                b + [["use_layer", *lyrs]] if b[0] == "circuit" and lyrs else b
                for b in body
            ]
            name: SExpr = (
                f"{str(node[1]).split(',')[0]}__{'_'.join(lyrs)}" if lyrs else node[1]
            )
            out.append(["class", name, *members, *circuit])
    raw = raw[:start] + emit_sexpr(out) + raw[end:]
    _, s_end = node_span(raw, "structure")
    extra = "".join(
        "\n    " + emit_sexpr(k) for k in body_keepouts(board, parts, routing)
    )
    dsn_path.write_text(
        raw[: s_end - 1] + extra + "\n  " + raw[s_end - 1 :], encoding="utf-8"
    )
