"""Electrical rules check and derived terminations on a compiled FlatNetlist (see hier_netlist).

ERC, KiCad style, per net, from the pin types in the parts library:
    outputs_shorted     more than one part drives the net with an output or power_out pin
    output_on_supply    an output pin sits on a supply net
    input_undriven      a net has input pins and nothing that can drive them
    power_in_unpowered  a power_in pin sits on a net that no supply or power_out pin feeds; a part with
                        pass_power = true (inductor, ferrite, 0R) carries power from one side to the other
Supplies act as power outputs (Dirichlet points), so a power_in pin on GND or RAIL needs no flag.

Terminations (the Robin view of a two-pin passive from a pin to a supply, V + Z*I = V_supply):
    termination   one end on a supply, the other on pins of exactly one other part (pull-up, strap, load)
    decoupling    both ends on supplies; it serves the power_in pins on those supplies in the same block
These are derived, not written, and feed placement: a termination belongs next to the pins it terminates.
"""

from typing import NamedTuple

from hier_netlist import FlatNetlist

STRONG: frozenset[str] = frozenset({"output", "power_out"})
DRIVERS: frozenset[str] = frozenset(
    {
        "output",
        "power_out",
        "bidirectional",
        "tri_state",
        "open_collector",
        "open_emitter",
        "passive",
        "unspecified",
        "free",
    }
)


class Finding(NamedTuple):
    rule: str
    net: str
    pins: tuple[str, ...]
    message: str


class Termination(NamedTuple):
    kind: str
    part: str
    supply: str
    serves: tuple[str, ...]


def pin_type(*, flat: FlatNetlist, tok: str) -> str:
    ref, pad = tok.split(".", 1)
    return str(flat.parts[ref]["pin_types"][pad])


def pin_label(*, flat: FlatNetlist, tok: str) -> str:
    """Readable pin address with the datasheet name: /rx/qsd/U1.1A (passive)."""
    ref, pad = tok.split(".", 1)
    p = flat.parts[ref]
    path = str(p["_path"]).rstrip("/")
    return f"{path}/{p['_local_ref']}.{p['pin_names'][pad]} ({p['pin_types'][pad]})"


def net_of_pins(*, flat: FlatNetlist) -> dict[str, str]:
    return {tok: name for name, toks in flat.nets.items() for tok in toks}


def powered_nets(*, flat: FlatNetlist) -> set[str]:
    net_of = net_of_pins(flat=flat)
    powered = {
        n
        for n, toks in flat.nets.items()
        if n in flat.supplies
        or any(pin_type(flat=flat, tok=t) == "power_out" for t in toks)
    }
    bridges: list[tuple[str, str]] = []
    for ref, p in flat.parts.items():
        if not p.get("pass_power"):
            continue
        pads = list(p["pin_types"])
        if len(pads) == 2:
            bridges.append(
                (net_of.get(f"{ref}.{pads[0]}", ""), net_of.get(f"{ref}.{pads[1]}", ""))
            )
        elif set(pads) == {"1", "2", "3", "4"}:
            bridges.append((net_of.get(f"{ref}.1", ""), net_of.get(f"{ref}.4", "")))
            bridges.append((net_of.get(f"{ref}.2", ""), net_of.get(f"{ref}.3", "")))
    grown = True
    while grown:
        reach = {b for a, b in bridges if a in powered} | {
            a for a, b in bridges if b in powered
        }
        grown = bool(reach - powered - {""})
        powered |= reach - {""}
    return powered


def erc(*, flat: FlatNetlist) -> list[Finding]:
    """Runs the per-net checks; an empty list means the board passes."""
    powered = powered_nets(flat=flat)
    found: list[Finding] = []
    for net, toks in sorted(flat.nets.items()):
        typed = [(t, pin_type(flat=flat, tok=t)) for t in toks]
        strong = sorted({t.split(".")[0] for t, ty in typed if ty in STRONG})
        is_supply = net in flat.supplies
        checks = (
            (
                "outputs_shorted",
                len(strong) > 1,
                [t for t, ty in typed if ty in STRONG],
                "several parts drive this net",
            ),
            (
                "output_on_supply",
                is_supply and any((ty == "output" for _, ty in typed)),
                [t for t, ty in typed if ty == "output"],
                "an output pin is tied to a supply",
            ),
            (
                "input_undriven",
                not is_supply
                and any((ty == "input" for _, ty in typed))
                and (not any((ty in DRIVERS for _, ty in typed))),
                [t for t, ty in typed if ty == "input"],
                "inputs with nothing that drives them",
            ),
            (
                "power_in_unpowered",
                net not in powered and any((ty == "power_in" for _, ty in typed)),
                [t for t, ty in typed if ty == "power_in"],
                "power inputs on a net no supply feeds",
            ),
        )
        found.extend(
            (
                Finding(
                    rule=rule,
                    net=net,
                    pins=tuple((pin_label(flat=flat, tok=t) for t in pins)),
                    message=msg,
                )
                for rule, hit, pins, msg in checks
                if hit
            )
        )
    return found


def terminations(*, flat: FlatNetlist) -> list[Termination]:
    """Classifies two-pin passives with at least one end on a supply (see module docstring)."""
    net_of = net_of_pins(flat=flat)
    out: list[Termination] = []
    for ref, p in sorted(flat.parts.items()):
        pads = list(p["pin_types"])
        if (
            len(pads) != 2
            or p.get("probe")
            or set(p["pin_types"].values()) != {"passive"}
        ):
            continue
        nets = [net_of.get(f"{ref}.{pad}", "") for pad in pads]
        on_supply = [n for n in nets if n in flat.supplies]
        label = f"{str(p['_path']).rstrip('/')}/{p['_local_ref']}"
        if len(on_supply) == 2:
            serves = sorted(
                {
                    pin_label(flat=flat, tok=t)
                    for n in on_supply
                    for t in flat.nets[n]
                    if pin_type(flat=flat, tok=t) == "power_in"
                    and flat.parts[t.split(".")[0]]["_path"] == p["_path"]
                }
            )
            out.append(
                Termination(
                    kind="decoupling",
                    part=label,
                    supply="/".join(on_supply),
                    serves=tuple(serves),
                )
            )
        elif len(on_supply) == 1:
            other = next(n for n in nets if n not in flat.supplies)
            peers = [t for t in flat.nets.get(other, []) if t.split(".")[0] != ref]
            if len({t.split(".")[0] for t in peers}) == 1:
                out.append(
                    Termination(
                        kind="termination",
                        part=label,
                        supply=on_supply[0],
                        serves=tuple(
                            sorted(pin_label(flat=flat, tok=t) for t in peers)
                        ),
                    )
                )
    return out
