import json
import re
import sys
from collections import deque
from pathlib import Path
from types import MappingProxyType

from ssot_toml import split_pin_token

SYM_PIN_ALIAS: MappingProxyType[str, str] = MappingProxyType(
    {"G": "1", "S": "2", "D": "3", "A": "1", "K": "3", "C": "1", "a": "1", "b": "2"}
)


def load_bom(bom_path: Path) -> dict[str, dict[str, str]]:
    from ssot_toml import bom_rows_from_toml

    return {r["Designator"]: r for r in bom_rows_from_toml(bom_path)}


def parse_netlist(
    net_path: Path,
) -> tuple[dict[tuple[str, str], str], dict[str, list[tuple[str, str]]]]:
    from ssot_toml import load_toml, resolve_pin_groups

    data = load_toml(net_path)
    p_groups = resolve_pin_groups(data)
    known_grp_refs = {next(iter(k)) for k in p_groups}
    pin_to_net: dict[tuple[str, str], str] = {}
    net_to_pins: dict[str, list[tuple[str, str]]] = {}
    for cur, toks in data.get("nets", {}).items():
        net_to_pins.setdefault(cur, [])
        for tok in toks:
            if "." in tok:
                ref, pin_tok = tok.split(".", 1)
                pnum = split_pin_token(pin_tok)
                expanded = (
                    p_groups[ref, pnum]
                    if (ref, pnum) in p_groups
                    else (
                        [SYM_PIN_ALIAS.get(pnum, pnum)]
                        if ref not in known_grp_refs
                        else [pnum]
                    )
                )
                for exp in expanded:
                    pin_to_net[ref, exp] = cur
                    net_to_pins[cur].append((ref, exp))
    return (pin_to_net, net_to_pins)


def parse_pcb_ic_pads(pcb_path: Path) -> dict[tuple[str, str], str]:
    """Reads footprint pad net bindings directly via KiCad 10 pcbnew."""
    if not pcb_path.exists():
        return {}
    for dist_p in (
        "/usr/lib/python3/dist-packages",
        "/usr/local/lib/python3/dist-packages",
    ):
        if dist_p not in sys.path:
            sys.path.append(dist_p)
    import pcbnew

    board = pcbnew.LoadBoard(str(pcb_path))
    return {
        (fp.GetReference(), pad.GetNumber()): pad.GetNetname()
        for fp in board.GetFootprints()
        if fp.GetReference()
        for pad in fp.Pads()
    }


def find_path(
    *,
    start_pin: tuple[str, str],
    target: str,
    pin_to_net: dict[tuple[str, str], str],
    net_to_pins: dict[str, list[tuple[str, str]]],
    bom: dict[str, dict[str, str]],
    ignored_nets=None,
    ic_refs: set[str] | None = None,
) -> list[str] | None:
    """Finds shortest electrical path from start_pin to target net or component.pin through 2-pin non-IC parts."""
    skip_nets = set(ignored_nets) if ignored_nets is not None else set()
    ics = ic_refs or set()
    if start_pin not in pin_to_net:
        return None
    start_net = pin_to_net[start_pin]
    if start_net == target:
        return [f"{start_pin[0]}.{start_pin[1]}", f"[{start_net}]"]
    queue: deque[tuple[str, list[str]]] = deque(
        [(start_net, [f"{start_pin[0]}.{start_pin[1]}", f"[{start_net}]"])]
    )
    visited_nets: set[str] = {start_net}
    while queue:
        net, path = queue.popleft()
        for ref, pin in net_to_pins.get(net, []):
            node_id = f"{ref}.{pin}"
            if node_id == target:
                return [*path, node_id]
            all_p = [p for r, p in pin_to_net if r == ref]
            other_pins = (
                [p for p in all_p if p != pin]
                if ref not in ics and len(all_p) == 2
                else []
            )
            for op in other_pins:
                next_net = pin_to_net.get((ref, op))
                if not next_net or next_net in visited_nets:
                    continue
                comment = bom.get(ref, {}).get("Comment", "")
                step = f"{ref}({comment})" if comment else ref
                new_path = [*path, step, f"[{next_net}]"]
                if next_net == target:
                    return new_path
                if next_net not in skip_nets:
                    visited_nets.add(next_net)
                    queue.append((next_net, new_path))
    return None


def audit_reverse_ic_coverage(
    data: dict,
    pin_to_net: dict[tuple[str, str], str],
    pcb_pads: dict[tuple[str, str], str],
) -> list[str]:
    from ssot_toml import resolve_ic_pins

    ic_pins = resolve_ic_pins(data)
    declared = {(ref, pad) for ref, pmap in ic_pins.items() for pad in pmap}
    errs = [
        f"Undeclared IC pin in netlist: {ref}.{pad} [net={net}]"
        for (ref, pad), net in sorted(pin_to_net.items())
        if ref in ic_pins and (ref, pad) not in declared
    ]
    errs.extend(
        (
            f"Undeclared IC pad on PCB: {ref}.{pad} [net={net}]"
            for (ref, pad), net in sorted(pcb_pads.items())
            if ref in ic_pins and net and ((ref, pad) not in declared)
        )
    )
    return errs


def audit_no_legacy_designators(
    data: dict,
    bom: dict[str, dict[str, str]],
    pin_to_net: dict[tuple[str, str], str],
    pcb_pads: dict[tuple[str, str], str],
) -> list[str]:
    from ssot_toml import project_meta

    meta = project_meta(data)
    banned_refs, banned_nets = (
        meta.get("banned_refs", set()),
        meta.get("banned_nets", set()),
    )
    errs = [
        f"Banned net present: {n!r}"
        for n in sorted(set(pin_to_net.values()) | set(pcb_pads.values()))
        if n in banned_nets
    ]
    errs.extend(
        f"Banned designator present: {r!r}"
        for r in sorted(
            set(bom) | {r for r, _ in pin_to_net} | {r for r, _ in pcb_pads}
        )
        if r in banned_refs
    )
    return errs


def audit_naming_conventions(
    bom: dict[str, dict[str, str]],
    pin_to_net: dict[tuple[str, str], str],
    pcb_pads: dict[tuple[str, str], str],
) -> list[str]:
    valid_ref_re = re.compile(
        "^(?:U_|J_|D_|Q_|R_|C_|L_|X_|Y_|SW_|PAD_|TP_|LED_|MH)[A-Za-z0-9_]*\\d+$"
    )
    valid_net_re = re.compile("^[A-Z0-9_+-]+$")
    errs = [
        f"Designator {r!r} violates naming convention"
        for r in sorted(
            set(bom) | {r for r, _ in pin_to_net} | {r for r, _ in pcb_pads}
        )
        if not valid_ref_re.fullmatch(r)
    ]
    errs.extend(
        f"Net {n!r} must be UPPER_SNAKE_CASE"
        for n in sorted(set(pin_to_net.values()) | set(pcb_pads.values()))
        if n and (not valid_net_re.fullmatch(n))
    )
    return errs


def audit_ic_lcsc_mpns(
    data: dict, bom: dict[str, dict[str, str]], gen_dir: Path
) -> list[str]:
    from ssot_toml import _iter_parts, resolve_ic_pins

    cache_p = gen_dir / "lcsc_catalog_cache.jsonl"
    if not cache_p.exists():
        return []
    cache = {
        json.loads(ln)["code"]: json.loads(ln)
        for ln in cache_p.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    ic_pins = resolve_ic_pins(data)
    errs: list[str] = []
    for ref, part in _iter_parts(data):
        if ref not in ic_pins:
            continue
        exp, code = (
            str(part.get("value", "")).upper()[:7],
            bom.get(ref, {}).get("LCSC Part #", "").strip(),
        )
        rec = cache.get(code)
        if (
            rec
            and rec.get("status") == "OK"
            and exp
            and (exp not in rec.get("mpn", "").upper())
        ):
            errs.append(
                f"{ref}: LCSC {code} resolves to {rec.get('mpn')!r}, expected {part.get('value')!r}"
            )
    return errs


def audit_ic_joint_counts(data: dict, bom: dict[str, dict[str, str]]) -> list[str]:
    from ssot_toml import _iter_parts, resolve_ic_pins

    db = Path("third_party/jlcpcb-parts-database/db_build/jlcpcb-components.sqlite3")
    if not db.exists():
        return []
    import sqlite3

    conn = sqlite3.connect(str(db))
    ic_pins = resolve_ic_pins(data)
    errs: list[str] = []
    for ref, _part in _iter_parts(data):
        if ref not in ic_pins:
            continue
        code = bom.get(ref, {}).get("LCSC Part #", "").strip()
        if code.startswith("C") and code[1:].isdigit():
            row = conn.execute(
                "SELECT joints, mfr FROM jlc_components WHERE lcsc = ?",
                (int(code[1:]),),
            ).fetchone()
            if row and row[0] and (int(row[0]) < len(ic_pins[ref])):
                errs.append(
                    f"{ref}: LCSC {code} ({row[1]}) has {row[0]} joints < {len(ic_pins[ref])} pins"
                )
    conn.close()
    return errs


def audit_pa_supply_isolation(
    data: dict,
    pin_to_net: dict[tuple[str, str], str],
    net_to_pins: dict[str, list[tuple[str, str]]],
) -> list[str]:
    import math

    from ssot_toml import supply_rules

    errs: list[str] = []
    for r in supply_rules(data):
        ref, pad = r["pin"].split(".", 1)
        if r.get("type") == "forbid_net":
            if pin_to_net.get((ref, pad)) == r["net"]:
                errs.append(f"{r['name']}: {r['pin']} forbidden on {r['net']}")
            continue
        local_net, raw_rail = (pin_to_net.get((ref, pad), ""), r["from_rail"])
        if not local_net or local_net == raw_rail:
            errs.append(f"{r['name']}: {r['pin']} not isolated from {raw_rail}")
            continue
        spref = str(r["series_prefix"])
        bridged = any(
            (
                rr.startswith(spref)
                and pin_to_net.get((rr, "1")) in (local_net, raw_rail)
                and (pin_to_net.get((rr, "2")) in (local_net, raw_rail))
                for rr, _ in net_to_pins.get(local_net, [])
            )
        )
        if not bridged:
            errs.append(
                f"{r['name']}: missing series {spref}* bridge from {raw_rail} to {r['pin']}"
            )
        decap_nets = {
            n
            for d in r.get("decaps", ())
            for (rr, _), n in pin_to_net.items()
            if rr == d
        }
        decap_net = local_net if local_net in decap_nets else raw_rail
        if not any(
            d in {rr for rr, _ in net_to_pins.get(decap_net, [])}
            for d in r.get("decaps", ())
        ):
            errs.append(f"{r['name']}: missing decap on {decap_net}")
        fc_hz = 1.0 / (2.0 * math.pi * math.sqrt(float(r["l_h"]) * float(r["c_f"])))
        atten = 40.0 * math.log10(float(r["at_hz"]) / fc_hz)
        if atten < float(r["min_atten_db"]):
            errs.append(
                f"{r['name']}: attenuation {atten:.1f}dB < {r['min_atten_db']}dB"
            )
    return errs


def _parse_cli() -> tuple[Path, Path, Path]:
    import argparse

    from ssot_toml import load_toml, project_meta

    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", type=Path, required=True)
    ap.add_argument("--design", type=Path, required=True)
    ap.add_argument("--board", type=Path, default=None)
    ns = ap.parse_args()
    bname = project_meta(load_toml(ns.design))["name"]
    return (ns.gen_dir, ns.design, ns.board or ns.gen_dir / f"{bname}.kicad_pcb")


def main() -> None:
    from ssot_toml import _iter_parts, load_toml, resolve_ic_pins

    gen_dir, bom_path, pcb_path = _parse_cli()
    data, bom = (load_toml(bom_path), load_bom(bom_path))
    from ssot_toml import pour_nets

    skip_nets = pour_nets(data)
    pin_to_net, net_to_pins = parse_netlist(bom_path)
    pcb_pads = parse_pcb_ic_pads(pcb_path)
    errors = (
        audit_no_legacy_designators(data, bom, pin_to_net, pcb_pads)
        + audit_naming_conventions(bom, pin_to_net, pcb_pads)
        + audit_ic_joint_counts(data, bom)
        + audit_reverse_ic_coverage(data, pin_to_net, pcb_pads)
        + audit_ic_lcsc_mpns(data, bom, gen_dir)
        + audit_pa_supply_isolation(data, pin_to_net, net_to_pins)
    )
    ic_pins = resolve_ic_pins(data)
    md_lines = [
        f"# Pinout & Electrical Path Audit — `{gen_dir.name}`",
        "",
        f"- **Design:** `{bom_path}` ({len(bom)} parts, {len(net_to_pins)} nets)",
        "",
    ]
    for ref, part in _iter_parts(data):
        if ref not in resolve_ic_pins(data):
            continue
        if ref not in ic_pins:
            continue
        md_lines.extend(
            [
                f"## {ref} — {part.get('value', '')}",
                "",
                "| Pad | Signal | Role | Net | Resolved Path | PCB Pad | Status |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for pad, pspec in ic_pins[ref].items():
            net_name = pin_to_net.get((ref, pad), "UNCONNECTED")
            resolved = find_path(
                start_pin=(ref, pad),
                target=pspec["target"],
                pin_to_net=pin_to_net,
                net_to_pins=net_to_pins,
                bom=bom,
                ignored_nets=skip_nets,
                ic_refs=set(ic_pins),
            )
            pcb_net = pcb_pads.get((ref, pad), "N/A")
            ok = resolved is not None and (not pcb_pads or pcb_net == net_name)
            if not ok:
                errors.append(
                    f"{ref}.{pad} ({pspec['signal']}): target={pspec['target']}, net={net_name}, path={resolved}, pcb={pcb_net}"
                )
            md_lines.append(
                f"| `{pad}` | `{pspec['signal']}` | {pspec['role']} | `{net_name}` | `{(' -> '.join(resolved) if resolved else 'FAILED')}` | `{pcb_net}` | **{('PASS' if ok else 'FAIL')}** |"
            )
        md_lines.append("")
    (gen_dir / "pinout_audit.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    if errors:
        sys.exit("PINOUT AUDIT FAILED:\n" + "\n".join(f"  - {e}" for e in errors))
    print(
        f"SUCCESS ({gen_dir}): All IC pinouts and electrical paths verified.",
        flush=True,
    )


if __name__ == "__main__":
    main()
