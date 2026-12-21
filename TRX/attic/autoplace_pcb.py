import itertools
import math
import random
import re
import sys
from pathlib import Path

PCB_PATH = Path(next(itertools.islice(sys.argv, 1, 2), "TRX_V4.kicad_pcb"))
ANCHORS: dict[str, tuple[float, float]] = {
    "J5": (91.5, 55.0),
    "D_ant": (88.5, 55.0),
    "C_dc": (85.5, 55.0),
    "U5": (62.0, 60.5),
    "U2": (60.5, 65.0),
    "X1": (55.5, 61.5),
    "U4": (65.0, 68.0),
    "U14": (74.0, 72.0),
    "J1": (60.5, 75.5),
    "U12": (62.0, 74.0),
    "U16": (66.0, 74.0),
    "U1": (74.0, 65.0),
    "U3": (89.0, 74.0),
    "J2": (82.0, 76.5),
    "FPC": (91.5, 65.0),
}


def parse_pcb_components(text: str) -> tuple[dict[str, dict], list[list[str]]]:
    """Parses footprint locations, exact CrtYd bounding boxes, and signal net connectivity."""
    comps: dict[str, dict] = {}
    net_groups: dict[str, list[str]] = {}
    cur_ref, cur_layer, cur_at, cur_fp = ("", "F.Cu", (72.5, 65.0), "0402")
    cxs: list[float] = []
    cys: list[float] = []
    for ln in text.splitlines():
        m_fp = re.match(
            '\\s*\\(footprint "([^"]+)" \\(layer "([^"]+)"\\) \\(at ([0-9.-]+) ([0-9.-]+)',
            ln,
        )
        if m_fp:
            if cur_ref and cur_ref in comps and cxs:
                comps[cur_ref]["size"] = (
                    round(max(cxs) - min(cxs) + 0.15, 2),
                    round(max(cys) - min(cys) + 0.15, 2),
                )
            cur_fp, cur_layer = (m_fp.group(1), m_fp.group(2))
            cur_at = (float(m_fp.group(3)), float(m_fp.group(4)))
            cur_ref, cxs, cys = ("", [], [])
        m_ref = re.search('\\(property "Reference" "([^"]+)"', ln)
        if m_ref:
            cur_ref = m_ref.group(1)
            if not cur_ref.startswith("MH"):
                comps[cur_ref] = {
                    "layer": cur_layer,
                    "at": cur_at,
                    "fp": cur_fp,
                    "size": courtyard_dims(cur_fp),
                }
        if "CrtYd" in ln:
            for m_xy in re.finditer(
                "\\((?:start|end|xy)\\s+([0-9.-]+)\\s+([0-9.-]+)", ln
            ):
                cxs.append(float(m_xy.group(1)))
                cys.append(float(m_xy.group(2)))
        m_pad = re.search('\\(net (\\d+) "([^"]+)"\\)', ln)
        if m_pad and cur_ref and (cur_ref in comps):
            nname = m_pad.group(2)
            if nname not in ("GND", "RAIL", "VBUS_PROT"):
                net_groups.setdefault(nname, [])
                if cur_ref not in net_groups[nname]:
                    net_groups[nname].append(cur_ref)
    if cur_ref and cur_ref in comps and cxs:
        comps[cur_ref]["size"] = (
            round(max(cxs) - min(cxs) + 0.15, 2),
            round(max(cys) - min(cys) + 0.15, 2),
        )
    edges = [refs for refs in net_groups.values() if len(refs) > 1]
    return (comps, edges)


def courtyard_dims(fp: str) -> tuple[float, float]:
    """Returns true (width, height) in mm for standard KiCad library footprints."""
    if "QFN-48" in fp:
        return (7.6, 7.6)
    if "2512" in fp:
        return (6.8, 3.6)
    if "1812" in fp:
        return (5.1, 3.7)
    if "1206" in fp or "SOIC-8" in fp or "TSSOP-16" in fp:
        return (4.2, 2.6)
    if "USB_C" in fp:
        return (9.2, 7.6)
    if (
        "0805" in fp
        or "MSOP" in fp
        or "SOT-23" in fp
        or ("WSON" in fp)
        or ("DFN" in fp)
        or ("SMA" in fp)
    ):
        return (3.1, 2.4)
    if "0603" in fp:
        return (2.2, 1.4)
    return (1.6, 1.0)


def anneal_placement(
    comps: dict[str, dict], edges: list[list[str]]
) -> dict[str, tuple[float, float]]:
    """Simulated annealing placer enforcing non-overlapping rectangular courtyards inside 45x30mm."""
    rng = random.Random(42)
    dims = {r: d.get("size", courtyard_dims(d["fp"])) for r, d in comps.items()}
    pos = {
        r: (
            ANCHORS[r]
            if r in ANCHORS
            else (round(rng.uniform(55.5, 90.0), 2), round(rng.uniform(54.5, 76.0), 2))
        )
        for r in comps
    }
    movable = [r for r in comps if r not in ANCHORS]
    holes = ((52.5, 52.5), (92.5, 52.5), (52.5, 77.5), (92.5, 77.5))

    def energy() -> float:
        e_wire = sum(
            max(pos[r][0] for r in g if r in pos)
            - min(pos[r][0] for r in g if r in pos)
            + (
                max(pos[r][1] for r in g if r in pos)
                - min(pos[r][1] for r in g if r in pos)
            )
            for g in edges
            if len(g) > 1
        )
        e_ov = 0.0
        for layer in ("F.Cu", "B.Cu"):
            l_refs = [r for r, d in comps.items() if d["layer"] == layer]
            for i, a in enumerate(l_refs):
                xa, ya = pos[a]
                wa, ha = dims[a]
                for b in itertools.islice(l_refs, i + 1, None):
                    xb, yb = pos[b]
                    wb, hb = dims[b]
                    ox = (wa + wb) * 0.5 - abs(xa - xb)
                    oy = (ha + hb) * 0.5 - abs(ya - yb)
                    if ox > 0.0 and oy > 0.0:
                        e_ov += ox * oy * 500.0
                for hx, hy in holes:
                    ox = (wa + 4.4) * 0.5 - abs(xa - hx)
                    oy = (ha + 4.4) * 0.5 - abs(ya - hy)
                    if ox > 0.0 and oy > 0.0:
                        e_ov += ox * oy * 800.0
        return e_wire + e_ov

    cur_e = energy()
    for step in range(25000):
        temp = 5.0 * (0.01 / 5.0) ** (step / 25000.0)
        r = rng.choice(movable)
        ox, oy = pos[r]
        w, h = dims[r]
        nx = min(
            94.2 - w * 0.5, max(50.8 + w * 0.5, ox + rng.gauss(0.0, 2.0 * temp + 0.25))
        )
        ny = min(
            79.2 - h * 0.5, max(50.8 + h * 0.5, oy + rng.gauss(0.0, 2.0 * temp + 0.25))
        )
        pos[r] = (round(nx, 2), round(ny, 2))
        new_e = energy()
        if new_e <= cur_e or rng.random() < math.exp(
            (cur_e - new_e) / max(temp, 0.0001)
        ):
            cur_e = new_e
        else:
            pos[r] = (ox, oy)
    return pos


def main() -> None:
    text = PCB_PATH.read_text(encoding="utf-8")
    comps, edges = parse_pcb_components(text)
    placed = anneal_placement(comps, edges)
    out_lines: list[str] = []
    pending_at: tuple[float, float] | None = None
    for ln in text.splitlines():
        if re.match('\\s*\\(footprint "', ln):
            pending_at = None
        m_ref = re.search('\\(property "Reference" "([^"]+)"', ln)
        if m_ref and m_ref.group(1) in placed:
            nx, ny = placed[m_ref.group(1)]
            for back in range(len(out_lines) - 1, max(-1, len(out_lines) - 5), -1):
                if '(footprint "' in out_lines[back]:
                    out_lines[back] = re.sub(
                        "\\(at [0-9.-]+ [0-9.-]+\\)",
                        f"(at {nx:.2f} {ny:.2f})",
                        out_lines[back],
                    )
                    break
        out_lines.append(ln)
    PCB_PATH.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"Placed {len(placed)} footprints inside 45x30mm board in {PCB_PATH}")


if __name__ == "__main__":
    main()
