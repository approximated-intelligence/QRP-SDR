"""Generates subsystem-clustered Graphviz DOT topology from unified design TOML."""

import argparse
import os
import tempfile
from pathlib import Path

from ssot_toml import bom_rows_from_toml, load_toml, split_pin_token


def atomic_write(target: Path, content: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, target)


def load_design_graph(
    toml_path: Path,
) -> tuple[
    dict[str, dict[str, str]],
    dict[str, list[tuple[str, str]]],
    dict[str, str],
    set[str],
]:
    from ssot_toml import _iter_macros, pour_nets

    data = load_toml(toml_path)
    bom = {r["Designator"]: r for r in bom_rows_from_toml(toml_path)}
    ref_cluster = {
        ref: str(m.get("cluster", mname))
        for mname, m in _iter_macros(data)
        for ref in m.get("parts", ())
    }
    nets: dict[str, list[tuple[str, str]]] = {}
    for cur, toks in data.get("nets", {}).items():
        nets[cur] = []
        for tok in toks:
            if "." in tok:
                ref, pin_tok = tok.split(".", 1)
                nets[cur].append((ref, split_pin_token(pin_tok)))
    return (bom, nets, ref_cluster, pour_nets(data))


def build_topology_dot(
    *,
    bom: dict[str, dict[str, str]],
    nets: dict[str, list[tuple[str, str]]],
    ref_cluster: dict[str, str],
    ignored_nets: set[str] | None = None,
) -> str:
    skip_nets = set(ignored_nets) if ignored_nets is not None else set()
    clusters: dict[str, list[str]] = {}
    active_refs = {ref for nodes in nets.values() for ref, _ in nodes if ref in bom}
    for ref in sorted(active_refs):
        cname = ref_cluster.get(ref, "Other")
        label = f"{ref}\n{bom[ref].get('Comment', '')}".replace('"', "'")
        clusters.setdefault(cname, []).append(f'    "{ref}" [label="{label}"];')
    kept_nodes = {line.split('"')[1] for lines in clusters.values() for line in lines}
    edges = {
        f'  "{refs[i]}" -- "{refs[i + 1]}" [label="{net_name}"];'
        for net_name, nodes in nets.items()
        if net_name not in skip_nets
        for refs in [sorted({r for r, _ in nodes if r in kept_nodes})]
        for i in range(len(refs) - 1)
    }
    palette = ("#fef2f2", "#fffbeb", "#eff6ff", "#f0fdf4", "#f5f3ff")
    lines = [
        "graph Design_Topology {",
        '  rankdir=LR; fontname="Sans"; fontsize=10;',
        '  node [shape=box, style="rounded,filled", fillcolor="#f8fafc", fontname="Sans", fontsize=9];',
        '  edge [fontname="Sans", fontsize=8, color="#475569"];',
    ]
    for idx, (cname, clines) in enumerate(sorted(clusters.items())):
        lines.extend(
            [
                f'  subgraph "cluster_{cname}" {{',
                f'    label="{cname}"; style=filled; color="{palette[idx % len(palette)]}";',
                *clines,
                "  }",
            ]
        )
    lines.extend(sorted(edges))
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("generated/dots"))
    ns = ap.parse_args()
    bom, nets, ref_cluster, skip_nets = load_design_graph(ns.design)
    ns.out_dir.mkdir(parents=True, exist_ok=True)
    dot_path = ns.out_dir / f"{ns.design.stem}_topology.dot"
    atomic_write(
        dot_path,
        build_topology_dot(
            bom=bom, nets=nets, ref_cluster=ref_cluster, ignored_nets=skip_nets
        ),
    )
    print(f"SUCCESS (wrote {dot_path})", flush=True)


if __name__ == "__main__":
    main()
