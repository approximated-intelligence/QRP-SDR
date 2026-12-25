"""Draw an ASCII hierarchy tree and rolled-up BOM from rx_node_library AST blocks."""

import argparse
import ast
import sys
from collections import Counter
from pathlib import Path

PASSIVE_PREFIXES = ("CAP_", "RES_", "IND_", "FB_", "CMC_", "MOUNT_", "MH_")
TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
LIB_DIR = REPO_ROOT / "src" / "rx_node_library"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
BLOCKS_DIR = LIB_DIR / "blocks"
PARTS_DIR = LIB_DIR / "parts"


def load_part_catalog() -> dict[str, dict[str, str]]:
    """Extract Part class metadata (value, footprint, lcsc) from parts/*.py."""
    catalog: dict[str, dict[str, str]] = {}
    for py_file in sorted(PARTS_DIR.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                meta: dict[str, str] = {"value": "", "footprint": "", "lcsc": ""}
                for kw in node.keywords:
                    key: str | None = kw.arg
                    if (
                        key is not None
                        and key in meta
                        and isinstance(kw.value, ast.Constant)
                    ):
                        meta[key] = str(kw.value.value)
                catalog[node.name] = meta
    return catalog


def parse_block(block_name: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (subblocks: [(inst, block)], parts: [(inst, part_cls)]) for a block."""
    block_path = BLOCKS_DIR / f"{block_name}.py"
    if not block_path.exists():
        return ([], [])
    tree = ast.parse(block_path.read_text(encoding="utf-8"), filename=str(block_path))
    subblocks: list[tuple[str, str]] = []
    parts: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                if isinstance(base, ast.Name) and base.id == "SubBlock":
                    for kw in node.keywords:
                        if kw.arg == "block" and isinstance(kw.value, ast.Name):
                            subblocks.append((node.name, kw.value.id))
                elif isinstance(base, ast.Name) and base.id not in ("SubBlock", "Part"):
                    parts.append((node.name, base.id))
        elif (
            isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
        ) and isinstance(node.value.func, ast.Name):
            func_name = node.value.func.id
            if func_name not in ("Port", "Junction", "Chain", "Macro", "Rule", "Bus"):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        parts.append((tgt.id, func_name))
    return (subblocks, parts)


def count_subtree_bom(
    block_name: str, bom: Counter[str], mult: int, no_passives: bool
) -> None:
    subblocks, parts = parse_block(block_name)
    for _, sub_blk in subblocks:
        count_subtree_bom(sub_blk, bom, mult, no_passives)
    for _, pcls in parts:
        if not (no_passives and pcls.startswith(PASSIVE_PREFIXES)):
            bom[pcls] += mult


def render_tree(
    block_name: str,
    catalog: dict[str, dict[str, str]],
    bom: Counter[str],
    prefix: str = "",
    inst_label: str | None = None,
    is_last: bool = True,
    no_passives: bool = False,
    compact: bool = False,
) -> None:
    connector = "" if inst_label is None else "└── " if is_last else "├── "
    header = block_name if inst_label is None else f"{inst_label} [{block_name}]"
    print(f"{prefix}{connector}{header}", flush=True)
    child_prefix = (
        "" if inst_label is None else prefix + ("    " if is_last else "│   ")
    )
    subblocks, parts = parse_block(block_name)
    items: list[tuple[str, str, str]] = [
        ("sub", inst, bname) for inst, bname in subblocks
    ] + [("part", inst, pcls) for inst, pcls in parts]
    if no_passives:
        items = [
            it
            for it in items
            if it[0] == "sub" or not it[2].startswith(PASSIVE_PREFIXES)
        ]
    if compact:
        by_blk: dict[str, list[str]] = {}
        for kind, inst, target in items:
            if kind == "sub":
                by_blk.setdefault(target, []).append(inst)
        seen_blk: set[str] = set()
        grouped: list[tuple[str, str, str, int]] = []
        for kind, inst, target in items:
            if kind == "sub":
                if target in seen_blk:
                    continue
                seen_blk.add(target)
                names = by_blk[target]
                lbl = (
                    f"{names[0]}..{names[-1]} (x{len(names)})"
                    if len(names) > 1
                    else names[0]
                )
                grouped.append((kind, lbl, target, len(names)))
            else:
                grouped.append((kind, inst, target, 1))
        for idx_g, (kind, inst, target, mult) in enumerate(grouped):
            last = idx_g == len(grouped) - 1
            if kind == "sub":
                render_tree(
                    target, catalog, bom, child_prefix, inst, last, no_passives, compact
                )
                if mult > 1:
                    count_subtree_bom(target, bom, mult - 1, no_passives)
            else:
                bom[target] += 1
                meta = catalog.get(target, {})
                details = ", ".join(
                    v for v in (meta.get("value"), meta.get("lcsc")) if v
                )
                suffix = f" ({details})" if details else ""
                print(
                    f"{child_prefix}{('└── ' if last else '├── ')}{inst}: {target}{suffix}",
                    flush=True,
                )
        return
    for idx, (kind, inst, target) in enumerate(items):
        last = idx == len(items) - 1
        if kind == "sub":
            render_tree(target, catalog, bom, child_prefix, inst, last, no_passives)
        else:
            bom[target] += 1
            meta = catalog.get(target, {})
            details = ", ".join(v for v in (meta.get("value"), meta.get("lcsc")) if v)
            suffix = f" ({details})" if details else ""
            branch = "└── " if last else "├── "
            print(f"{child_prefix}{branch}{inst}: {target}{suffix}", flush=True)


def _fmt_err(rel_path: str, exc: Exception) -> str:
    msg = str(exc)
    if msg.startswith("/"):
        return msg
    line = getattr(exc, "lineno", 1)
    return f"{rel_path}:{line}: {msg}"


def load_library_all_errors(lib_dir: Path) -> tuple[dict[str, dict], list[str]]:
    from lib_loader import BlockSrc, load_parts, read_block

    errors: list[str] = []
    try:
        defs, pins = load_parts(parts_dir=lib_dir / "parts")
    except (ValueError, TypeError, SyntaxError, OSError) as exc:
        return ({}, [_fmt_err("src/rx_node_library/parts", exc)])
    srcs: dict[str, BlockSrc] = {}
    for path in sorted((lib_dir / "blocks").glob("*.py")):
        if path.name == "__init__.py":
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            srcs[path.stem] = BlockSrc(path=path, tree=tree)
        except (ValueError, TypeError, SyntaxError, OSError) as exc:
            errors.append(_fmt_err(f"src/rx_node_library/blocks/{path.name}", exc))
    block_names = set(srcs)
    for name, src in srcs.items():
        try:
            defs[name] = read_block(
                src=src, part_defs=defs, pins=pins, blocks=block_names
            )
        except (ValueError, TypeError, SyntaxError, OSError) as exc:
            errors.append(_fmt_err(f"src/rx_node_library/blocks/{src.path.name}", exc))
    return (defs, errors)


def print_signal_flows(lib_dir: Path, top_block: str) -> None:
    defs, errors = load_library_all_errors(lib_dir)
    if errors:
        return
    print("\n=== SIGNAL FLOWS ===", flush=True)
    for bname, bdef in sorted(defs.items()):
        chains = bdef.get("chains", {})
        sig_chains = [
            (c, t) for c, t in chains.items() if t and (not t[-1].startswith("global."))
        ]
        if sig_chains:
            print(f"[{bname}]", flush=True)
            for cname, toks in sig_chains:
                print(f"  - {cname}: {' -> '.join(toks)}", flush=True)


def print_power_rails(lib_dir: Path, top_block: str) -> None:
    from hier_netlist import compile_design
    from netlist_erc import terminations

    defs, errors = load_library_all_errors(lib_dir)
    if errors:
        return
    try:
        flat = compile_design(
            defs=defs,
            top=top_block,
            custom_fps={},
            annotation={"mode": "sheet", "step": 100},
        )
    except ValueError, TypeError, SyntaxError, OSError:
        return
    decaps = [t for t in terminations(flat=flat) if t.kind == "decoupling"]
    print("\n=== POWER RAILS & LDO FANOUT ===", flush=True)
    for net, toks in sorted(flat.nets.items()):
        if net in flat.supplies or any(
            t.endswith(("/vcc", "/vdd_clk", "/avdd", "/drvdd", "/OUT")) for t in toks
        ):
            pwr_pins = [
                t
                for t in toks
                if flat.parts[t.split(".")[0]]["pin_types"][t.split(".")[1]]
                == "power_in"
            ]
            if pwr_pins:
                n_cap = sum(1 for d in decaps if net in d.supply.split("/"))
                warn = (
                    "  [CHECK LOAD: >2 power_in loads]"
                    if len(pwr_pins) > 2 and net not in flat.supplies
                    else ""
                )
                print(
                    f"  {net:<24} | loads={len(pwr_pins):<2d} | decaps={n_cap:<2d}{warn}",
                    flush=True,
                )


def run_pin_erc(lib_dir: Path, top_block: str) -> None:
    from hier_netlist import compile_design
    from netlist_erc import erc

    defs, errors = load_library_all_errors(lib_dir)
    if errors:
        print(
            f"\n=== LIBRARY AUDIT ({len(errors)} errors across {len(defs)} valid defs) ===",
            flush=True,
        )
        for err in errors:
            print(f"  {err}", flush=True)
        return
    try:
        flat = compile_design(
            defs=defs,
            top=top_block,
            custom_fps={},
            annotation={"mode": "sheet", "step": 100},
        )
    except (ValueError, TypeError, SyntaxError, OSError) as exc:
        print(f"\n=== COMPILE ERROR ===\n  {type(exc).__name__}: {exc}", flush=True)
        return
    findings = erc(flat=flat)
    print(
        f"\n=== PIN & ERC AUDIT ({len(flat.parts)} parts, {len(flat.nets)} nets) ===",
        flush=True,
    )
    if not findings:
        print("  PASS: Zero ERC or unconnected-pin issues.", flush=True)
        return
    for f in findings:
        print(f"  - [{f.rule}] {f.net}: {f.message} ({', '.join(f.pins)})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw component tree for rx_node_library."
    )
    parser.add_argument(
        "top", nargs="?", default="rx_node_if_fdm", help="Top block name"
    )
    parser.add_argument(
        "--bom", action="store_true", help="Print rolled-up BOM summary"
    )
    parser.add_argument(
        "--no-passives", action="store_true", help="Exclude passive components"
    )
    parser.add_argument("--check-pins", action="store_true", help="Run pin & ERC audit")
    parser.add_argument(
        "--compact", action="store_true", help="Collapse replicated sub-blocks"
    )
    args = parser.parse_args()
    catalog = load_part_catalog()
    bom: Counter[str] = Counter()
    render_tree(
        args.top, catalog, bom, no_passives=args.no_passives, compact=args.compact
    )
    print_signal_flows(LIB_DIR, args.top)
    print_power_rails(LIB_DIR, args.top)
    if args.bom:
        print("\n=== ROLLED-UP COMPONENT BOM ===", flush=True)
        for part_cls, qty in sorted(bom.items()):
            meta = catalog.get(part_cls, {})
            print(
                f"{qty:3d}x  {part_cls:<22}  {meta.get('value', ''):<24}  {meta.get('lcsc', '')}",
                flush=True,
            )
    if args.check_pins:
        run_pin_erc(LIB_DIR, args.top)


if __name__ == "__main__":
    main()
