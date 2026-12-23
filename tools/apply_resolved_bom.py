"""Applies `make resolve-bom` stdout lines directly to Part classes in src/library/parts/."""

import ast
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ssot

RESOLVED_RE = re.compile(
    r"^RESOLVED\s+\[[^\]]+\]:\s+([A-Za-z0-9_]+)\s+->\s+(C\d+)\s+\(([^)]+)\)"
)
DESIGNS = (Path("src/trx_v4_ja2gqp_pure.py"), Path("src/trx_v4_unified_cell.py"))
PARTS_DIR = Path("src/library/parts")


class LcscPatcher(ast.NodeTransformer):
    """Updates lcsc keyword and removes stale @annotate decorators on resolved Part classes."""

    def __init__(self, updates: dict[str, str]) -> None:
        self.updates = updates

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        self.generic_visit(node)
        if node.name in self.updates:
            val_node = ast.Constant(value=self.updates[node.name])
            for kw in node.keywords:
                if kw.arg == "lcsc":
                    kw.value = val_node
                    break
            else:
                node.keywords.append(ast.keyword(arg="lcsc", value=val_node))
            node.decorator_list = [
                dec
                for dec in node.decorator_list
                if not (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Name)
                    and dec.func.id == "annotate"
                )
            ]
        return node


def _build_des_map() -> dict[str, str]:
    des_map: dict[str, str] = {}
    for dp in DESIGNS:
        if dp.is_file():
            for des, info in ssot.load_design(dp).get("parts", {}).items():
                cls_name = info.get("part") or info.get("class") or info.get("type")
                if isinstance(cls_name, str):
                    des_map[des] = cls_name
    return des_map


def main() -> None:
    des_map = _build_des_map()
    cls_updates: dict[str, str] = {}
    for line in sys.stdin:
        m = RESOLVED_RE.match(line.strip())
        if m and m.group(1) in des_map:
            cls_updates[des_map[m.group(1)]] = m.group(2)

    for py_file in sorted(PARTS_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        targets = {
            n.name: cls_updates[n.name]
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name in cls_updates
        }
        if not targets:
            continue
        patched = LcscPatcher(targets).visit(tree)
        ast.fix_missing_locations(patched)
        out_src = ast.unparse(patched) + "\n"
        compile(out_src, str(py_file), "exec")
        fd, tmp = tempfile.mkstemp(dir=py_file.parent, prefix=".tmp_")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(out_src)
        os.replace(tmp, py_file)
        print(f"SUCCESS: {py_file} ({targets})", flush=True)


if __name__ == "__main__":
    main()
