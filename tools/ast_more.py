"""Emit files with `more`-style headers and AST-unformat `.py` files (from CLI args or stdin)."""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ) and (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:] or [ast.Pass()]
    return tree


def unformat_source(*, src: str, remove_docstrings: bool) -> str:
    """Parse Python source into an AST and emit canonical unformatted Python."""
    tree = ast.parse(src)
    if remove_docstrings:
        tree = _strip_docstrings(tree)
        ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def emit_file(*, path: Path, remove_docstrings: bool) -> None:
    """Print `more`-compatible banner and transformed/raw file contents to stdout."""
    banner = ":" * 14
    sys.stdout.write(f"{banner}\n{path}\n{banner}\n")
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".py":
        try:
            text = unformat_source(src=text, remove_docstrings=remove_docstrings)
        except SyntaxError as exc:
            sys.stderr.write(f"[ast_more] SyntaxError in {path}: {exc}\n")
    sys.stdout.write(text.rstrip("\n") + "\n\n")


def _iter_targets(cli_files: list[str]) -> list[Path]:
    """Collect file paths from positional CLI args, expanding `-` or empty args via stdin."""
    raw: list[str] = []
    if not cli_files:
        raw.extend(line.strip() for line in sys.stdin if line.strip())
    else:
        for item in cli_files:
            if item == "-":
                raw.extend(line.strip() for line in sys.stdin if line.strip())
            else:
                raw.append(item)
    return [Path(p) for p in raw if p]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream files (CLI args or stdin) with `more` headers and AST-unformat Python files."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="File paths to process (reads newline-separated paths from stdin if omitted or '-').",
    )
    parser.add_argument(
        "--strip-docstrings",
        action="store_true",
        help="Also strip module/class/function docstrings from Python ASTs.",
    )
    args = parser.parse_args()
    for p in _iter_targets(args.files):
        if not p.is_file():
            sys.stderr.write(f"[ast_more] skipping missing file: {p}\n")
            continue
        emit_file(path=p, remove_docstrings=args.strip_docstrings)


if __name__ == "__main__":
    main()
