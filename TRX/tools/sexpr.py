"""S-expression AST wrapper backed by sexpdata (supports KiCad and Specctra DSN)."""

import sexpdata

SExpr = str | int | float | list["SExpr"]


def _to_plain(obj: object) -> SExpr:
    if isinstance(obj, list):
        return [_to_plain(item) for item in obj]
    if isinstance(obj, sexpdata.Symbol):
        val = obj.value()
        return '"' if val == "__DQUOTE__" else val
    return obj if isinstance(obj, (int, float)) else str(obj)


def _to_sexp(node: SExpr) -> object:
    """Converts SExpr AST to sexpdata objects, quoting Specctra DSN strings with delimiters (: ' " whitespace)."""
    if isinstance(node, list):
        if len(node) == 2 and node == ["string_quote", '"']:
            return [sexpdata.Symbol("string_quote"), sexpdata.Symbol('"')]
        return [_to_sexp(item) for item in node]
    if isinstance(node, (int, float)):
        return node
    if node == "" or any(ch.isspace() or ch in "()\":'" for ch in node):
        return node
    return sexpdata.Symbol(node)


def parse_sexpr(txt: str) -> list[SExpr]:
    """Parses KiCad and Specctra DSN S-expressions into nested Python lists via sexpdata."""
    fixed = txt.replace('(string_quote ")', "(string_quote __DQUOTE__)")
    return [_to_plain(item) for item in sexpdata.loads(f"({fixed})")]


def child(node: list[SExpr], head: str) -> list[SExpr] | None:
    """Returns the first child list whose car equals head."""
    for item in node[1:]:
        if isinstance(item, list) and item and (next(iter(item)) == head):
            return item
    return None


def emit_sexpr(node: SExpr) -> str:
    """Serializes an S-expression AST back to balanced text via sexpdata."""
    return sexpdata.dumps(_to_sexp(node))
