"""Static AST, API, CLI, and SSOT code audit across tools/*.py."""

"Per-variant KiCad 10 static footprint, API, CLI, and S-expression schema audit."
import sys as _sys

from ssot import discover_designs, load_design

for _p in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3/dist-packages"):
    if _p not in _sys.path:
        _sys.path.append(_p)
import ast
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
TOOLS = sorted(Path("tools").glob("*.py"))
SEXP_ANY_RE = re.compile(
    "\\(\\s*(?:kicad_pcb|kicad_sch|footprint|symbol|pad|property|wire|global_label|pin|instances|sheet_instances|lib_symbols|zone|rule|gr_line|fp_rect|fp_line|fp_circle|net|net_class|setup|general|layers|version|paper|embedded_fonts|string_quote|segment|via|arc)\\b"
)
ALLOWED_SEXPR_TOOLS = frozenset(
    {
        "sexpr.py",
        "generate_kicad_sch.py",
        "autoroute_pcbnew.py",
        "kicad_10_audit.py",
        "design_audit.py",
        "dsn_layers.py",
    }
)
SEXP_HEAD_RE = re.compile(
    "^\\s*\\(\\s*(?:kicad_pcb|kicad_sch|footprint|symbol|pad|property|wire|global_label|pin|instances|sheet_instances|lib_symbols|zone|rule|gr_line|fp_rect|fp_line|fp_circle|net|net_class|setup|general|layers|version|paper|embedded_fonts|string_quote)\\b"
)


def _sexpr_preview(node: ast.expr) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else "X"
            for v in node.values
        )
    return ""


def check_sexpr_hygiene() -> list[str]:
    """Audits tools/*.py for hand-constructed S-expression literals or unauthorized sexpr bypasses."""
    errs: list[str] = []
    for py_p in TOOLS:
        if py_p.name in ALLOWED_SEXPR_TOOLS:
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for node in ast.walk(tree):
            line = getattr(node, "lineno", 0)
            if isinstance(node, (ast.Constant, ast.JoinedStr)):
                txt = _sexpr_preview(node)
                if txt and (SEXP_HEAD_RE.search(txt) or SEXP_ANY_RE.search(txt)):
                    errs.append(f"[RAW_SEXPR] {py_p}:{line}: {txt.strip()[:48]!r}")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and (
                    node.func.id
                    in ("parse_sexpr", "emit_sexpr", "_parse_sexpr", "_emit_sexpr")
                )
            ):
                errs.append(f"[SEXPR_BYPASS] {py_p}:{line}: {node.func.id}")
            elif isinstance(node, ast.ImportFrom) and node.module == "sexpr":
                errs.append(f"[SEXPR_IMPORT] {py_p}:{line}: imports sexpr")
    return errs


def check_pcbnew_api_calls() -> list[str]:
    """Resolves pcbnew object types per scope from constructors/factories and verifies attributes against KiCad 10."""
    try:
        import pcbnew
    except ImportError as exc:
        return [f"[PCBNEW_IMPORT] Cannot import pcbnew: {exc}"]
    ctor_types = {
        "BOARD": pcbnew.BOARD,
        "LoadBoard": pcbnew.BOARD,
        "NewBoard": pcbnew.BOARD,
        "FOOTPRINT": pcbnew.FOOTPRINT,
        "FootprintLoad": pcbnew.FOOTPRINT,
        "PAD": pcbnew.PAD,
        "ZONE": pcbnew.ZONE,
        "PCB_TRACK": pcbnew.PCB_TRACK,
        "PCB_VIA": pcbnew.PCB_VIA,
        "PCB_SHAPE": pcbnew.PCB_SHAPE,
        "PCB_TEXT": pcbnew.PCB_TEXT,
        "PCB_FIELD": pcbnew.PCB_FIELD,
    }
    iter_types = {
        "GetFootprints": pcbnew.FOOTPRINT,
        "Pads": pcbnew.PAD,
        "Zones": pcbnew.ZONE,
    }

    def _call_name(call: ast.Call) -> str:
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        if isinstance(call.func, ast.Name):
            return call.func.id
        return ""

    def _resolve_scope_types(scope: ast.AST) -> dict[str, type]:
        env: dict[str, type] = {}
        for node in ast.walk(scope):
            if isinstance(node, ast.arg) and isinstance(node.annotation, ast.Attribute):
                if (
                    isinstance(node.annotation.value, ast.Name)
                    and node.annotation.value.id == "pcbnew"
                ):
                    cls = getattr(pcbnew, node.annotation.attr, None)
                    if isinstance(cls, type):
                        env[node.arg] = cls
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                cname = _call_name(node.value)
                if cname in ctor_types:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            env[tgt.id] = ctor_types[cname]
            elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                iter_call = node.iter
                if (
                    isinstance(iter_call, ast.Call)
                    and isinstance(iter_call.func, ast.Name)
                    and (iter_call.func.id == "list")
                    and iter_call.args
                ):
                    iter_call = iter_call.args[0]
                if isinstance(iter_call, ast.Call):
                    iname = _call_name(iter_call)
                    if iname in iter_types:
                        env[node.target.id] = iter_types[iname]
        return env

    errs: list[str] = []
    for py_p in TOOLS:
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        scopes = [
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        for scope in scopes:
            env = _resolve_scope_types(scope)
            for node in ast.walk(scope):
                if not (
                    isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                ):
                    continue
                owner = node.value.id
                line = getattr(node, "lineno", 0)
                if owner == "pcbnew" and (not hasattr(pcbnew, node.attr)):
                    errs.append(
                        f"[PCBNEW_API] {py_p}:{line}: pcbnew.{node.attr} missing in KiCad {pcbnew.Version()}"
                    )
                elif owner in env and (not hasattr(env[owner], node.attr)):
                    errs.append(
                        f"[PCBNEW_API] {py_p}:{line}: {env[owner].__name__}.{node.attr} missing in KiCad {pcbnew.Version()}"
                    )
    return errs


def check_kicad_cli_flags() -> list[str]:
    """Verifies kicad-cli version and supported DRC/export flags."""
    res = subprocess.run(
        ["kicad-cli", "version"], capture_output=True, text=True, check=False
    )
    if res.returncode != 0:
        return [f"[KICAD_CLI] kicad-cli failed: {res.stderr.strip()}"]
    drc_help = subprocess.run(
        ["kicad-cli", "pcb", "drc", "--help"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return [
        f"[KICAD_CLI] flag {f!r} not in `kicad-cli pcb drc --help`"
        for f in ("--output", "--severity-all", "--exit-code-violations")
        if f not in drc_help
    ]


DESIGNATOR_LIT_RE = re.compile(
    "^(?:U_|J_|D_|Q_|R_|C_|L_|X_|Y_|SW_|TP_|LED_)[A-Za-z0-9_]+\\d+$"
)


def check_unified_design_ssot() -> list[str]:
    """Ensures active tools/*.py do not bypass src/trx_v4_*.py with legacy bom_v4_*.csv, v4_*.net, or floorplan_v4_*."""
    banned = ("bom_v4_", "floorplan_v4_", "v4_ja2gqp_pure.net", "v4_unified_cell.net")
    errs: list[str] = []
    for py_p in TOOLS:
        if py_p.name in (
            "kicad_10_audit.py",
            "collect_ssot.py",
            "code_audit.py",
            "design_audit.py",
        ):
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and any(b in node.value for b in banned)
            ):
                errs.append(
                    f"[LEGACY_SSOT_PATH] {py_p}:{getattr(node, 'lineno', 0)}: {node.value!r}"
                )
    return errs


def check_internal_call_signatures() -> list[str]:
    """Verifies positional arg counts on all calls to functions defined in tools/*.py."""
    sigs: dict[tuple[str, str], tuple[int, int]] = {}
    trees: dict[Path, ast.Module] = {}
    for py_p in TOOLS:
        t = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        trees[py_p] = t
        for node in t.body:
            if isinstance(node, ast.FunctionDef):
                n_pos = len(node.args.posonlyargs) + len(node.args.args)
                n_req = n_pos - len(node.args.defaults)
                sigs[py_p.stem, node.name] = (n_req, 999 if node.args.vararg else n_pos)
    errs: list[str] = []
    for py_p, t in trees.items():
        imported: dict[str, tuple[str, str]] = {}
        mod_alias: dict[str, str] = {}
        for node in ast.walk(t):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and ((node.module, "") in {(m, "") for m, _ in sigs})
            ):
                for a in node.names:
                    imported[a.asname or a.name] = (node.module, a.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if (a.name, "") in {(m, "") for m, _ in sigs}:
                        mod_alias[a.asname or a.name] = a.name
        for node in ast.walk(t):
            if not isinstance(node, ast.Call) or any(
                isinstance(a, ast.Starred) for a in node.args
            ):
                continue
            target: tuple[str, str] | None = None
            if isinstance(node.func, ast.Name):
                target = imported.get(node.func.id) or (
                    (py_p.stem, node.func.id)
                    if (py_p.stem, node.func.id) in sigs
                    else None
                )
            elif isinstance(node.func, ast.Attribute) and isinstance(
                node.func.value, ast.Name
            ):
                mname = mod_alias.get(node.func.value.id)
                if mname and (mname, node.func.attr) in sigs:
                    target = (mname, node.func.attr)
            if target and target in sigs:
                lo, hi = sigs[target]
                got = len(node.args)
                if not lo <= got <= hi:
                    errs.append(
                        f"[CALL_SIG] {py_p}:{getattr(node, 'lineno', 0)}: {target[0]}.{target[1]}() got {got} positional args, expects [{lo}, {hi}]"
                    )
    return errs


def check_makefile_cli_flags() -> list[str]:
    """Verifies every --flag passed to tools/*.py in Makefile is declared in that tool's argparse setup."""
    mk = Path("Makefile").read_text(encoding="utf-8")
    tool_flags: dict[str, set[str]] = {}
    for py_p in TOOLS:
        t = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        flags: set[str] = set()
        for node in ast.walk(t):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and (node.func.attr == "add_argument")
            ):
                for a in node.args:
                    if (
                        isinstance(a, ast.Constant)
                        and isinstance(a.value, str)
                        and a.value.startswith("--")
                    ):
                        flags.add(a.value)
        if flags:
            tool_flags[py_p.name] = flags
    errs: list[str] = []
    for lno, raw in enumerate(mk.splitlines(), start=1):
        m = re.search("tools/([a-zA-Z0-9_]+\\.py)\\b(.*)$", raw)
        if not m:
            continue
        tname, rest = (m.group(1), m.group(2))
        if tname not in tool_flags:
            continue
        used = set(re.findall("(--[a-z0-9-]+)", rest))
        bad = sorted(used - tool_flags[tname])
        if bad:
            errs.append(
                f"[MAKEFILE_CLI_FLAG] Makefile:{lno}: {tname} passed unknown flags {bad} (declared={sorted(tool_flags[tname])})"
            )
    return errs


def check_no_board_hardcoding() -> list[str]:
    """Fails if active tools/*.py hardcode board designators, variant names, netclass names, dims, or prefix-guessing."""
    banned_nums = {85.6, 54.0, 9.7}
    banned_strs = {
        "TRX_V4",
        "CPL_V4",
        "BOM_V4",
        "trx_v4_",
        "ja2gqp",
        "unified_cell",
        "Power_HighI",
        "RF_50Ohm",
        "Clock_RF",
        "USB_Diff",
    }
    errs: list[str] = []
    for py_p in TOOLS:
        if py_p.name in (
            "kicad_10_audit.py",
            "collect_ssot.py",
            "code_audit.py",
            "design_audit.py",
        ):
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for node in ast.walk(tree):
            line = getattr(node, "lineno", 0)
            if isinstance(node, ast.Constant):
                if isinstance(node.value, str):
                    s = node.value.strip()
                    if DESIGNATOR_LIT_RE.fullmatch(s) or any(
                        b in s for b in banned_strs
                    ):
                        errs.append(f"[HARDCODE_REF] {py_p}:{line}: {node.value!r}")
                elif isinstance(node.value, float) and node.value in banned_nums:
                    errs.append(f"[HARDCODE_DIM] {py_p}:{line}: {node.value!r}")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and (node.func.attr == "startswith")
                and isinstance(node.func.value, ast.Name)
                and (node.func.value.id in ("ref", "des", "r", "rr", "comp"))
                and node.args
                and isinstance(node.args[0], ast.Tuple)
            ):
                errs.append(
                    f"[PREFIX_GUESS] {py_p}:{line}: {node.func.value.id}.startswith(...) guesses component type from designator prefix"
                )
    return errs


def check_fail_closed_design_access() -> list[str]:
    """Flags implicit numeric/dict fallback defaults on design data spec dicts in tools/*.py."""
    spec_names = frozenset(
        {
            "brd",
            "fr",
            "fab",
            "clr",
            "_c",
            "rdef",
            "kd",
            "idef",
            "cdef",
            "perim",
            "fence",
            "star",
            "spec",
        }
    )
    errs: list[str] = []
    for py_p in TOOLS:
        if py_p.name in (
            "kicad_10_audit.py",
            "ssot.py",
            "code_audit.py",
            "design_audit.py",
        ):
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and (node.func.attr == "get")
                and isinstance(node.func.value, ast.Name)
                and (node.func.value.id in spec_names)
                and (len(node.args) == 2)
                and isinstance(node.args[1], (ast.Constant, ast.Dict, ast.Tuple))
                and (getattr(node.args[1], "value", True) is not None)
            ):
                key = getattr(node.args[0], "value", "?")
                errs.append(
                    f"[IMPLICIT_FALLBACK] {py_p}:{getattr(node, 'lineno', 0)}: {node.func.value.id}.get({key!r}, ...) invents default instead of failing closed"
                )
        for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
            has_succ = any(
                isinstance(a, ast.Attribute) and a.attr == "success"
                for a in ast.walk(fn)
            )
            has_raise = any(isinstance(r, ast.Raise) for r in ast.walk(fn))
            if has_succ and (not has_raise):
                errs.append(
                    f"[SILENT_SOLVER_FALLBACK] {py_p}:{fn.lineno}: {fn.name}() checks .success without raising on failure"
                )
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef)
            and any(
                a.arg in ("depth_mm", "width_mm", "inset_mm", "fab", "clr")
                for a in node.args.args
            )
            and node.args.defaults
        ):
            errs.append(
                f"[IMPLICIT_FALLBACK] {py_p}:{getattr(node, 'lineno', 0)}: {node.name}() defines implicit parameter defaults instead of failing closed"
            )
    return errs


def check_ast_integrity_and_empty_guards() -> list[str]:
    """Catches broken-AST leftovers: `x in ()`, `spec or {}` fallbacks, misplaced docstrings, and duplicate statements."""
    spec_vars = frozenset(
        {
            "brd",
            "fr",
            "fab",
            "clr",
            "_c",
            "rdef",
            "kd",
            "idef",
            "cdef",
            "perim",
            "fence",
            "star",
            "spec",
            "fp_spec",
        }
    )
    errs: list[str] = []
    for py_p in TOOLS:
        if py_p.name in ("kicad_10_audit.py", "code_audit.py", "design_audit.py"):
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for node in ast.walk(tree):
            line = getattr(node, "lineno", 0)
            if isinstance(node, ast.Compare) and any(
                isinstance(op, (ast.In, ast.NotIn)) for op in node.ops
            ):
                if any(
                    isinstance(c, (ast.Tuple, ast.List, ast.Set)) and len(c.elts) == 0
                    for c in node.comparators
                ):
                    errs.append(
                        f"[EMPTY_MEMBERSHIP] {py_p}:{line}: membership test against empty container literal ()"
                    )
            elif (
                isinstance(node, ast.BoolOp)
                and isinstance(node.op, ast.Or)
                and (len(node.values) == 2)
            ):
                lhs, rhs = node.values
                if (
                    isinstance(lhs, ast.Name)
                    and lhs.id in spec_vars
                    and isinstance(rhs, ast.Dict)
                    and (not rhs.keys)
                ):
                    errs.append(
                        f"[IMPLICIT_FALLBACK] {py_p}:{line}: `{lhs.id} or {{}}` silently masks missing design data spec"
                    )
            elif isinstance(node, ast.FunctionDef) and len(node.body) >= 2:
                for idx, stmt in enumerate(node.body):
                    if (
                        idx > 0
                        and isinstance(stmt, ast.Expr)
                        and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, str)
                    ):
                        errs.append(
                            f"[MISPLACED_DOCSTRING] {py_p}:{getattr(stmt, 'lineno', 0)}: string literal below executable code in {node.name}()"
                        )
                    if idx > 0 and ast.dump(stmt) == ast.dump(node.body[idx - 1]):
                        errs.append(
                            f"[DUPLICATE_STMT] {py_p}:{getattr(stmt, 'lineno', 0)}: duplicate consecutive statement in {node.name}()"
                        )
    return errs


def check_no_compile_warnings() -> list[str]:
    """Compiles every tools/*.py with warnings='error' to catch invalid regex escapes or SyntaxWarnings."""
    import warnings

    errs: list[str] = []
    for py_p in TOOLS:
        src = py_p.read_text(encoding="utf-8")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compile(src, str(py_p), "exec")
        for w in caught:
            errs.append(f"[SYNTAX_WARNING] {py_p}:{w.lineno}: {w.message}")
    return errs


def check_regex_integrity() -> list[str]:
    """Catches invalid escape sequences, double-escaped regex tokens, and malformed regex patterns in tools/*.py."""
    import warnings

    re_funcs = frozenset(
        {
            "compile",
            "search",
            "match",
            "fullmatch",
            "findall",
            "finditer",
            "sub",
            "split",
        }
    )
    double_esc = (
        "\\\\d",
        "\\\\D",
        "\\\\s",
        "\\\\S",
        "\\\\w",
        "\\\\W",
        "\\\\b",
        "\\\\B",
        "\\\\.",
    )
    errs: list[str] = []
    for py_p in TOOLS:
        src = py_p.read_text(encoding="utf-8")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tree = ast.parse(src, filename=str(py_p))
        for w in caught:
            errs.append(f"[REGEX_ESCAPE_WARN] {py_p}:{w.lineno}: {w.message}")
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and (node.func.value.id == "re")
                and (node.func.attr in re_funcs)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                pat = node.args[0].value
                line = getattr(node, "lineno", 0)
                if any(tok in pat for tok in double_esc):
                    errs.append(f"[DOUBLE_ESCAPED_REGEX] {py_p}:{line}: {pat!r}")
                try:
                    re.compile(pat)
                except re.error as exc:
                    errs.append(f"[INVALID_REGEX] {py_p}:{line}: {pat!r} -> {exc}")
    return errs


def check_dead_or_noop_loops() -> list[str]:
    """Flags for-loops in tools/*.py whose bodies have no calls/mutations/returns (e.g. truncated AST slices)."""
    errs: list[str] = []
    for py_p in TOOLS:
        if py_p.name in ("kicad_10_audit.py", "code_audit.py", "design_audit.py"):
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for node in ast.walk(tree):
            if isinstance(node, ast.For):
                has_effect = any(
                    isinstance(
                        n,
                        (
                            ast.Call,
                            ast.Return,
                            ast.Raise,
                            ast.Yield,
                            ast.YieldFrom,
                            ast.Delete,
                            ast.AugAssign,
                        ),
                    )
                    or (
                        isinstance(n, ast.Assign)
                        and any(
                            isinstance(t, (ast.Subscript, ast.Attribute))
                            for t in n.targets
                        )
                    )
                    for n in ast.walk(ast.Module(body=node.body, type_ignores=[]))
                )
                if not has_effect:
                    errs.append(
                        f"[NOOP_LOOP] {py_p}:{getattr(node, 'lineno', 0)}: for-loop body has no side effects or mutations"
                    )
    return errs


def check_no_ssot_token_hardcoding() -> list[str]:
    """Dynamically loads all design modules and fails if tools/*.py hardcodes any designator, net, macro, rule, variant, or fab/board float."""
    designs = discover_designs()
    banned_strs: set[str] = {"trx_v4_", "TRX_V4", "CPL_V4", "BOM_V4"}
    banned_nums: set[float] = set()
    for tp in designs:
        d = load_design(tp)
        banned_strs.add(str(d.get("variant", "")))
        prj = d.get("project", {})
        banned_strs.update(str(prj.get(k, "")) for k in ("name", "cpl_file"))
        banned_strs.update(str(p) for p in prj.get("banned_refs", ()))
        banned_strs.update(d.get("parts", {}).keys())
        banned_strs.update(d.get("macros", {}).keys())
        banned_strs.update(d.get("rules", {}).keys())
        banned_strs.update(d.get("nets", {}).keys())
        banned_strs.update(d.get("net_classes", {}).keys())
        brd = d.get("board", {})
        banned_nums.update(float(brd[k]) for k in ("width_mm", "height_mm") if k in brd)
        banned_nums.update(float(v) for v in brd.get("origin_mm", ()))
        banned_nums.update(float(v) for v in brd.get("fab_rules", {}).values())
    banned_strs -= {"", "*", "Default", "Plane", "edge_clearance"}
    banned_nums -= {0.0, 1.0, 2.0}
    errs: list[str] = []
    for py_p in TOOLS:
        if py_p.name in (
            "kicad_10_audit.py",
            "collect_ssot.py",
            "code_audit.py",
            "design_audit.py",
        ):
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for node in ast.walk(tree):
            line = getattr(node, "lineno", 0)
            if isinstance(node, ast.Constant):
                if isinstance(node.value, str):
                    s = node.value.strip()
                    if (
                        s in banned_strs
                        or DESIGNATOR_LIT_RE.fullmatch(s)
                        or any(
                            tok in s
                            for tok in ("trx_v4_", "TRX_V4", "CPL_V4", "BOM_V4")
                        )
                    ):
                        errs.append(
                            f"[HARDCODE_SSOT_TOKEN] {py_p}:{line}: {node.value!r} belongs in design data, not Python"
                        )
                elif isinstance(node.value, float) and node.value in banned_nums:
                    errs.append(
                        f"[HARDCODE_BOARD_NUM] {py_p}:{line}: {node.value!r} hardcodes board/fab dimension"
                    )
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and (node.func.attr == "startswith")
                and isinstance(node.func.value, ast.Name)
                and (node.func.value.id in ("ref", "des", "r", "rr", "comp"))
                and node.args
                and isinstance(node.args[0], ast.Tuple)
            ):
                errs.append(
                    f"[PREFIX_GUESS] {py_p}:{line}: {node.func.value.id}.startswith(...) guesses component type from designator prefix"
                )
    return errs


def check_unbound_locals() -> list[str]:
    """Statically detects local variables read before first assignment in each function scope."""

    def walk_scope(node: ast.AST):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield child
            else:
                yield child
                yield from walk_scope(child)

    errs: list[str] = []
    for py_p in TOOLS:
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            bound: set[str] = {
                a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
            }
            if fn.args.vararg:
                bound.add(fn.args.vararg.arg)
            if fn.args.kwarg:
                bound.add(fn.args.kwarg.arg)
            for n in walk_scope(fn):
                if isinstance(n, (ast.Global, ast.Nonlocal)):
                    bound.update(n.names)
                elif isinstance(n, (ast.comprehension, ast.For)):
                    bound.update(
                        t.id for t in ast.walk(n.target) if isinstance(t, ast.Name)
                    )
                elif isinstance(n, ast.ExceptHandler) and n.name:
                    bound.add(n.name)
                elif isinstance(n, ast.withitem) and n.optional_vars:
                    bound.update(
                        t.id
                        for t in ast.walk(n.optional_vars)
                        if isinstance(t, ast.Name)
                    )
                elif (
                    isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and n is not fn
                ):
                    bound.add(n.name)
                elif isinstance(n, ast.Import):
                    bound.update(a.asname or a.name.split(".")[0] for a in n.names)
                elif isinstance(n, ast.ImportFrom):
                    bound.update(a.asname or a.name for a in n.names)
            first_store: dict[str, int] = {}
            first_load: dict[str, int] = {}
            for n in walk_scope(fn):
                if (
                    isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and n is not fn
                ):
                    continue
                if isinstance(n, ast.Name) and n.id not in bound:
                    lno = getattr(n, "lineno", 0)
                    if isinstance(n.ctx, ast.Store):
                        first_store[n.id] = min(lno, first_store.get(n.id, lno))
                    elif isinstance(n.ctx, ast.Load):
                        first_load[n.id] = min(lno, first_load.get(n.id, lno))
            for var, s_line in sorted(first_store.items()):
                l_line = first_load.get(var)
                if l_line is not None and l_line < s_line:
                    errs.append(
                        f"[UNBOUND_LOCAL] {py_p}:{l_line}: {fn.name}() reads {var!r} before assignment at line {s_line}"
                    )
    return errs


def check_ty_types() -> list[str]:
    """Runs `ty check tools` when available so static type/None errors fail the audit."""
    import shutil

    if shutil.which("ty") is None:
        return []
    res = subprocess.run(
        ["ty", "check", "tools"], capture_output=True, text=True, check=False
    )
    if res.returncode == 0:
        return []
    lines = [
        ln.strip()
        for ln in (res.stdout + "\n" + res.stderr).splitlines()
        if ln.strip().startswith(("error[", "-->"))
    ]
    return [f"[TY_CHECK] {' '.join(lines[i : i + 2])}" for i in range(0, len(lines), 2)]


def check_no_global_state_or_duplicate_defs() -> list[str]:
    """Flags module global mutations, duplicate function definitions, and repeated design data loads."""
    errs: list[str] = []
    seen_funcs: dict[str, tuple[Path, str]] = {}
    for py_p in TOOLS:
        if py_p.name in ("code_audit.py", "design_audit.py", "kicad_10_audit.py"):
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Global):
                errs.append(
                    f"[GLOBAL_MUTABLE] {py_p}:{getattr(node, 'lineno', 0)}: mutates globals {node.names}"
                )
        for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
            if fn.name == "main":
                continue
            body_dump = ast.dump(ast.Module(body=fn.body, type_ignores=[]))
            if fn.name in seen_funcs:
                prev_p, prev_dump = seen_funcs[fn.name]
                if prev_dump == body_dump:
                    errs.append(
                        f"[DUPLICATE_FUNC] {py_p}:{fn.lineno}: {fn.name}() duplicates {prev_p}"
                    )
            else:
                seen_funcs[fn.name] = (py_p, body_dump)
            loads = [
                n
                for n in ast.walk(fn)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and (n.func.id == "load_design")
            ]
            if len(loads) > 1:
                errs.append(
                    f"[REPEATED_design data_LOAD] {py_p}:{fn.lineno}: {fn.name}() calls load_design() {len(loads)} times"
                )
            for loop in [
                n for n in ast.walk(fn) if isinstance(n, (ast.For, ast.While))
            ]:
                if any(
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Name)
                    and (c.func.id in ("load_design", "_fp_view"))
                    for c in ast.walk(loop)
                ):
                    errs.append(
                        f"[LOOP_design data_LOAD] {py_p}:{getattr(loop, 'lineno', 0)}: reloads design data inside loop in {fn.name}()"
                    )
            if py_p.name != "ssot.py":
                for c in ast.walk(fn):
                    if (
                        isinstance(c, ast.Constant)
                        and isinstance(c.value, str)
                        and ("([^)]+)" in c.value)
                    ):
                        errs.append(
                            f"[RAW_PIN_LABEL_REGEX] {py_p}:{getattr(c, 'lineno', 0)}: pin label regex belongs in ssot.py"
                        )
            if py_p.name == "autoplace_pcbnew.py":
                for c in ast.walk(fn):
                    if (
                        isinstance(c, ast.Attribute)
                        and isinstance(c.value, ast.Name)
                        and (c.value.id == "pcbnew")
                        and (c.attr == "PCB_TRACK")
                    ):
                        errs.append(
                            f"[OVERSPECIFIC_PRE_ROUTE] {py_p}:{getattr(c, 'lineno', 0)}: {fn.name}() creates PCB_TRACK during placement"
                        )
    return errs


def check_no_float_as_int_hacks() -> list[str]:
    """Flags manual 1e6 integer-scaling hacks (use pcbnew.FromMM/ToMM) and undeclared physical margin floats."""
    scale_factors = {1000000, 1000000000}
    magic_margins = {0.8, 0.7, 0.55, 0.45, 0.35, 0.26, 2.6, 0.75}
    exempt = {
        "kicad_10_audit.py",
        "code_audit.py",
        "design_audit.py",
        "generate_kicad_sch.py",
        "spice_verify.py",
    }
    errs: list[str] = []
    for py_p in TOOLS:
        if py_p.name in exempt:
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for node in ast.walk(tree):
            line = getattr(node, "lineno", 0)
            if isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Mult, ast.Div, ast.FloorDiv)
            ):
                for side in (node.left, node.right):
                    if isinstance(side, ast.Constant) and side.value in scale_factors:
                        errs.append(
                            f"[FLOAT_INT_SCALE_HACK] {py_p}:{line}: manual {side.value!r} scaling; use pcbnew.FromMM/ToMM or design data units"
                        )
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, float)
                and (node.value in magic_margins)
            ):
                errs.append(
                    f"[HARDCODE_MARGIN_FLOAT] {py_p}:{line}: magic margin {node.value!r} belongs in design [rules.'*'] or [board.fab_rules]"
                )
    return errs


def check_positional_arity() -> list[str]:
    """Flags functions with >5 positional args, defaulted positional args, or mixed pos/kw-only args."""
    exempt = {"kicad_10_audit.py", "code_audit.py", "design_audit.py"}
    errs: list[str] = []
    for py_p in TOOLS:
        if py_p.name in exempt:
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.args.vararg is None:
                pos = [
                    a.arg
                    for a in (*node.args.posonlyargs, *node.args.args)
                    if a.arg not in {"self", "cls"}
                ]
                kw = [a.arg for a in node.args.kwonlyargs]
                n_def = len(node.args.defaults)
                all_names = ", ".join(pos + kw)
                if n_def > 0:
                    errs.append(
                        f"[POS_DEFAULT_ARG] {py_p}:{node.lineno}: {node.name} has {n_def} defaulted positional arg(s) | SUGGEST: def {node.name}(*, {all_names})"
                    )
                elif kw and pos:
                    errs.append(
                        f"[MIXED_POS_KW] {py_p}:{node.lineno}: {node.name} mixes positional ({len(pos)}) & kw-only ({len(kw)}) args | SUGGEST: def {node.name}(*, {all_names})"
                    )
                elif len(pos) > 5:
                    errs.append(
                        f"[MAX_POS_ARGS] {py_p}:{node.lineno}: {node.name} has {len(pos)} positional args (max 5) | SUGGEST: def {node.name}(*, {all_names})"
                    )
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and (len(node.args) > 5)
            ):
                errs.append(
                    f"[MAX_POS_CALL] {py_p}:{node.lineno}: {node.func.id}() called with {len(node.args)} positional args (max 5; use keyword arguments)"
                )
    return errs


def check_ast_hygiene_and_params() -> list[str]:
    """Enforces immutable module globals, print(flush=True), match/case over 3+ if/elif, and no dead/overwritten params."""
    exempt = {"kicad_10_audit.py", "code_audit.py", "design_audit.py"}
    errs: list[str] = []
    for py_p in TOOLS:
        if py_p.name in exempt:
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for st in tree.body:
            val_n = st.value if isinstance(st, (ast.Assign, ast.AnnAssign)) else None
            if isinstance(val_n, (ast.Dict, ast.List, ast.Set)):
                errs.append(
                    f"[MUTABLE_GLOBAL] {py_p}:{st.lineno}: mutable module-level {type(val_n).__name__}; use tuple/frozenset/MappingProxyType"
                )
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and (n.func.id == "print")
            ):
                has_flush = any(
                    kw.arg == "flush"
                    and isinstance(kw.value, ast.Constant)
                    and (kw.value.value is True)
                    for kw in n.keywords
                )
                if not has_flush and (not any(kw.arg is None for kw in n.keywords)):
                    errs.append(
                        f"[PRINT_NO_FLUSH] {py_p}:{n.lineno}: print() missing flush=True"
                    )
            elif isinstance(n, ast.Call):
                for kw in n.keywords:
                    if (
                        kw.arg is None
                        and isinstance(kw.value, ast.Call)
                        and (getattr(kw.value.func, "id", "") == "dict")
                    ):
                        errs.append(
                            f"[DICT_UNPACK_HACK] {py_p}:{n.lineno}: **dict(...) call-site workaround forbidden"
                        )
            elif isinstance(n, ast.If):
                subjs: list[str] = []
                cur: ast.AST = n
                while isinstance(cur, ast.If):
                    if (
                        isinstance(cur.test, ast.Compare)
                        and len(cur.test.ops) == 1
                        and isinstance(cur.test.ops[0], (ast.Eq, ast.In))
                    ):
                        subjs.append(ast.unparse(cur.test.left))
                    else:
                        subjs = []
                        break
                    cur = (
                        cur.orelse[0]
                        if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If)
                        else ast.Constant(value=None)
                    )
                if len(subjs) >= 3 and len(set(subjs)) == 1:
                    errs.append(
                        f"[USE_MATCH_CASE] {py_p}:{n.lineno}: use match {subjs[0]}: instead of 3+ branch if/elif chain"
                    )
            elif isinstance(n, ast.FunctionDef):
                if len(n.body) == 1 and isinstance(n.body[0], ast.Pass):
                    continue
                all_args = (*n.args.posonlyargs, *n.args.args, *n.args.kwonlyargs)
                params = [a.arg for a in all_args if a.arg not in {"self", "cls"}]
                loaded = {
                    s.id
                    for s in ast.walk(n)
                    if isinstance(s, ast.Name) and isinstance(s.ctx, ast.Load)
                }
                for p_nm in params:
                    if p_nm not in loaded:
                        errs.append(
                            f"[DEAD_PARAM] {py_p}:{n.lineno}: {n.name}() ignores parameter {p_nm!r}"
                        )
    return errs


def check_no_solver_magic_numbers() -> list[str]:
    """Flags hardcoded penalty weights, tolerances, iteration counts, and clearance fractions inside solver functions."""
    solver_prefixes = ("solve_", "_al_", "_snap_")
    allowed_nums = {0, 1, 2, 3, -1, 0.5, -1.0, 90.0, 180.0, 270.0, 360.0}
    errs: list[str] = []
    for py_p in TOOLS:
        if py_p.name in ("kicad_10_audit.py", "code_audit.py", "design_audit.py"):
            continue
        tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
        for fn in [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name.startswith(solver_prefixes)
        ]:
            for n in ast.walk(fn):
                if (
                    isinstance(n, ast.Constant)
                    and isinstance(n.value, (int, float))
                    and (not isinstance(n.value, bool))
                    and (n.value not in allowed_nums)
                ):
                    errs.append(
                        f"[SOLVER_MAGIC_NUM] {py_p}:{getattr(n, 'lineno', 0)}: {fn.name}() hardcodes {n.value!r}; declare in design [rules.'*']"
                    )
    return errs


def run_code_audit() -> list[str]:
    return (
        check_kicad_cli_flags()
        + check_pcbnew_api_calls()
        + check_sexpr_hygiene()
        + check_unified_design_ssot()
        + check_internal_call_signatures()
        + check_makefile_cli_flags()
        + check_no_board_hardcoding()
        + check_fail_closed_design_access()
        + check_ast_integrity_and_empty_guards()
        + check_no_compile_warnings()
        + check_regex_integrity()
        + check_dead_or_noop_loops()
        + check_no_ssot_token_hardcoding()
        + check_unbound_locals()
        + check_ty_types()
        + check_no_global_state_or_duplicate_defs()
        + check_no_float_as_int_hacks()
        + (check_positional_arity() + check_ast_hygiene_and_params())
        + check_no_solver_magic_numbers()
    )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-md", type=Path, default=None)
    ns = ap.parse_args()
    errs = run_code_audit()
    if errs:
        sys.exit("FOUND CODE AUDIT ISSUES:\n" + "\n".join(f"  - {e}" for e in errs))
    msg = "SUCCESS (tools/*.py): Zero code, API, CLI, or static lint issues."
    if ns.out_md:
        ns.out_md.parent.mkdir(parents=True, exist_ok=True)
        ns.out_md.write_text(f"# Code Audit\n\n- {msg}\n", encoding="utf-8")
    print(msg)


if __name__ == "__main__":
    main()
