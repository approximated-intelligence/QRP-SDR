"""Combined entry point running both code_audit and design_audit."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from code_audit import run_code_audit
from design_audit import _parse_cli, run_design_audit


def main() -> None:
    boms, out_md = _parse_cli()
    errs = run_code_audit() + run_design_audit(boms, out_md)
    if errs:
        sys.exit("FOUND KICAD-10 ISSUES:\n" + "\n".join(f"  - {e}" for e in errs))
    msg = f"SUCCESS ({', '.join(b.name for b in boms)}): Zero KiCad 10 footprint, API, CLI, or schema issues."
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(f"# KiCad 10 Audit\n\n- {msg}\n", encoding="utf-8")
    print(msg)


if __name__ == "__main__":
    main()
