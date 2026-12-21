"""Runs ngspice AC, DC, EER IMD3, and Class-E PA benches via spicelib.SpiceEditor and RawRead."""

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
from spicelib import RawRead, SimRunner, SpiceEditor
from spicelib.simulators.ngspice_simulator import NGspiceSimulator


def _find_design_toml(cir_path: Path) -> Path:
    from ssot_toml import discover_design_tomls

    variant = cir_path.parent.name.removeprefix("generated_")
    for t in discover_design_tomls():
        if t.stem.endswith(variant):
            return t
    raise FileNotFoundError(
        f"No design TOML matching variant {variant!r} for {cir_path}"
    )


def build_base_editor(
    *,
    cir_path: Path,
    excluded: set[str] | None = None,
    models: dict[str, str] | None = None,
) -> SpiceEditor:
    """Loads KiCad-exported .cir into spicelib.SpiceEditor and strips unmodeled stubs."""
    net = SpiceEditor(str(cir_path))
    skip = excluded or set()
    for comp in list(net.get_components()):
        if comp in skip or not any(comp.startswith(p) for p in ("R", "C", "L", "D")):
            net.remove_component(comp)
    for mname, mspec in (models or {}).items():
        net.add_instruction(f".model {mname} {mspec}")
    net.add_instruction(
        ".options reltol=1e-3 abstol=1e-10 vntol=1e-5 chgtol=1e-12 gmin=1e-10 rshunt=1e12 method=gear"
    )
    return net


def _eval_bench_checks(
    raw: RawRead, checks: list[dict], cname: str, errs: list[str]
) -> None:
    items = (
        [{"label": k, **v} for k, v in checks.items()]
        if isinstance(checks, dict)
        else checks
    )
    for chk in items:
        m, lbl = (chk["metric"], chk.get("label", chk["metric"]))
        match m:
            case "ac_gain_min":
                db, _ = _ac_db_deg(raw, chk["node"], float(chk["f_hz"]))
                if db + float(chk.get("offset_db", 0.0)) < float(chk["min"]):
                    errs.append(
                        f"{cname}: {lbl}={db + float(chk.get('offset_db', 0.0)):.2f}dB < {chk['min']}dB"
                    )
            case "ac_diff_min":
                v1, _ = _ac_db_deg(raw, chk["node"], float(chk["f1_hz"]))
                v2, _ = _ac_db_deg(raw, chk["node"], float(chk["f2_hz"]))
                if v1 - v2 < float(chk["min"]):
                    errs.append(f"{cname}: {lbl}={v1 - v2:.2f}dB < {chk['min']}dB")
            case "ac_atten_min":
                db, _ = _ac_db_deg(raw, chk["node"], float(chk["f_hz"]))
                if -db < float(chk["min"]):
                    errs.append(f"{cname}: {lbl}={-db:.2f}dB < {chk['min']}dB")
            case _:
                match m:
                    case "ac_phase_max":
                        _, deg = _ac_db_deg(raw, chk["node"], float(chk["f_hz"]))
                        if abs(deg) > float(chk["max"]):
                            errs.append(
                                f"{cname}: {lbl}={abs(deg):.1f}deg > {chk['max']}deg"
                            )
                    case "dc_curr_range":
                        val = abs(float(_trace(raw, chk["src"])[0]))
                        if not float(chk["min"]) <= val <= float(chk["max"]):
                            errs.append(
                                f"{cname}: {lbl}={val * 1000.0:.2f}mA outside [{chk['min'] * 1000.0}, {chk['max'] * 1000.0}]mA"
                            )
                    case "dc_node_range":
                        val = float(_trace(raw, f"v({chk['node']})"))
                        if not float(chk["min"]) <= val <= float(chk["max"]):
                            errs.append(
                                f"{cname}: {lbl}={val:.3f}V outside [{chk['min']}, {chk['max']}]V"
                            )
                    case _:
                        match m:
                            case "dc_node_max":
                                val = float(_trace(raw, f"v({chk['node']})"))
                                if val > float(chk["max"]):
                                    errs.append(
                                        f"{cname}: {lbl}={val:.2f}V > {chk['max']}V"
                                    )
                            case "tran_max":
                                val = float(np.max(_trace(raw, chk["expr"])))
                                if val > float(chk["max"]):
                                    errs.append(
                                        f"{cname}: {lbl}={val:.2f}V > {chk['max']}V"
                                    )
                            case "tran_diff_max":
                                val = float(
                                    np.max(
                                        _trace(raw, chk["pos"])
                                        - _trace(raw, chk["neg"])
                                    )
                                )
                                if val > float(chk["max"]):
                                    errs.append(
                                        f"{cname}: {lbl}={val:.2f}V > {chk['max']}V"
                                    )


def run_editor_raw(
    *,
    base: SpiceEditor,
    instructions: tuple[str, ...],
    tdir: Path,
    tag: str,
    errs: list[str] | None = None,
) -> RawRead | None:
    """Runs an ngspice simulation bench via spicelib.SimRunner and NGspiceSimulator."""
    ed = copy.deepcopy(base)
    ed.add_instructions(*instructions)
    runner = SimRunner(
        output_folder=str(tdir), simulator=NGspiceSimulator, verbose=False
    )
    raw_p, log_p = runner.run_now(ed, run_filename=f"{tag}.cir")
    if raw_p is None or not Path(raw_p).exists() or Path(raw_p).stat().st_size == 0:
        detail = (
            Path(log_p).read_text(encoding="utf-8").strip()
            if log_p and Path(log_p).exists()
            else "no raw output"
        )
        msg = f"[{tag}] ngspice failed: {detail}"
        if errs is not None:
            errs.append(msg)
            return None
        sys.exit(msg)
    return RawRead(str(raw_p))


def _trace(raw: RawRead, name: str) -> np.ndarray:
    by_lower = {t.lower(): t for t in raw.get_trace_names()}
    key = by_lower.get(name.lower())
    if key is None:
        sys.exit(
            f"Trace {name!r} missing in ngspice .raw (available={raw.get_trace_names()})"
        )
    return np.asarray(raw.get_trace(key).get_wave())


def _ac_db_deg(raw: RawRead, node: str, f_hz: float) -> tuple[float, float]:
    freqs = np.real(_trace(raw, "frequency"))
    idx = int(np.argmin(np.abs(freqs - f_hz)))
    val = complex(_trace(raw, f"v({node})")[idx])
    db = 20.0 * float(np.log10(max(abs(val), 1e-30)))
    deg = float(np.degrees(np.angle(val)))
    return (db, deg)


def verify_cir(*, cir_path: Path, design_path: Path | None = None) -> list[str]:
    from ssot_toml import exception_refs, load_toml

    dp = design_path or _find_design_toml(cir_path)
    data = load_toml(dp) if dp and dp.exists() else {}
    excluded = exception_refs(data=data, tag="spice", kind="skip")
    benches = data.get("spice", {}).get("benches", {})
    base = build_base_editor(
        cir_path=cir_path,
        excluded=excluded,
        models=data.get("spice", {}).get("models", {}),
    )
    errs: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for tag, bdef in benches.items():
            raw = run_editor_raw(
                base=base,
                instructions=(*bdef.get("sources", ()), bdef["analysis"]),
                tdir=tdir,
                tag=tag,
                errs=errs,
            )
            if raw is not None:
                _eval_bench_checks(raw, bdef.get("checks", ()), cir_path.name, errs)
    return errs


def main() -> None:
    import argparse

    from ssot_toml import discover_design_tomls, load_toml, project_meta

    ap = argparse.ArgumentParser()
    ap.add_argument("--netlist", type=Path, action="append", default=[])
    ns = ap.parse_args()
    cirs = ns.netlist or [
        Path(f"generated_{t.stem.split('_', 2)[-1]}")
        / f"{project_meta(load_toml(t))['name']}.cir"
        for t in discover_design_tomls()
    ]
    errs = [e for cp in cirs if cp.exists() for e in verify_cir(cir_path=cp)]
    if errs:
        sys.exit("\n".join(f"ERROR: {e}" for e in errs))
    print(
        "SUCCESS: ngspice KiCad-exported .cir RF, IMD3, VHF, and PSRR checks passed.",
        flush=True,
    )


if __name__ == "__main__":
    main()
