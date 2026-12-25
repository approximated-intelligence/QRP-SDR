"""The part and block library in src/library and the board it compiles to."""

from pathlib import Path

import pytest
from hier_netlist import compile_design
from lib_loader import load_library
from netlist_erc import erc
from ssot import _read_design, board_netlist, discover_designs, load_design

SRC = Path(__file__).resolve().parent.parent / "src"


def test_library_loads_every_block() -> None:
    defs = load_library(lib_dir=SRC / "library")
    blocks = {p.stem for p in (SRC / "library" / "blocks").glob("*.py")} - {"__init__"}
    assert blocks <= set(defs)


@pytest.mark.parametrize("design", discover_designs(src_dir=SRC), ids=lambda p: p.stem)
def test_board_is_erc_clean(design: Path) -> None:
    flat = board_netlist(data=load_design(design), src_dir=SRC)
    assert flat.parts
    assert erc(flat=flat) == []


def test_kicad_names() -> None:
    nets = load_design(SRC / "trx_v4_usb5v.py")["nets"]
    assert "/rx/mixer/i_p" in nets
    assert all(n.startswith("/") or n.isupper() for n in nets)


def test_tayloe_samples_i_and_q_at_opposite_phases() -> None:
    design = load_design(SRC / "trx_v4_usb5v.py")
    ref = next(
        (
            r
            for r, p in design["parts"].items()
            if str(p["value"]).startswith("74CBTLV3253")
        )
    )
    pins = {
        net: sorted(
            t.split("(")[0].split(".")[1]
            for t in design["nets"][f"/rx/mixer/{net}"]
            if t.startswith(f"{ref}.")
        )
        for net in ("i_p", "i_n", "q_p", "q_n")
    }
    assert pins == {
        "i_p": ["10", "6"],
        "i_n": ["13", "3"],
        "q_p": ["11", "5"],
        "q_n": ["12", "4"],
    }


def test_silkscreen_labels_come_from_the_blocks() -> None:
    parts = load_design(SRC / "trx_v4_usb5v.py")["parts"].values()
    pinouts, legends = (
        [p.get("pinouts") for p in parts],
        [p.get("legends") for p in parts],
    )
    assert {"1": "RX", "2": "TX", "3": "GND"} in pinouts
    assert {"1": "GND", "2": "DIT", "3": "DAH"} in pinouts
    assert all(
        {"1": label} in legends
        for label in ("BOOT0", "I_OUT HI-Z", "Q_OUT HI-Z", "DAH")
    )


BLOCKS = sorted(
    p.stem for p in (SRC / "library" / "blocks").glob("*.py") if p.stem != "__init__"
)


@pytest.mark.slow
@pytest.mark.parametrize("block", BLOCKS)
def test_block_compiles_on_its_own(block: str) -> None:
    """Each block compiles as the only use in a test top, with every port left open (NC)."""
    defs = load_library(lib_dir=SRC / "library")
    ports = dict(defs[block]).get("ports", {})
    defs["_test_top"] = {"u": {"part": block, **dict.fromkeys(ports, "global.NC")}}
    footprints = _read_design(SRC / "trx_v4_base.py")["footprints"]
    flat = compile_design(
        defs=defs, top="_test_top", custom_fps=footprints, annotation={}
    )
    assert flat.parts


def test_simulated_parts_declare_polarity() -> None:
    defs = load_library(lib_dir=SRC / "library")
    for name, d in defs.items():
        if isinstance(d, dict) and d.get("spice_model"):
            kinds = sorted(d.get("polarity", {}).values())
            assert kinds.count("cathode") == 1 and "anode" in kinds, name
