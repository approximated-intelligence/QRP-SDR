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
    nets = load_design(SRC / "trx_v4_ja2gqp_pure.py")["nets"]
    assert "/rx/mixer/i_p" in nets
    assert all(n.startswith("/") or n.isupper() for n in nets)


def test_tayloe_samples_i_and_q_at_opposite_phases() -> None:
    nets = load_design(SRC / "trx_v4_ja2gqp_pure.py")["nets"]
    pins = {
        net: sorted(
            t.split("(")[0] for t in nets[f"/rx/mixer/{net}"] if t.startswith("U2201.")
        )
        for net in ("i_p", "i_n", "q_p", "q_n")
    }
    assert pins == {
        "i_p": ["U2201.10", "U2201.6"],
        "i_n": ["U2201.13", "U2201.3"],
        "q_p": ["U2201.11", "U2201.5"],
        "q_n": ["U2201.12", "U2201.4"],
    }


def test_silkscreen_labels_come_from_the_blocks() -> None:
    parts = load_design(SRC / "trx_v4_ja2gqp_pure.py")["parts"]
    assert parts["J1701"]["pinouts"] == {"1": "RX", "2": "TX", "3": "GND"}
    assert parts["J1101"]["pinouts"] == {"1": "GND", "2": "DIT", "3": "DAH"}
    assert parts["TP101"]["legends"] == {"1": "BOOT0"}
    assert parts["TP2301"]["legends"] == {"1": "I_OUT HI-Z"}
    assert parts["TP2401"]["legends"] == {"1": "Q_OUT HI-Z"}
    assert parts["E1501"]["legends"] == {"1": "DAH"}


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
