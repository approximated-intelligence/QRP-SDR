"""lib_loader accepts the documented statement forms and names file and line for anything else."""

from pathlib import Path

import pytest
from hier_netlist import compile_design
from lib_loader import load_library

PARTS = '\nfrom netlist_lang import NoConnect, Part, Pin, Supply, TwoPin, Underside, description, passive, power_in\n\n\nclass global_:\n    GND = Supply("ground", voltage="0")\n    NC = NoConnect("not connected")\n\n\n@description("test resistor")\nclass RES_1K(TwoPin, value="1k", footprint="Resistor_SMD:R_0402_1005Metric"):\n    pass\n\n\n@description("test header")\nclass HDR_3(\n    Part,\n    value="hdr",\n    footprint="Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical",\n    underside=Underside.CLOSED,\n):\n    SIG = Pin(1, passive)\n    GND = Pin((2, 3), power_in)\n'
TOP = '\nfrom netlist_lang import Chain, Domain, Junction, Macro, Role, Rule, description\nfrom parts import HDR_3, RES_1K, global_\n\n__doc__ = "test board"\nmid = Junction("between R1 and the header")\nR1 = RES_1K("series resistor").silkscreen("1k")\n\n\n@description("header")\nclass J1(HDR_3):\n    SIG = mid.silkscreen("SIG")\n    GND = global_.GND.pinout("GND", Role.GND)\n\n\nfeed = Chain("R1 to the header", global_.GND - R1 - mid)\nheader = Macro(J1, R1, domain=Domain.AUDIO, cluster="UI")\nplace_header = Rule(applies_to=(header,), side="bottom")\n'


def library(tmp_path: Path, top: str) -> Path:
    for sub, files in (
        ("parts", {"__init__.py": "", "test_parts.py": PARTS}),
        ("blocks", {"__init__.py": "", "top.py": top}),
    ):
        (tmp_path / sub).mkdir()
        for name, text in files.items():
            (tmp_path / sub / name).write_text(text, encoding="utf-8")
    return tmp_path


def test_compiles_tuple_pads_and_labels(tmp_path: Path) -> None:
    defs = load_library(lib_dir=library(tmp_path, TOP))
    flat = compile_design(defs=defs, top="top", custom_fps={}, annotation={})
    assert sorted(flat.nets["GND"]) == ["J1.2", "J1.3", "R1.1"]
    assert flat.parts["J1"]["pinouts"] == {"1": "SIG"}
    assert flat.parts["R1"]["legends"] == {"1": "1k"}


def test_block_macros_rules_and_pinouts(tmp_path: Path) -> None:
    defs = load_library(lib_dir=library(tmp_path, TOP))
    flat = compile_design(defs=defs, top="top", custom_fps={}, annotation={})
    assert flat.macros["header"]["parts"] == ["J1", "R1"]
    assert flat.macros["header"]["domain"] == "audio"
    assert flat.rules["place_header"] == {"applies_to": ["header"], "side": "bottom"}
    assert flat.pinouts["J1"]["pins"]["3"] == {
        "signal": "GND",
        "role": "GND",
        "target": "GND",
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (('SIG = mid.silkscreen("SIG")', "SIG2 = mid"), "has no pin SIG2"),
        (("feed = Chain(", 'mid = Junction("again")\nfeed = Chain('), "defined twice"),
        (
            ('@description("header")', '@description("header")\n@description("twice")'),
            "each at most once",
        ),
        (
            (
                '__doc__ = "test board"',
                '__doc__ = "test board"\nx = Junction("j").silkscreen("no")',
            ),
            "only a part use",
        ),
        (("header = Macro(J1, R1,", "header = Macro(J1, R9,"), "not a part"),
        (
            (
                'feed = Chain("R1 to the header", global_.GND - R1 - mid)',
                'feed = Chain("R1", global_.GND - R1 - mid.pinout("X", Role.SIGNAL))',
            ),
            "only a part pin takes",
        ),
        (("domain=Domain.AUDIO", 'domain="audio"'), "expected Domain.X"),
        (
            ("class J1(HDR_3):", "class J1(HDR_3, underside=Underside.OPEN):"),
            "may only narrow",
        ),
        (
            ("class J1(HDR_3):", 'class J1(HDR_3, underside="closed"):'),
            "expected Underside.X",
        ),
    ],
)
def test_rejects(tmp_path: Path, change: tuple[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_library(lib_dir=library(tmp_path, TOP.replace(*change)))
