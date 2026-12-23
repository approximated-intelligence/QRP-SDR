"""The T/R switch in ngspice, with parts and wiring taken from the compiled board, so a circuit change is simulated too.

The PA is an ideal tuned source, the low-pass filter with the antenna is 8 ohm and the receive mixer is 128 ohm. The FET, PNP
and diode models are approximations made from datasheet values, and layout parasitics are not included.
"""

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from ssot import load_design

SRC = Path(__file__).resolve().parent.parent / "src"
PA, ANT, RX, MIXER = ("/tx/pa/RF_OUT", "/tx/lpf/IN", "/rx/IN", "/rx/match/OUT")
ENABLE = "/buck_env/EN"
SUPPLIES = {"RAIL": 3.1, "ANALOG": 3.0}
LOAD, MIXER_LOAD, INDUCTOR_Q = (8.0, 128.0, 60.0)
SI = {
    "p": 1e-12,
    "n": 1e-09,
    "u": 1e-06,
    "m": 0.001,
    "": 1.0,
    "k": 1000.0,
    "M": 1000000.0,
}
MIXER_PART = "74CBTLV3253"
MODELS = ".model IRLML6344 VDMOS nchan vto={vth} kp=60 rd=8m rs=8m rg=2 cgdmax=250p cgdmin=40p cgs=600p a=0.6 cjo=180p m=0.4 vj=0.7 is=1e-12 rb=20m bv=30\n.model MMBT3906 PNP is=1.4e-14 bf=150 br=4 cje=8p cjc=9p tf=0.4n tr=100n rb=10 vaf=18\n.model BAT54C D is=2e-7 rs=1.2 cjo=11p n=1.03 bv=30"


class Circuit:
    """The switch, receive match and clamp of one board as ngspice cards."""

    def __init__(self, design: str) -> None:
        board = load_design(SRC / f"{design}.py")
        self.parts: dict[str, dict] = board["parts"]
        self.pins: dict[str, dict[str, str]] = {}
        for net, tokens in board["nets"].items():
            for ref, pad, name in re.findall(
                "(\\w+)\\.(\\w+)(?:\\((.+?)\\))?", " ".join(tokens)
            ):
                self.pins.setdefault(ref, {})[name or pad] = net
        self.nodes = {"GND": "0"}

    def node(self, net: str) -> str:
        return self.nodes.setdefault(net, f"n{len(self.nodes)}")

    def number(self, ref: str) -> float:
        value = self.parts[ref]["value"]
        if not (m := re.match("([\\d.]+)([pnumkM]?)", value)):
            raise ValueError(f"{ref}: cannot read a number from {value!r}")
        return float(m[1]) * SI[m[2]]

    def wanted(self, ref: str) -> bool:
        nets = self.pins[ref].values()
        inside = any(n == RX or n.startswith(("/tx/trsw/", "/rx/match/")) for n in nets)
        bleed = ref.startswith("R") and ANT in nets
        skip = ref.startswith(("TP", "J")) or self.parts[ref]["value"].startswith(
            MIXER_PART
        )
        return (inside or bleed) and (not skip)

    def cards(self, freq: float) -> list[str]:
        return [
            c
            for ref in sorted(self.pins)
            if self.wanted(ref)
            for c in self.card(ref, freq)
        ]

    def card(self, ref: str, freq: float) -> list[str]:
        pin = {name: self.node(net) for name, net in self.pins[ref].items()}
        match (self.parts[ref]["value"].split()[0], ref[0]):
            case ["IRLML6344" as model, _]:
                return [f"M{ref} {pin['D']} {pin['G']} {pin['S']} {model}"]
            case ["MMBT3906" as model, _]:
                return [f"Q{ref} {pin['C']} {pin['B']} {pin['E']} {model}"]
            case ["BAT54C" as model, _]:
                return [
                    f"D{ref}{a} {pin[a]} {pin['K']} {model}"
                    for a in ("A1", "A2")
                    if a in pin
                ]
            case ["74LVC1G04", _]:
                out, vcc = (pin["Y"], pin["VCC"])
                return [f"B{ref} {out} 0 V = V({vcc}) - min(V({pin['A']}), V({vcc}))"]
            case [_, "R" | "C"]:
                return [f"{ref} {pin['1']} {pin['2']} {self.number(ref):g}"]
            case [_, "L"]:
                henry = self.number(ref)
                esr = 2 * np.pi * freq * henry / INDUCTOR_Q
                return [
                    f"{ref} {pin['1']} {ref}_q {henry:g}",
                    f"R{ref} {ref}_q {pin['2']} {esr:g}",
                ]
            case _:
                value = self.parts[ref]["value"].split()
                raise ValueError(
                    f"no ngspice model for {ref} ({value}): add one to this test"
                )

    def gate_source(self, net: str) -> str:
        """The gate-source voltage of the FET whose drain is on `net` inside the switch."""
        pair = next(
            (
                p
                for ref, p in self.pins.items()
                if self.parts[ref]["value"] == "IRLML6344" and p["D"] == net
            )
        )
        return f"v({self.node(pair['G'])})-v({self.node(pair['S'])})"


def simulate(
    *, design: str, watts: float, vth: float, freq: float, transmit: bool, folder: Path
) -> dict[str, float]:
    """Steady state at one power, as loss in dB, strongest harmonic in dBc and gate-source voltages of both pairs."""
    c = Circuit(design)
    pa, ant, mixer = (c.node(n) for n in (PA, ANT, MIXER))
    amplitude = 2 * np.sqrt(2 * watts * LOAD)
    tank_c = 1 / ((2 * np.pi * freq) ** 2 * 2.7e-07)
    ends = (
        [
            f"Rs s t1 {LOAD}",
            f"Ct t1 t2 {tank_c:g}",
            f"Lt t2 {pa} 270n",
            f"Rload load 0 {LOAD}",
        ]
        if transmit
        else [f"Rs s load {LOAD}", f"Rpa {pa} 0 1meg"]
    )
    out = folder / "out.txt"
    netlist = [
        "* T/R switch",
        MODELS.format(vth=vth),
        *c.cards(freq),
        *(f"V{n} {c.node(n)} 0 {v}" for n, v in SUPPLIES.items()),
        f"Ven {c.node(ENABLE)} 0 {(SUPPLIES['RAIL'] if transmit else 0)}",
        f"Vs s 0 sin(0 {amplitude:g} {freq:g})",
        *ends,
        f"Cload {ant} load 100n",
        f"Rmix {mixer} 0 {MIXER_LOAD}",
        ".option method=gear reltol=1e-4",
        ".tran 0.7n 500u 496u 0.7n uic",
        ".control",
        "run",
        f"wrdata {out} v({ant}) v({mixer}) {c.gate_source(RX)} {c.gate_source(PA)}",
        "quit",
        ".endc",
        ".end",
    ]
    (folder / "tr.cir").write_text("\n".join(netlist) + "\n", encoding="utf-8")
    run = subprocess.run(
        ["ngspice", "-b", "tr.cir"],
        check=False,
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.exists(), run.stdout[-2000:] + run.stderr[-2000:]
    data = np.loadtxt(out)
    data = data[data[:, 0] >= data[-1, 0] - 20 / freq]
    t, (v_ant, v_mixer, vgs_rx, vgs_tx) = (data[:, 0], data[:, 1::2].T)

    def tone(v: np.ndarray, k: int) -> float:
        """The amplitude of harmonic k."""
        area = np.trapezoid(v * np.exp(-2j * np.pi * freq * k * t), t)
        return float(2 * abs(area) / (t[-1] - t[0]))

    got = (
        tone(v_ant, 1) ** 2 / (2 * LOAD)
        if transmit
        else tone(v_mixer, 1) ** 2 / (2 * MIXER_LOAD)
    )
    return {
        "loss_db": float(10 * np.log10(watts / got)),
        "harmonic_dbc": float(
            20 * np.log10(max(tone(v_ant, k) for k in range(2, 6)) / tone(v_ant, 1))
        ),
        "vgs_rx_max": float(vgs_rx.max()),
        "vgs_rx_min": float(vgs_rx.min()),
        "vgs_tx_max": float(vgs_tx.max()),
        "vgs_tx_min": float(vgs_tx.min()),
    }


CASES = [
    *(
        (design, watts, vth, freq, True)
        for design, watts in (("trx_v4_usb5v", 1.0), ("trx_v4_pd9v", 3.0))
        for freq in (7100000.0, 14175000.0)
        for vth in (0.5, 1.1)
    ),
    ("trx_v4_usb5v", 1e-09, 1.1, 14175000.0, False),
    ("trx_v4_pd9v", 1e-09, 1.1, 14175000.0, False),
]


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[tuple, dict[str, float]]:
    """All cases, four at a time: one takes about 10 s."""

    def one(case: tuple, folder: Path) -> dict[str, float]:
        design, watts, vth, freq, transmit = case
        return simulate(
            design=design,
            watts=watts,
            vth=vth,
            freq=freq,
            transmit=transmit,
            folder=folder,
        )

    folders = [tmp_path_factory.mktemp("tr") for _ in CASES]
    with ThreadPoolExecutor(4) as pool:
        return dict(zip(CASES, pool.map(one, CASES, folders), strict=True))


@pytest.mark.slow
@pytest.mark.parametrize("case", [c for c in CASES if c[-1]], ids=str)
def test_transmit(case: tuple, results: dict[tuple, dict[str, float]]) -> None:
    r = results[case]
    assert r["vgs_rx_max"] < 0.3, "the receive pair starts to turn on with the RF"
    assert r["vgs_tx_min"] > 2.0, "the transmit pair is not fully on"
    assert r["loss_db"] < 0.15
    assert r["harmonic_dbc"] < -60.0


@pytest.mark.slow
@pytest.mark.parametrize("case", [c for c in CASES if not c[-1]], ids=str)
def test_receive(case: tuple, results: dict[tuple, dict[str, float]]) -> None:
    r = results[case]
    assert r["vgs_tx_max"] < 0.3, "the transmit pair is not off"
    assert r["vgs_rx_min"] > 2.0, "the receive pair is not fully on"
    assert r["loss_db"] < 0.7
