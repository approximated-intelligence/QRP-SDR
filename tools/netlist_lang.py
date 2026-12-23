"""The vocabulary of the part and block library in src/library.

Library files are data in Python syntax. tools/lib_loader.py reads them with ast and accepts only the
statement forms it documents; nothing in src/library is imported or run by the netlist tools. This module
exists so that ruff and ty check every library file like ordinary code: an unknown part, a misspelled
pin on the right-hand side, or a wrong keyword in a class header is a type error before the compiler runs.

A part file holds one part class per datasheet:

    @description("...")
    @annotate("...")                       # optional audit note
    class IC_OPA2320AIDR(Part, value="...", footprint="...", lcsc="C2863402"):
        OUTA = Pin(1, output)
        INA_N = Pin(2, input, "-INA")      # third argument: the verbatim datasheet name

A block is a module:

    __doc__ = "..."
    RF = Port("...")                       # the block's own connection points
    i_p = Junction("...")                  # named points inside the block
    C5 = CAP_2N2_0805_C0G("...")           # a part used without a pin table
    TP1 = TP_SMD_1MM("...").silkscreen("BOOT0")   # a silkscreen label next to the part
    @description("...")
    class J1(CONN_HDR_1X03_2_54):          # a part with its pin table
        P1 = UART_RX.silkscreen("RX")      # a silkscreen label next to the pad
    @description("...")
    @silkscreen(TP1="I_OUT HI-Z")          # labels for parts inside this use of the block
    class i_filter(SubBlock, block=anti_alias):   # a sub-block with its port table
        IN = U2.OUTA
    sample_i_p = Chain("...", i_p - C5 - global_.GND)   # any binary operator links; always flattened

Pin declarations for the pin audit sit on the pin line, or on the pin where a chain uses it:

    class U1(IC_STM32U375CEU6):
        PA0 = ENC_A.pinout("PA0", Role.SIGNAL)            # optional third argument: the expected far end
    u1_vcap = Chain("...", U1.VCAP.pinout("VCAP", Role.PWR) - C7 - global_.GND)

Placement groups and rules live in the block whose parts they name, after those parts:

    mcu_block = Macro(U1, swd, C1, domain="digital", emit=("digital",), cluster="MCU_BLE")
    place_u1 = Rule(applies_to=(U1,), rot=45, max_mm={J1: 14.0})
"""

import copy
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass
from enum import StrEnum, auto
from types import ModuleType
from typing import NamedTuple, Self


def description[T](text: str, /) -> Callable[[T], T]:
    """Describes a part, a part use or a sub-block use; the text becomes the class docstring."""
    return _tag(attr="__doc__", value=text)


def annotate[T](text: str, /) -> Callable[[T], T]:
    """Attaches an audit note to a part."""
    return _tag(attr="__audit__", value=text)


def silkscreen[T](**labels: str | dict[str, str]) -> Callable[[T], T]:
    """Labels parts inside a sub-block use: REF="label", or sub_block={"REF": "label"} one level down."""
    return _tag(attr="__silkscreen__", value=labels)


def _tag[T](*, attr: str, value: object) -> Callable[[T], T]:

    def apply(obj: T) -> T:
        setattr(obj, attr, value)
        return obj

    return apply


class PinType(NamedTuple):
    """A KiCad pin electrical type."""

    name: str


input = PinType("input")
output = PinType("output")
bidirectional = PinType("bidirectional")
tri_state = PinType("tri_state")
passive = PinType("passive")
free = PinType("free")
unspecified = PinType("unspecified")
power_in = PinType("power_in")
power_out = PinType("power_out")
open_collector = PinType("open_collector")
open_emitter = PinType("open_emitter")
no_connect = PinType("no_connect")


class Link(NamedTuple):
    """A chain under construction: the operands in the order they were written."""

    items: tuple[object, ...]

    def _join(self, other: object) -> Link:
        return Link((*self.items, other))

    __sub__ = __add__ = __mul__ = __truediv__ = __floordiv__ = __mod__ = _join
    __pow__ = __matmul__ = __rshift__ = __lshift__ = __or__ = __and__ = __xor__ = _join


class Role(StrEnum):
    """What an IC pin is for, as the pin audit reports it."""

    PWR = auto()
    GND = auto()
    SIGNAL = auto()
    STRAP_GND = auto()


class Polarity(StrEnum):
    """Which junction terminal a diode or LED pin is, for simulation; its electrical type stays passive."""

    NONE = auto()
    ANODE = auto()
    CATHODE = auto()


class Domain(StrEnum):
    """The signal domain of a placement group, for the isolation rules; NONE is the unset default."""

    NONE = auto()
    HF = auto()
    UHF = auto()
    AUDIO = auto()
    DIGITAL = auto()
    SWITCHING = auto()


class Underside(StrEnum):
    """What copper may run under a part's body on its own side: CLOSED none, TIES only traces joining the part's
    own same-net pins, OPEN any net. A part use may only narrow what its library part allows."""

    CLOSED = auto()
    TIES = auto()
    OPEN = auto()


class Labelled:
    """Anything that can carry a silkscreen label: a pin line's point (next to the pad) or a part use."""

    def silkscreen(self, text: str, /) -> Self:
        labelled = copy.copy(self)
        object.__setattr__(labelled, "__silkscreen__", text)
        return labelled

    def pinout(self, signal: str, role: Role, /, *target: object) -> Self:
        """Declares an IC pin for the pin audit, on the pin's own line: its signal name and role. The audit
        traces the pin to its own net, or to the one point given (a port, junction, supply or part pin)."""
        declared = copy.copy(self)
        object.__setattr__(declared, "__pinout__", (signal, role, target))
        return declared


class Linkable(Labelled):
    """Anything a chain passes through: a point or a two-pin part."""

    def _join(self, other: object) -> Link:
        return Link((self, other))

    __sub__ = __add__ = __mul__ = __truediv__ = __floordiv__ = __mod__ = _join
    __pow__ = __matmul__ = __rshift__ = __lshift__ = __or__ = __and__ = __xor__ = _join


@dataclass(frozen=True, eq=False)
class Pin(Linkable):
    """One footprint pad: pad number (a string for named pads such as "A1"), KiCad electrical type, and the
    verbatim datasheet name when it is not a Python name. Pads that share a datasheet name are one line
    with a tuple of pads, GND = Pin((1, 8), power_in); connecting that name connects all of them."""

    pad: int | str | tuple[int | str, ...]
    kind: PinType
    annotation: str = ""
    _: KW_ONLY
    polarity: Polarity = Polarity.NONE


@dataclass(frozen=True, eq=False)
class Port(Linkable):
    """A connection point of a block, connected by the block's user."""

    description: str


@dataclass(frozen=True, eq=False)
class Junction(Linkable):
    """A named point inside a block, like a KiCad local label."""

    description: str


@dataclass(frozen=True, eq=False)
class Supply(Linkable):
    """A rail: every pin connected to it shares one net (Dirichlet)."""

    description: str
    _: KW_ONLY
    voltage: str


@dataclass(frozen=True, eq=False)
class NoConnect(Linkable):
    """Not connected: every pin connected to it stays on its own (Neumann)."""

    description: str


@dataclass(eq=False)
class Part(Labelled):
    """A part with a footprint. Its class header carries the orderable data; its body lists every pad.
    An instance takes a description: C5 = CAP_2N2_0805_C0G("..."), optionally .silkscreen("label")."""

    description: str

    def __init_subclass__(
        cls,
        *,
        value: str = "",
        footprint: str = "",
        lcsc: str = "",
        pass_power: bool = False,
        spice_model: str = "",
        spice_value: str = "",
        category: str = "",
        dnp: bool = False,
        probe: bool = False,
        underside: Underside = Underside.CLOSED,
    ) -> None:
        pass


class TwoPin(Part, Linkable):
    """A two-pad passive; in a chain it is entered at pad 1 and left at pad 2."""

    P1 = Pin(1, passive)
    P2 = Pin(2, passive)


class Probe(Part):
    """A one-pad test point or touch pad."""

    P1 = Pin(1, passive)


class Mechanical(Part):
    """A part without electrical pads, such as a mounting hole."""


class Inside(Linkable):
    """Something inside a sub-block use, named through it: a port (mcu.BLE_MODE), a part (tx.lpf.J1),
    a part pin (tx.lpf.J1.SIG) or a macro (lo.pll_clock)."""

    def __getattr__(self, name: str) -> Inside:
        raise AttributeError(name)


class _SubBlockMeta(type):
    def __getattr__(cls, name: str) -> Inside:
        raise AttributeError(name)


class SubBlock(metaclass=_SubBlockMeta):
    """A use of a block inside another block; the class body is its port table."""

    def __init_subclass__(cls, *, block: ModuleType) -> None:
        pass


class Chain(NamedTuple):
    """A described run from point to point through two-pin parts."""

    description: str
    link: Link


class Macro:
    """A placement group: parts of this block, parts or macros inside its sub-blocks, and macros of this
    block. Its name is the variable it is assigned to, and is unique on the board."""

    def __init__(
        self,
        *members: object,
        domain: Domain = Domain.NONE,
        emit: tuple[Domain, ...] = (),
        susceptible: tuple[Domain, ...] = (),
        cluster: str = "",
    ) -> None:
        self.members = members
        self.domain = domain
        self.emit = emit
        self.susceptible = susceptible
        self.cluster = cluster


class Rule:
    """A placement or design rule about this block's parts and macros. Parts, pins and macros are named
    as symbols (U1, U1.VCC, i_filter.C3, lpf); everything else is a plain value."""

    def __init__(self, **fields: object) -> None:
        self.fields = fields
