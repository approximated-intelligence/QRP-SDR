from netlist_lang import (
    Chain,
    Domain,
    Macro,
    Port,
    Rule,
    SubBlock,
    description,
    silkscreen,
)
from parts import CONN_JACK_3_5_SJ43516, RES_100K_0402, global_

from blocks import key_input, touch_pad

__doc__ = "CW key jack with plug detect, DIT/DAH touch paddles and the KEY touch pad."
DIT = Port("dit paddle, to the MCU")
DAH = Port("dah paddle, to the MCU")
KEY = Port("straight-key touch pad, to the MCU")
DET = Port("key plug detect, to the MCU")
R1 = RES_100K_0402("RAIL - R1 100k - DET")


@description("CUI SJ-43516-SMT-TR")
class J1(CONN_JACK_3_5_SJ43516):
    S = global_.GND.silkscreen("GND")
    R2 = global_.GND
    SW = DET
    RS = global_.NC


@description("dit paddle")
@silkscreen(pad={"E1": "DIT"})
class dit(SubBlock, block=key_input):
    JACK = J1.T.silkscreen("DIT")
    MCU = DIT


@description("dah paddle")
@silkscreen(pad={"E1": "DAH"})
class dah(SubBlock, block=key_input):
    JACK = J1.R1.silkscreen("DAH")
    MCU = DAH


@description("straight-key touch pad")
@silkscreen(E1="KEY")
class key(SubBlock, block=touch_pad):
    SENSE = KEY


rail_to_det = Chain("RAIL - R1 100k - DET", global_.RAIL - R1 - DET)
thumb_paddles = Macro(
    dit.pad.E1,
    key.E1,
    dah.pad.E1,
    dit.R1,
    dah.R1,
    R1,
    dit.pad.R1,
    key.R1,
    dah.pad.R1,
    domain=Domain.DIGITAL,
    emit=(Domain.DIGITAL,),
    cluster="Audio_UI",
)
place_thumb_paddles = Rule(
    applies_to=(thumb_paddles,),
    at="S",
    edge_inset_mm=4.35,
    row=(dit.pad.E1, key.E1, dah.pad.E1),
    rot=0,
    spacing_mm=14.0,
    search_mm=6.0,
    row_dir="E_to_W",
)
captouch_paddle_labels = Rule(
    applies_to=(dit.pad.E1, key.E1, dah.pad.E1), silkscreen=False
)
