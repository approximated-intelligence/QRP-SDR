from netlist_lang import Chain, Domain, Macro, Port, Role, SubBlock, description
from parts import CAP_100N_0402, IC_74LVC1G04, RES_4K7_0402, RES_100K_0402, global_

from blocks import bidir_switch

__doc__ = "T/R switch: TX and RX bidirectional switches driven in anti-phase."
CTRL = Port("TX/RX select from the MCU, high = TX")
PA = Port("PA output side")
ANT = Port("antenna side, to the low-pass filter")
RX = Port("receiver side")
C1 = CAP_100N_0402("100nF decoupling at U1 VCC")
R1 = RES_100K_0402("CTRL - R1 100k - GND")


@description("74LVC1G04")
class U1(IC_74LVC1G04):
    A = CTRL.pinout("IN", Role.SIGNAL)
    GND = global_.GND.pinout("GND", Role.GND)
    VCC = global_.RAIL.pinout("VCC", Role.PWR)
    NC = global_.NC


@description("TX path switch")
class tx(SubBlock, block=bidir_switch):
    DRIVE_N = U1.Y.pinout("OUT", Role.SIGNAL)
    A = PA
    B = ANT


@description("RX path switch")
class rx(SubBlock, block=bidir_switch):
    DRIVE_N = CTRL
    A = ANT
    B = RX


u1_vcc_decoupling = Chain("100nF decoupling at U1 VCC", U1.VCC - C1 - U1.GND)
R2 = RES_4K7_0402("ANT - R2 4.7k - GND")
ant_to_gnd = Chain("ANT - R2 4.7k - GND", ANT - R2 - global_.GND)
ctrl_to_gnd = Chain("CTRL - R1 100k - GND", CTRL - R1 - global_.GND)
tr_switch = Macro(
    tx.Q1,
    tx.Q2,
    rx.Q1,
    rx.Q2,
    U1,
    C1,
    tx.R1,
    rx.R1,
    R1,
    tx.Q3,
    tx.R2,
    tx.R3,
    tx.C1,
    rx.Q3,
    rx.R2,
    rx.R3,
    rx.C1,
    R2,
    domain=Domain.HF,
    emit=(Domain.HF,),
    susceptible=(Domain.DIGITAL,),
    cluster="RF_Analog",
)
