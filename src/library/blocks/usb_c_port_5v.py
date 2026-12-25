from netlist_lang import Chain, Domain, Junction, Macro, Port, description
from parts import (
    CONN_USBC_16P_HRO,
    D_AOZ8804ADI,
    D_SMAJ15A,
    D_USBLC6_2SC6,
    FB_100R_100M_0603,
    RES_5K1_0402,
    RES_100K_0402,
    global_,
)

__doc__ = "USB-C receptacle for plain 5 V: VBUS TVS + ferrite, 5.1k Rd on CC1/CC2 behind the ESD array, D+/D- ESD."
VBUS_F = Port("VBUS after the ferrite, to the eFuse")
DP = Port("USB D+ from the connector")
DM = Port("USB D- from the connector")
BOOST = Port("PD boost request from the MCU: unused without PD, held low by R4")
vbus = Junction(
    "VBUS at the connector, before the ferrite: cable VBUS pins, TVS D1, ESD D2"
)
FB1 = FB_100R_100M_0603("vbus - FB1 50-100R @100MHz - VBUS_F")
R1 = RES_5K1_0402("D2.6 - R1 5.1k - GND")
R2 = RES_5K1_0402("D2.4 - R2 5.1k - GND")
R4 = RES_100K_0402("BOOST - R4 100k - GND")


@description("USB-C 16-pin")
class J1(CONN_USBC_16P_HRO):
    GND = global_.GND
    SHIELD = global_.GND
    VBUS = vbus
    DP1 = DP
    DP2 = DP
    DN1 = DM
    DN2 = DM
    SBU1 = global_.NC
    SBU2 = global_.NC


@description("SMAJ15A")
class D1(D_SMAJ15A):
    A = global_.GND
    K = vbus


@description("USBLC6-2SC6")
class D2(D_USBLC6_2SC6):
    GND = global_.GND
    VBUS = vbus
    I_O1_P1 = J1.CC1
    I_O2_P3 = J1.CC2


@description("AOZ8804ADI")
class D3(D_AOZ8804ADI):
    P3 = global_.GND
    P8 = global_.GND
    P1 = DP
    P4 = DM
    P9 = global_.NC
    P5 = global_.NC
    P7 = global_.NC
    P2 = global_.NC
    P10 = global_.NC
    P6 = global_.NC


vbus_to_vbus_f = Chain("vbus - FB1 50-100R @100MHz - VBUS_F", vbus - FB1 - VBUS_F)
d2_6_to_gnd = Chain("D2.6 - R1 5.1k - GND", D2.I_O1_P6 - R1 - global_.GND)
d2_4_to_gnd = Chain("D2.4 - R2 5.1k - GND", D2.I_O2_P4 - R2 - global_.GND)
boost_pulldown = Chain("BOOST - R4 100k - GND", BOOST - R4 - global_.GND)
usb_parts = Macro(
    J1,
    D1,
    D2,
    D3,
    FB1,
    R1,
    R2,
    R4,
    domain=Domain.DIGITAL,
    emit=(Domain.DIGITAL,),
    cluster="Power_USB",
)
