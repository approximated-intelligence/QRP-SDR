from netlist_lang import Chain, Domain, Junction, Macro, Port, description
from parts import (
    CAP_1U_0603,
    CONN_USBC_16P_HRO,
    D_AOZ8804ADI,
    D_SMAJ15A,
    D_USBLC6_2SC6,
    FB_100R_100M_0603,
    IC_CH224Q,
    Q_2N7002,
    RES_100K_0402,
    global_,
)

__doc__ = "USB-C receptacle, VBUS TVS + ferrite, CC pull-downs with ESD, D+/D- ESD."
VBUS_F = Port("VBUS after the ferrite, to the eFuse")
DP = Port("USB D+ from the connector")
DM = Port("USB D- from the connector")
vbus = Junction(
    "VBUS at the connector, before the ferrite: cable VBUS pins, TVS D1, ESD D2"
)
FB1 = FB_100R_100M_0603("vbus - FB1 50-100R @100MHz - VBUS_F")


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
BOOST = Port("PD boost request from the MCU: high asks for 9 V")
cfg1 = Junction("CH224Q CFG1: R3 100k to VHV holds 5 V, Q1 pulls it low for 9 V")
C1 = CAP_1U_0603("1uF 50 V at U2 VHV")
R3 = RES_100K_0402("vbus - R3 100k - cfg1")
R4 = RES_100K_0402("BOOST - R4 100k - GND")


@description("CH224Q USB PD sink")
class U2(IC_CH224Q):
    VHV = vbus
    VBUS = vbus
    CC1 = D2.I_O1_P6
    CC2 = D2.I_O2_P4
    CFG1 = cfg1
    CFG2_SCL = global_.GND
    CFG3_SDA = global_.GND
    DP = global_.NC
    DM = global_.NC
    PG = global_.NC
    GND = global_.GND


@description("2N7002")
class Q1(Q_2N7002):
    G = BOOST
    S = global_.GND
    D = cfg1


u2_vhv_decoupling = Chain("1uF 50 V at U2 VHV", vbus - C1 - global_.GND)
cfg1_pullup = Chain("vbus - R3 100k - cfg1", vbus - R3 - cfg1)
boost_pulldown = Chain("BOOST - R4 100k - GND", BOOST - R4 - global_.GND)
usb_parts = Macro(
    J1,
    D1,
    D2,
    D3,
    FB1,
    U2,
    C1,
    R3,
    R4,
    Q1,
    domain=Domain.DIGITAL,
    emit=(Domain.DIGITAL,),
    cluster="Power_USB",
)
