from netlist_lang import Chain, Domain, Junction, Macro, Port, Role, Rule, description
from parts import (
    CAP_10U_0603,
    CAP_10U_0805,
    CAP_100N_0402,
    D_BAT54,
    IC_SN74AHCT1G125DCKR,
    IND_2U2_0603,
    IND_10U_1812,
    Q_EPC2037,
    RES_1K_0402,
    RES_10K_0402,
    RES_10R_0402,
    RES_100K_0402,
    TP_PAD_D1_5,
    global_,
)

__doc__ = "EPC2037 switch, gate driver with filtered 5 V, drain feed choke + decoupling, drain detector."
IN = Port("gate drive in, from the PLL clock CLK2")
GATE = Port("FET gate, also pulled low by the OCP kill FET")
SOURCE = Port("FET source, to the OCP current shunt")
DRAIN = Port("switch node, to the class-E match and tank")
DRAIN_DET = Port("VPA divided by R2/R3 for the MCU ADC, clamped to RAIL by D1")
drv = Junction("gate driver output before the gate resistor R1")
gd_vcc = Junction("gate-driver supply after the L1 filter")
R1 = RES_10R_0402("drv - R1 10R - GATE")
C1 = CAP_100N_0402("AUX5 - L1 2.2uH >=1A <=50mR - gd_vcc - C1 100nF - GND")
C2 = CAP_10U_0603("gd_vcc - C2 10uF - GND")
L1 = IND_2U2_0603("AUX5 - L1 2.2uH >=1A <=50mR - gd_vcc - C1 100nF - GND")
L2 = IND_10U_1812("VPA - L2 10uH RF choke - DRAIN")
C3 = CAP_100N_0402("100nF decoupling on VPA")
C4 = CAP_100N_0402("100nF decoupling on VPA")
C5 = CAP_10U_0805("10uF bulk on VPA")
C6 = CAP_10U_0805("10uF bulk on VPA")
R2 = RES_10K_0402("VPA - R2 10k - DRAIN_DET")
R3 = RES_1K_0402("DRAIN_DET - R3 1k - GND")
R4 = RES_100K_0402("IN - R4 100k - GND")
TP1 = TP_PAD_D1_5("test point on drv").silkscreen("GATE HI-Z")


@description("EPC2037")
class Q1(Q_EPC2037):
    G = GATE.pinout("GATE", Role.SIGNAL, drv)
    S = SOURCE.pinout("SOURCE", Role.STRAP_GND, global_.GND)
    D = DRAIN.pinout("DRAIN", Role.SIGNAL)


@description("SN74AHCT1G125DCKR")
class U1(IC_SN74AHCT1G125DCKR):
    OE = global_.GND.pinout("OE", Role.GND)
    GND = global_.GND.pinout("GND", Role.GND)
    A = IN.pinout("A", Role.SIGNAL)
    Y = drv.pinout("Y", Role.SIGNAL, GATE)
    VCC = gd_vcc.pinout("VCC", Role.PWR)


@description("BAT54C dual Schottky, common cathode")
class D1(D_BAT54):
    A1 = DRAIN_DET
    K = global_.RAIL
    A2 = global_.NC


drv_to_gate = Chain("drv - R1 10R - GATE", drv - R1 - GATE)
aux5_to_gnd = Chain(
    "AUX5 - L1 2.2uH >=1A <=50mR - gd_vcc - C1 100nF - GND",
    global_.AUX5 - L1 - gd_vcc - C1 - global_.GND,
)
gd_vcc_to_gnd = Chain("gd_vcc - C2 10uF - GND", gd_vcc - C2 - global_.GND)
vpa_to_drain = Chain("VPA - L2 10uH RF choke - DRAIN", global_.VPA - L2 - DRAIN)
vpa_decoupling_c3 = Chain("100nF decoupling on VPA", global_.VPA - C3 - global_.GND)
vpa_decoupling_c4 = Chain("100nF decoupling on VPA", global_.VPA - C4 - global_.GND)
vpa_bulk_c5 = Chain("10uF bulk on VPA", global_.VPA - C5 - global_.GND)
vpa_bulk_c6 = Chain("10uF bulk on VPA", global_.VPA - C6 - global_.GND)
vpa_to_drain_det = Chain("VPA - R2 10k - DRAIN_DET", global_.VPA - R2 - DRAIN_DET)
drain_det_to_gnd = Chain("DRAIN_DET - R3 1k - GND", DRAIN_DET - R3 - global_.GND)
drv_probe = Chain("test point on drv", drv - TP1.P1)
pa_stage = Macro(
    Q1,
    U1,
    R1,
    C1,
    C2,
    L1,
    L2,
    C3,
    C4,
    C5,
    C6,
    R2,
    R3,
    D1,
    TP1,
    R4,
    domain=Domain.HF,
    emit=(Domain.HF,),
    susceptible=(Domain.SWITCHING, Domain.DIGITAL, Domain.UHF),
    cluster="RF_Analog",
)
place_l2 = Rule(applies_to=(L2,), max_mm={C4: 5.0, C3: 5.0})
pa_drain_filter = Rule(
    type="supply_filter",
    pin=Q1.D,
    from_rail="VPA",
    series_prefix="L",
    decaps=(C5, C3, C4, C6),
    l_h=1e-05,
    c_f=2.02e-05,
    min_atten_db=35.0,
    at_hz=1500000.0,
)
gate_drv_filter = Rule(
    type="supply_filter",
    pin=U1.VCC,
    from_rail="AUX5",
    series_prefix="L",
    decaps=(C1, C2),
    l_h=2.2e-06,
    c_f=1.01e-05,
    min_atten_db=35.0,
    at_hz=1500000.0,
)
in_to_gnd = Chain("IN - R4 100k - GND", IN - R4 - global_.GND)
