from netlist_lang import Chain, Junction, Port, Role, description
from parts import (
    CAP_10N_0402,
    CAP_10U_0805,
    CAP_100N_0402,
    IC_TPS259541DSGR,
    RES_1M_0402,
    RES_9K53_0402,
    RES_383K_0402,
    TP_PAD_D1_5,
    global_,
)

__doc__ = "TPS259541 eFuse, 13.7 V clamp (DSG: 1 dVdt, 2 EN/UVLO, 3-4 IN, 5 OUT, 6 FLT, 7 ILM, 8 GND, 9 EP). UVLO divider from VIN."
VIN = Port("VBUS after the ferrite, eFuse input")
uvlo = Junction("EN/UVLO divider tap: R2 from VIN, R3 to GND")
C1 = CAP_10N_0402("U1.dVdt - C1 10nF - GND")
R1 = RES_9K53_0402("U1.ILIM - R1 9.53k 1% - GND")
R2 = RES_1M_0402("uvlo - R2 1M - VIN")
R3 = RES_383K_0402("uvlo - R3 383k 1% - GND")
C2 = CAP_100N_0402("100nF decoupling at U1 OUT")
C3 = CAP_10U_0805("10uF bulk at U1 OUT")
TP1 = TP_PAD_D1_5("test point on VBUS_PROT").silkscreen("VBUS!GND")
TP2 = TP_PAD_D1_5("test point on U1.FLT").silkscreen("FLT")


@description("TPS259541DSGR")
class U1(IC_TPS259541DSGR):
    IN = VIN.pinout("IN", Role.SIGNAL)
    GND = global_.GND.pinout("GND", Role.GND)
    PAD = global_.GND.pinout("PAD", Role.GND)
    EN_UVLO = uvlo.pinout("EN/UVLO", Role.STRAP_GND, global_.GND)
    OUT = global_.VBUS_PROT.pinout("OUT", Role.PWR)


u1_dvdt_to_gnd = Chain(
    "U1.dVdt - C1 10nF - GND",
    U1.dVdt.pinout("dVdt", Role.STRAP_GND, global_.GND) - C1 - global_.GND,
)
u1_ilim_to_gnd = Chain(
    "U1.ILIM - R1 9.53k 1% - GND",
    U1.ILIM.pinout("ILIM", Role.STRAP_GND, global_.GND) - R1 - global_.GND,
)
uvlo_to_vin = Chain("uvlo - R2 1M - VIN", uvlo - R2 - VIN)
uvlo_to_gnd = Chain("uvlo - R3 383k 1% - GND", uvlo - R3 - global_.GND)
u1_out_decoupling = Chain("100nF decoupling at U1 OUT", U1.OUT - C2 - U1.GND)
u1_out_bulk = Chain("10uF bulk at U1 OUT", U1.OUT - C3 - U1.GND)
vbus_prot_probe = Chain("test point on VBUS_PROT", global_.VBUS_PROT - TP1.P1)
u1_flt_probe = Chain("test point on U1.FLT", U1.FLT.pinout("FLT", Role.SIGNAL) - TP2.P1)
