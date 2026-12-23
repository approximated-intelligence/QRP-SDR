from netlist_lang import Chain, Domain, Junction, Macro, Role, description
from parts import (
    CAP_10U_0805,
    CAP_100N_0402,
    IC_TPS62160DSGR,
    IND_2U2_4012,
    RES_34K8_0402,
    RES_100K_0402,
    TP_PAD_D1_5,
    global_,
)

__doc__ = "TPS62160 3.1 V buck for RAIL from VBUS_PROT."
fb = Junction("feedback divider tap: R1 from RAIL, R2 to GND")
sw = Junction("switch node: U1 SW to the inductor L1")
L1 = IND_2U2_4012("U1.SW - sw - L1 2.2uH Isat 2.3A - RAIL")
R1 = RES_100K_0402("RAIL - R1 100k - fb - R2 34.8k 0.5% - GND")
R2 = RES_34K8_0402("RAIL - R1 100k - fb - R2 34.8k 0.5% - GND")
C1 = CAP_100N_0402("100nF decoupling at U1 IN")
C2 = CAP_10U_0805("10uF bulk at U1 IN")
C3 = CAP_100N_0402("100nF decoupling on RAIL")
C4 = CAP_10U_0805("10uF bulk on RAIL")
TP1 = TP_PAD_D1_5("test point on RAIL").silkscreen("3V1!GND")


@description("TPS62160DSGR")
class U1(IC_TPS62160DSGR):
    VIN = global_.VBUS_PROT.pinout("VIN", Role.PWR)
    EN = global_.VBUS_PROT.pinout("EN", Role.PWR)
    PGND = global_.GND.pinout("PGND", Role.GND)
    AGND = global_.GND.pinout("AGND", Role.GND)
    PAD = global_.GND.pinout("GND", Role.GND)
    FB = fb.pinout("FB", Role.STRAP_GND, global_.GND)
    VOS = global_.RAIL.pinout("VOS", Role.PWR)
    PG = global_.NC


u1_lx_to_rail = Chain(
    "U1.SW - sw - L1 2.2uH Isat 2.3A - RAIL",
    U1.SW.pinout("SW", Role.SIGNAL) - sw - L1 - global_.RAIL,
)
rail_to_gnd = Chain(
    "RAIL - R1 100k - fb - R2 34.8k 0.5% - GND",
    global_.RAIL - R1 - fb - R2 - global_.GND,
)
u1_in_decoupling = Chain("100nF decoupling at U1 IN", U1.VIN - C1 - U1.PGND)
u1_in_bulk = Chain("10uF bulk at U1 IN", U1.VIN - C2 - U1.PGND)
rail_decoupling_c3 = Chain("100nF decoupling on RAIL", global_.RAIL - C3 - global_.GND)
rail_bulk_c4 = Chain("10uF bulk on RAIL", global_.RAIL - C4 - global_.GND)
rail_probe = Chain("test point on RAIL", global_.RAIL - TP1.P1)
buck_3v1 = Macro(
    U1,
    L1,
    R1,
    R2,
    C1,
    C2,
    C3,
    C4,
    TP1,
    domain=Domain.SWITCHING,
    emit=(Domain.SWITCHING,),
    cluster="Power_USB",
)
