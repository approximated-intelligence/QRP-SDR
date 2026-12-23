from netlist_lang import Chain, Domain, Junction, Macro, Port, Role, description
from parts import (
    CAP_100N_0402,
    IC_TLV3201AIDBVR,
    Q_2N7002,
    RES_0R05_2512,
    RES_1K_0402,
    RES_100K_0402,
    global_,
)

__doc__ = "Source shunt (in the RF hot loop) + comparator + gate kill FET."
SENSE = Port("FET source, top of the current shunt")
GATE = Port("FET gate, pulled low on over-current")
thresh = Junction("comparator threshold from the R1/R2 divider")
C1 = CAP_100N_0402("100nF decoupling at U1 V+")
C2 = CAP_100N_0402("100nF decoupling at U1 V+")
R1 = RES_100K_0402("RAIL - R1 100k - thresh - R2 1k - GND")
R2 = RES_1K_0402("RAIL - R1 100k - thresh - R2 1k - GND")
R3 = RES_0R05_2512("SENSE - R3 50mΩ 1% - GND")


@description("TLV3201AIDBVR")
class U1(IC_TLV3201AIDBVR):
    V_N = global_.GND.pinout("V-", Role.GND)
    IN_P = SENSE.pinout("IN+", Role.SIGNAL)
    IN_N = thresh.pinout("IN-", Role.STRAP_GND, global_.GND)
    V_P = global_.RAIL.pinout("V+", Role.PWR)


@description("2N7002")
class Q1(Q_2N7002):
    G = U1.OUT.pinout("OUT", Role.SIGNAL)
    S = global_.GND
    D = GATE


u1_v_p_decoupling = Chain("100nF decoupling at U1 V+", U1.V_P - C1 - U1.V_N)
u1_v_p_decoupling_2 = Chain("100nF decoupling at U1 V+", U1.V_P - C2 - U1.V_N)
rail_to_gnd = Chain(
    "RAIL - R1 100k - thresh - R2 1k - GND",
    global_.RAIL - R1 - thresh - R2 - global_.GND,
)
sense_to_gnd = Chain("SENSE - R3 50mΩ 1% - GND", SENSE - R3 - global_.GND)
pa_ocp = Macro(
    U1,
    C1,
    C2,
    R1,
    R2,
    Q1,
    R3,
    domain=Domain.HF,
    susceptible=(Domain.HF,),
    cluster="RF_Analog",
)
