from netlist_lang import Chain, Domain, Junction, Macro, Port, Role, description
from parts import (
    CAP_1N_0402_C0G,
    CAP_100N_0402,
    IC_TLV3201AIDBVR,
    Q_2N7002,
    RES_0R05_2512,
    RES_2K7_0402,
    RES_100K_0402,
    RES_100R_0402,
    global_,
)

__doc__ = "Source shunt (in the RF hot loop) + comparator + gate kill FET."
SENSE = Port("FET source, top of the current shunt")
GATE = Port("FET gate, pulled low on over-current")
thresh = Junction("comparator threshold from the R1/R2 divider")
C1 = CAP_100N_0402("100nF decoupling at U1 V+")
C2 = CAP_100N_0402("100nF decoupling at U1 V+")
R1 = RES_100K_0402("RAIL - R1 100k - thresh - R2 2.7k - GND")
R2 = RES_2K7_0402("RAIL - R1 100k - thresh - R2 2.7k - GND")
R3 = RES_0R05_2512("SENSE - R3 50mΩ 1% - GND")
sense_f = Junction("shunt voltage after the R4/C3 filter, comparator input")
R4 = RES_100R_0402("SENSE - R4 100R - sense_f")
C3 = CAP_1N_0402_C0G("sense_f - C3 1nF C0G - GND")
sense_filter = Chain("SENSE - R4 100R - sense_f", SENSE - R4 - sense_f)
sense_f_to_gnd = Chain("sense_f - C3 1nF C0G - GND", sense_f - C3 - global_.GND)


@description("TLV3201AIDBVR")
class U1(IC_TLV3201AIDBVR):
    V_N = global_.GND.pinout("V-", Role.GND)
    IN_P = sense_f.pinout("IN+", Role.SIGNAL)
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
    "RAIL - R1 100k - thresh - R2 2.7k - GND",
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
    R4,
    C3,
    domain=Domain.HF,
    susceptible=(Domain.HF,),
    cluster="RF_Analog",
)
