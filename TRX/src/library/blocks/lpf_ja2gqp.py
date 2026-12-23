from netlist_lang import Chain, Domain, Junction, Macro, Port, Rule, description
from parts import (
    CAP_10N_1206_C0G,
    CAP_27P_0603_C0G,
    CAP_47P_0603_C0G,
    CAP_360P_0805_C0G,
    CAP_430P_0805_C0G,
    CAP_910P_0603_C0G,
    CAP_TRIM_5_30P_TZC3,
    CONN_UFL,
    D_SMAJ15A,
    IND_68N_1812,
    IND_270N_1812,
    RES_1M_0402,
    TP_INLINE_0_9X1_1,
    TP_PAD_D1_5,
    global_,
)

__doc__ = "JA2GQP 5-element LPF, antenna DC block, TVS, U.FL, test points."
IN = Port("PA output from the T/R switch")
ant = Junction("antenna node: DC block C7, TVS D1, U.FL J1, test point TP3")
n1 = Junction("ladder node after L1 (C4 shunt, C3 and C5 bridge)")
n2 = Junction("ladder node after L2 (C6 shunt)")
C1 = CAP_27P_0603_C0G("IN - C1 27pF C0G - GND").silkscreen("27p")
C2 = CAP_TRIM_5_30P_TZC3("IN - C2 5-30pF trimmer - GND").silkscreen("TRIM")
L1 = IND_68N_1812("IN - L1 68nH - n1 - C4 910pF C0G - GND").silkscreen("68n")
C3 = CAP_430P_0805_C0G(
    "IN - C3 430pF C0G - n1 - L2 270nH - n2 - C6 360pF C0G - GND"
).silkscreen("430p")
C4 = CAP_910P_0603_C0G("IN - L1 68nH - n1 - C4 910pF C0G - GND").silkscreen("910p")
L2 = IND_270N_1812(
    "IN - C3 430pF C0G - n1 - L2 270nH - n2 - C6 360pF C0G - GND"
).silkscreen("270n")
C5 = CAP_47P_0603_C0G("n1 - C5 47pF C0G - n2 - C7 10nF C0G - ant - TP3.1").silkscreen(
    "47p"
)
C6 = CAP_360P_0805_C0G(
    "IN - C3 430pF C0G - n1 - L2 270nH - n2 - C6 360pF C0G - GND"
).silkscreen("360p")
C7 = CAP_10N_1206_C0G("n1 - C5 47pF C0G - n2 - C7 10nF C0G - ant - TP3.1")
TP1 = TP_INLINE_0_9X1_1("test point on IN").silkscreen("!RF 8Ω")
TP2 = TP_PAD_D1_5("test point on GND").silkscreen("RF GND")
TP3 = TP_INLINE_0_9X1_1("n1 - C5 47pF C0G - n2 - C7 10nF C0G - ant - TP3.1").silkscreen(
    "!RF 50Ω"
)


@description("SMAJ15A")
class D1(D_SMAJ15A):
    A = global_.GND
    K = ant


@description("U.FL-R-SMT-1")
class J1(CONN_UFL):
    GND = global_.GND
    SIG = ant


in_to_gnd = Chain("IN - C1 27pF C0G - GND", IN - C1 - global_.GND)
in_to_gnd_2 = Chain("IN - C2 5-30pF trimmer - GND", IN - C2 - global_.GND)
in_to_gnd_3 = Chain(
    "IN - L1 68nH - n1 - C4 910pF C0G - GND", IN - L1 - n1 - C4 - global_.GND
)
in_to_gnd_4 = Chain(
    "IN - C3 430pF C0G - n1 - L2 270nH - n2 - C6 360pF C0G - GND",
    IN - C3 - n1 - L2 - n2 - C6 - global_.GND,
)
n1_to_tp3_1 = Chain(
    "n1 - C5 47pF C0G - n2 - C7 10nF C0G - ant - TP3.1",
    n1 - C5 - n2 - C7 - ant - TP3.P1,
)
in_probe = Chain("test point on IN", IN - TP1.P1)
gnd_probe = Chain("test point on GND", global_.GND - TP2.P1)
R1 = RES_1M_0402("antenna static bleeder")
ant_bleeder = Chain("antenna static bleeder", ant - R1 - global_.GND)
lpf = Macro(
    C1,
    C2,
    L1,
    C3,
    C4,
    L2,
    C5,
    C6,
    C7,
    D1,
    J1,
    TP1,
    R1,
    domain=Domain.HF,
    emit=(Domain.HF,),
    susceptible=(Domain.DIGITAL,),
    cluster="RF_Analog",
)
place_j1 = Rule(applies_to=(J1,), at="E", rot=180, search_mm=0.0, edge_inset_mm=2.0)
place_tp1 = Rule(applies_to=(TP1,), west_of=TP3, max_mm={C1: 7.0})
place_tp3 = Rule(applies_to=(TP3,), west_of=J1, max_mm={J1: 7.0})
pack_tx_lpf = Rule(applies_to=(C1, C2, C3, C4, L2, C5, C6), max_mm={L1: 11.0})
