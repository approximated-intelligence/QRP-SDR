from netlist_lang import Chain, Domain, Macro, Port
from parts import (
    CAP_10N_1206_C0G,
    CAP_240P_0805_C0G,
    CAP_560P_0805_C0G,
    CAP_TRIM_5_30P_TZC3,
    IND_150N_1812,
    IND_220N_1812,
    global_,
)

__doc__ = "Class-E shunt tank (+trimmer), DC block and series L-L-C to 50 ohm."
DRAIN = Port("PA switch node")
OUT = Port("matched PA output, to the T/R switch")
C1 = CAP_240P_0805_C0G("DRAIN - C1 240pF C0G - GND").silkscreen("240p")
C2 = CAP_TRIM_5_30P_TZC3("DRAIN - C2 5-30pF trimmer - GND").silkscreen("TRIM")
C3 = CAP_10N_1206_C0G("DRAIN - C3 10nF C0G - L1 150nH - L2 220nH - C4 560pF C0G - OUT")
L1 = IND_150N_1812(
    "DRAIN - C3 10nF C0G - L1 150nH - L2 220nH - C4 560pF C0G - OUT"
).silkscreen("150n")
L2 = IND_220N_1812(
    "DRAIN - C3 10nF C0G - L1 150nH - L2 220nH - C4 560pF C0G - OUT"
).silkscreen("220n")
C4 = CAP_560P_0805_C0G(
    "DRAIN - C3 10nF C0G - L1 150nH - L2 220nH - C4 560pF C0G - OUT"
).silkscreen("560p")
drain_to_gnd = Chain("DRAIN - C1 240pF C0G - GND", DRAIN - C1 - global_.GND)
drain_to_gnd_2 = Chain("DRAIN - C2 5-30pF trimmer - GND", DRAIN - C2 - global_.GND)
drain_to_out = Chain(
    "DRAIN - C3 10nF C0G - L1 150nH - L2 220nH - C4 560pF C0G - OUT",
    DRAIN - C3 - L1 - L2 - C4 - OUT,
)
class_e_match = Macro(
    C1, C2, C3, L1, L2, C4, domain=Domain.HF, emit=(Domain.HF,), cluster="RF_Analog"
)
