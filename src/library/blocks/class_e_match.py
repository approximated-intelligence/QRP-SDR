from netlist_lang import Chain, Domain, Macro, Port
from parts import (
    CAP_10N_1206_C0G,
    CAP_47P_0805_C0G,
    CAP_180P_0805_C0G,
    CAP_510P_0805_C0G,
    CAP_TRIM_5_30P_JZ300,
    IND_120N_1812,
    IND_270N_1812,
    global_,
)

__doc__ = "Class-E shunt tank (+trimmer), DC block and series L-L-C to 8 ohm."
DRAIN = Port("PA switch node")
OUT = Port("matched PA output, to the T/R switch")
C1 = CAP_47P_0805_C0G("DRAIN - C1 47pF C0G - GND").silkscreen("47p")
C2 = CAP_TRIM_5_30P_JZ300("DRAIN - C2 5.5-30pF trimmer - GND").silkscreen("TRIM")
C3 = CAP_10N_1206_C0G("DRAIN - C3 10nF C0G - L1 120nH - L2 270nH - C4 510pF C0G - OUT")
L1 = IND_120N_1812(
    "DRAIN - C3 10nF C0G - L1 120nH - L2 270nH - C4 510pF C0G - OUT"
).silkscreen("120n")
L2 = IND_270N_1812(
    "DRAIN - C3 10nF C0G - L1 120nH - L2 270nH - C4 510pF C0G - OUT"
).silkscreen("270n")
C4 = CAP_510P_0805_C0G(
    "DRAIN - C3 10nF C0G - L1 120nH - L2 270nH - C4 510pF C0G - OUT"
).silkscreen("510p")
C5 = CAP_180P_0805_C0G("DRAIN - C5 180pF C0G - GND").silkscreen("180p")
drain_to_gnd_3 = Chain("DRAIN - C5 180pF C0G - GND", DRAIN - C5 - global_.GND)
drain_to_gnd = Chain("DRAIN - C1 47pF C0G - GND", DRAIN - C1 - global_.GND)
drain_to_gnd_2 = Chain("DRAIN - C2 5.5-30pF trimmer - GND", DRAIN - C2 - global_.GND)
drain_to_out = Chain(
    "DRAIN - C3 10nF C0G - L1 120nH - L2 270nH - C4 510pF C0G - OUT",
    DRAIN - C3 - L1 - L2 - C4 - OUT,
)
class_e_match = Macro(
    C1, C2, C3, L1, L2, C4, C5, domain=Domain.HF, emit=(Domain.HF,), cluster="RF_Analog"
)
