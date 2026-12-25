from netlist_lang import Chain, Domain, Junction, Macro, Port, Rule, description
from parts import (
    CAP_100N_0402,
    CAP_360P_0805_C0G,
    D_BAT54,
    IND_390N_1812,
    TP_INLINE_0_9X1_1,
    global_,
)

__doc__ = "RX impedance transformer: C-L-C T inverter (high-pass, 8 to 128 ohm) matching the Tayloe input to the shared N_LPF node, with diode clamps to GND and ANALOG."
IN = Port("RX tap from the T/R switch")
OUT = Port("impedance-transformed RF, to the mixer")
mid = Junction("middle node of the C-L-C network (L1 to GND)")
C1 = CAP_360P_0805_C0G("IN - C1 360pF C0G - mid - L1 390nH - GND").silkscreen("360p")
L1 = IND_390N_1812("IN - C1 360pF C0G - mid - L1 390nH - GND").silkscreen("390n")
C2 = CAP_360P_0805_C0G("mid - C2 360pF C0G - OUT").silkscreen("360p")
C3 = CAP_100N_0402("100nF decoupling on ANALOG")
TP1 = TP_INLINE_0_9X1_1("test point on OUT").silkscreen("BPF HI-Z")


@description("BAT54C dual Schottky, common cathode")
class D1(D_BAT54):
    K = IN
    A1 = global_.GND
    A2 = global_.NC


@description("BAT54C dual Schottky, common cathode")
class D2(D_BAT54):
    A1 = IN
    K = global_.ANALOG
    A2 = global_.NC


in_to_gnd = Chain(
    "IN - C1 360pF C0G - mid - L1 390nH - GND", IN - C1 - mid - L1 - global_.GND
)
mid_to_out = Chain("mid - C2 360pF C0G - OUT", mid - C2 - OUT)
rail_decoupling_c3 = Chain(
    "100nF decoupling on ANALOG", global_.ANALOG - C3 - global_.GND
)
out_probe = Chain("test point on OUT", OUT - TP1.P1)
rx_bpf = Macro(D1, D2, C3, C1, L1, C2, TP1, domain=Domain.HF, cluster="RF_Analog")
pack_rx_bpf = Rule(applies_to=(C1, C2), max_mm={L1: 6.5})
