from netlist_lang import Chain, Junction, Port, description
from parts import (
    CAP_1N8_0402_C0G,
    CAP_1N_0402_C0G,
    CAP_680P_0402_C0G,
    D_BAT54,
    RES_11K3_0402,
    RES_100R_0402,
    TP_PAD_D1_5,
    global_,
)

__doc__ = "Two-pole RC anti-alias filter with ADC kick-back RC and clamp"
IN = Port("difference amp output")
VREF = Port("mid-rail reference")
OUT = Port("filtered baseband, to the ADC pin")
n1 = Junction("first RC node, its cap returns to the input")
n2 = Junction("second RC node, its cap goes to VREF")
R1 = RES_11K3_0402("first pole resistor")
R2 = RES_11K3_0402("second pole resistor")
R3 = RES_100R_0402("ADC kick-back resistor")
C1 = CAP_1N8_0402_C0G("first pole cap, returns to the input")
C2 = CAP_680P_0402_C0G("second pole cap to VREF")
C3 = CAP_1N_0402_C0G("ADC kick-back cap")
TP1 = TP_PAD_D1_5("baseband probe")


@description("clamps the ADC pin to ANALOG")
class D1(D_BAT54):
    A1 = OUT
    K = global_.ANALOG
    A2 = global_.NC


signal = Chain(
    "input through both poles and the kick-back resistor to the ADC",
    IN - R1 - n1 - R2 - n2 - R3 - OUT,
)
pole1_cap = Chain("first pole cap", n1 - C1 - IN)
pole2_cap = Chain("second pole cap", n2 - C2 - VREF)
adc_cap = Chain("ADC kick-back cap", OUT - C3 - global_.GND)
probe = Chain("baseband probe", OUT - TP1.P1)
