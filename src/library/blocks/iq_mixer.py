from netlist_lang import (
    Chain,
    Domain,
    Junction,
    Macro,
    Port,
    Role,
    Rule,
    SubBlock,
    description,
    silkscreen,
)
from parts import (
    CAP_1U_0603,
    CAP_2N2_0805_C0G,
    CAP_10U_0603,
    CAP_10U_0805,
    CAP_100N_0402,
    CAP_180P_0402_C0G,
    IC_74CBTLV3253PGG,
    IC_OPA2320AIDR,
    RES_50K_0402,
    RES_100K_0402,
    RES_301R_0402,
    TP_PAD_D1_5,
    global_,
)

from blocks import anti_alias

__doc__ = "Tayloe I/Q mixer: commutating switch, sampling caps, I and Q difference amps, anti-alias filters to the ADC"
RF = Port("RF input after the impedance transformation")
LO0 = Port("LO 0 degrees, select bit S0 from the PLL")
LO90 = Port("LO 90 degrees, select bit S1 from the PLL")
OUT_I = Port("filtered I baseband, to the ADC")
OUT_Q = Port("filtered Q baseband, to the ADC")
i_p = Junction("I sampling node, phase 0 degrees")
i_n = Junction("I sampling node, phase 180 degrees")
q_p = Junction("Q sampling node, phase 0 degrees of section 2")
q_n = Junction("Q sampling node, phase 180 degrees of section 2")
i_opa_p = Junction("I difference amp + input")
i_opa_n = Junction("I difference amp - input")
q_opa_p = Junction("Q difference amp + input")
q_opa_n = Junction("Q difference amp - input")
vref = Junction("mid-rail reference for both difference amps, from the R1/R2 divider")
C1 = CAP_100N_0402("switch decoupling")
C2 = CAP_1U_0603("switch bulk decoupling")
C3 = CAP_2N2_0805_C0G("I+ sampling cap").silkscreen("2.2n")
C4 = CAP_2N2_0805_C0G("I- sampling cap").silkscreen("2.2n")
C5 = CAP_2N2_0805_C0G("Q+ sampling cap").silkscreen("2.2n")
C6 = CAP_2N2_0805_C0G("Q- sampling cap").silkscreen("2.2n")
C7 = CAP_100N_0402("op-amp decoupling")
C8 = CAP_1U_0603("op-amp bulk decoupling")
C9 = CAP_10U_0603("VREF filter cap")
C10 = CAP_10U_0805("I+ DC block")
C11 = CAP_10U_0805("I- DC block")
C12 = CAP_10U_0805("Q+ DC block")
C13 = CAP_10U_0805("Q- DC block")
C14 = CAP_180P_0402_C0G("I difference amp feedback cap")
C15 = CAP_180P_0402_C0G("Q difference amp feedback cap")
R1 = RES_100K_0402("VREF divider, upper")
R2 = RES_100K_0402("VREF divider, lower")
R3 = RES_301R_0402("I+ input resistor")
R4 = RES_301R_0402("I- input resistor")
R5 = RES_50K_0402("I difference amp feedback resistor")
R6 = RES_50K_0402("I+ bias to VREF")
R7 = RES_301R_0402("Q+ input resistor")
R8 = RES_301R_0402("Q- input resistor")
R9 = RES_50K_0402("Q difference amp feedback resistor")
R10 = RES_50K_0402("Q+ bias to VREF")
TP1 = TP_PAD_D1_5("VREF probe").silkscreen("VREF HI-Z")


@description("quadrature commutating switch: section 1 samples I, section 2 samples Q")
class U1(IC_74CBTLV3253PGG):
    P1OE = global_.GND.pinout("1OE", Role.GND)
    P2OE = global_.GND.pinout("2OE", Role.GND)
    GND = global_.GND.pinout("GND", Role.GND)
    VCC = global_.ANALOG.pinout("VCC", Role.PWR)
    S0 = LO0.pinout("S0", Role.SIGNAL)
    S1 = LO90.pinout("S1", Role.SIGNAL)
    P1A = RF.pinout("1A_RF", Role.SIGNAL)
    P2A = RF.pinout("2A_RF", Role.SIGNAL)
    P1B1 = i_p.pinout("1B1_IP", Role.SIGNAL, i_opa_p)
    P1B2 = q_p.pinout("1B2_QP", Role.SIGNAL, q_opa_p)
    P1B3 = q_n.pinout("1B3_QN", Role.SIGNAL, q_opa_n)
    P1B4 = i_n.pinout("1B4_IN", Role.SIGNAL, i_opa_n)
    P2B1 = i_p.pinout("2B1_IP", Role.SIGNAL, i_opa_p)
    P2B2 = q_p.pinout("2B2_QP", Role.SIGNAL, q_opa_p)
    P2B3 = q_n.pinout("2B3_QN", Role.SIGNAL, q_opa_n)
    P2B4 = i_n.pinout("2B4_IN", Role.SIGNAL, i_opa_n)


@description("dual op-amp: A is the I difference amp, B the Q difference amp")
class U2(IC_OPA2320AIDR):
    V_N = global_.GND.pinout("V-", Role.GND)
    V_P = global_.ANALOG.pinout("VDD", Role.PWR)
    INA_P = i_opa_p.pinout("IN+_A", Role.SIGNAL, i_p)
    INA_N = i_opa_n.pinout("IN-_A", Role.SIGNAL, i_n)
    INB_P = q_opa_p.pinout("IN+_B", Role.SIGNAL, q_p)
    INB_N = q_opa_n.pinout("IN-_B", Role.SIGNAL, q_n)


@description("I anti-alias filter to the ADC")
@silkscreen(TP1="I_OUT HI-Z")
class i_filter(SubBlock, block=anti_alias):
    IN = U2.OUTA.pinout("OUT_A", Role.SIGNAL, OUT_I)
    VREF = vref
    OUT = OUT_I


@description("Q anti-alias filter to the ADC")
@silkscreen(TP1="Q_OUT HI-Z")
class q_filter(SubBlock, block=anti_alias):
    IN = U2.OUTB.pinout("OUT_B", Role.SIGNAL, OUT_Q)
    VREF = vref
    OUT = OUT_Q


switch_decoupling = Chain("100nF decoupling at U1 VCC", U1.VCC - C1 - U1.GND)
switch_bulk = Chain("1uF bulk decoupling at U1 VCC", U1.VCC - C2 - U1.GND)
sample_i_p = Chain("I+ sampling cap to ground", i_p - C3 - global_.GND)
sample_i_n = Chain("I- sampling cap to ground", i_n - C4 - global_.GND)
sample_q_p = Chain("Q+ sampling cap to ground", q_p - C5 - global_.GND)
sample_q_n = Chain("Q- sampling cap to ground", q_n - C6 - global_.GND)
opamp_decoupling = Chain("100nF decoupling at U2 V+", U2.V_P - C7 - U2.V_N)
opamp_bulk = Chain("1uF bulk decoupling at U2 V+", U2.V_P - C8 - U2.V_N)
vref_divider = Chain(
    "VREF divider across the rail", global_.ANALOG - R1 - vref - R2 - global_.GND
)
vref_filter = Chain("VREF filter cap", vref - C9 - global_.GND)
vref_probe = Chain("VREF probe", vref - TP1.P1)
i_in_p = Chain("I+ DC block and input resistor", i_p - C10 - R3 - i_opa_p)
i_in_n = Chain("I- DC block and input resistor", i_n - C11 - R4 - i_opa_n)
i_feedback = Chain("I feedback resistor", i_opa_n - R5 - U2.OUTA)
i_feedback_cap = Chain("I feedback cap", i_opa_n - C14 - U2.OUTA)
i_bias = Chain("I+ bias to VREF", vref - R6 - i_opa_p)
q_in_p = Chain("Q+ DC block and input resistor", q_p - C12 - R7 - q_opa_p)
q_in_n = Chain("Q- DC block and input resistor", q_n - C13 - R8 - q_opa_n)
q_feedback = Chain("Q feedback resistor", q_opa_n - R9 - U2.OUTB)
q_feedback_cap = Chain("Q feedback cap", q_opa_n - C15 - U2.OUTB)
q_bias = Chain("Q+ bias to VREF", vref - R10 - q_opa_p)
adc_input = Macro(
    i_filter.C3,
    q_filter.C3,
    i_filter.TP1,
    q_filter.TP1,
    domain=Domain.DIGITAL,
    emit=(Domain.DIGITAL,),
    cluster="MCU_BLE",
)
rx_tayloe = Macro(
    U1,
    C1,
    C2,
    C3,
    C4,
    C5,
    C6,
    C10,
    C11,
    C12,
    C13,
    domain=Domain.HF,
    cluster="RF_Analog",
)
rx_aa = Macro(
    U2,
    C7,
    C8,
    R3,
    i_filter.R1,
    R4,
    R5,
    i_filter.R2,
    i_filter.R3,
    i_filter.C1,
    i_filter.C2,
    C14,
    R7,
    q_filter.R1,
    R8,
    R9,
    q_filter.R2,
    q_filter.R3,
    q_filter.C1,
    q_filter.C2,
    C15,
    TP1,
    R1,
    R2,
    C9,
    R6,
    R10,
    i_filter.D1,
    q_filter.D1,
    domain=Domain.HF,
    cluster="RF_Analog",
)
place_u1 = Rule(applies_to=(U1,), max_mm={U2: 14.0})
place_i_filter_c3 = Rule(applies_to=(i_filter.C3,), side="bottom")
place_q_filter_c3 = Rule(applies_to=(q_filter.C3,), side="bottom")
place_rx_aa = Rule(applies_to=(rx_aa,), west_of=rx_tayloe, priority=2)
place_tp_iq_out = Rule(applies_to=(i_filter.TP1, q_filter.TP1), max_mm={U2: 14.0})
