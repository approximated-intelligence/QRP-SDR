from netlist_lang import Chain, Domain, Junction, Macro, Port, Role, Rule, description
from parts import (
    CAP_10U_0603,
    CAP_10U_0805,
    CAP_100N_0402,
    IC_MS5351M,
    IND_10U_0603,
    OSC_TCXO_25M_3225,
    TP_INLINE_0_9X1_1,
    global_,
)

__doc__ = "MS5351M clock generator + 25 MHz TCXO; the PLL supply is filtered by L1, the TCXO runs from QUIET."
CLK0 = Port("LO 0 degrees, to the mixer S0")
CLK1 = Port("LO 90 degrees, to the mixer S1")
CLK2 = Port("TX clock, to the PA driver")
SCL = Port("I2C clock from the MCU")
SDA = Port("I2C data from the MCU")
pll_vdd = Junction("PLL supply after the L1 filter")
tcxo_out = Junction("TCXO output, before the coupling cap C1")
xa = Junction("PLL reference input after the coupling cap C1")
L1 = IND_10U_0603("QUIET - L1 10uH - pll_vdd - C3 100nF - GND")
C1 = CAP_100N_0402("X1.OUT - tcxo_out - C1 100nF - xa - U1.XA")
C2 = CAP_100N_0402("100nF decoupling at X1 VDD")
C3 = CAP_100N_0402("QUIET - L1 10uH - pll_vdd - C3 100nF - GND")
C4 = CAP_10U_0603("pll_vdd - C4 10uF - GND")
C5 = CAP_100N_0402("100nF decoupling at X1 VDD")
C6 = CAP_10U_0805("10uF bulk at X1 VDD")
TP1 = TP_INLINE_0_9X1_1("test point on CLK2").silkscreen("CLK2 HI-Z")
TP2 = TP_INLINE_0_9X1_1("test point on CLK0").silkscreen("LO_I HI-Z")
TP3 = TP_INLINE_0_9X1_1("test point on CLK1").silkscreen("LO_Q HI-Z")


@description("MS5351M")
class U1(IC_MS5351M):
    VDD = pll_vdd.pinout("VDD", Role.PWR)
    VDDO = pll_vdd.pinout("VDDO", Role.PWR)
    SCL = SCL.pinout("SCL", Role.SIGNAL)
    SDA = SDA.pinout("SDA", Role.SIGNAL)
    CLK2 = CLK2.pinout("CLK2", Role.SIGNAL)
    GND = global_.GND.pinout("GND", Role.GND)
    CLK1 = CLK1.pinout("CLK1", Role.SIGNAL)
    CLK0 = CLK0.pinout("CLK0", Role.SIGNAL)
    XB = global_.NC


@description("25MHz TCXO +-2ppm 3.3V")
class X1(OSC_TCXO_25M_3225):
    GND = global_.GND
    OE = global_.QUIET
    VDD = global_.QUIET


rail_to_gnd = Chain(
    "QUIET - L1 10uH - pll_vdd - C3 100nF - GND",
    global_.QUIET - L1 - pll_vdd - C3 - global_.GND,
)
x1_out_to_u1_xa = Chain(
    "X1.OUT - tcxo_out - C1 100nF - xa - U1.XA",
    X1.OUT - tcxo_out - C1 - xa - U1.XA.pinout("XA", Role.SIGNAL, tcxo_out),
)
x1_vdd_decoupling = Chain("100nF decoupling at X1 VDD", X1.VDD - C2 - X1.GND)
pll_vdd_to_gnd = Chain("pll_vdd - C4 10uF - GND", pll_vdd - C4 - global_.GND)
x1_vdd_decoupling_2 = Chain("100nF decoupling at X1 VDD", X1.VDD - C5 - X1.GND)
x1_vdd_bulk = Chain("10uF bulk at X1 VDD", X1.VDD - C6 - X1.GND)
clk2_probe = Chain("test point on CLK2", CLK2 - TP1.P1)
clk0_probe = Chain("test point on CLK0", CLK0 - TP2.P1)
clk1_probe = Chain("test point on CLK1", CLK1 - TP3.P1)
pll_clock = Macro(
    U1,
    X1,
    L1,
    C1,
    C2,
    C3,
    C4,
    C5,
    C6,
    TP1,
    TP2,
    TP3,
    domain=Domain.HF,
    susceptible=(Domain.SWITCHING, Domain.DIGITAL, Domain.UHF),
    cluster="RF_Analog",
)
place_pll_clock = Rule(
    applies_to=(pll_clock,), attracted_to="N", weight=18.0, priority=3
)
pll_vdd_filter = Rule(
    type="supply_filter",
    pin=U1.VDD,
    from_rail="QUIET",
    series_prefix="L",
    decaps=(C3, C4),
    l_h=1e-05,
    c_f=1.01e-05,
    min_atten_db=35.0,
    at_hz=1500000.0,
)
