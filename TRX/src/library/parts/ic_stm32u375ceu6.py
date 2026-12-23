from netlist_lang import (
    Part,
    Pin,
    Underside,
    annotate,
    bidirectional,
    description,
    input,
    power_in,
    power_out,
)


@description("STM32U375CEU6")
@annotate("LCSC code C45338530 does not resolve; confirm")
class IC_STM32U375CEU6(
    Part,
    value="STM32U375CEU6",
    footprint="Package_DFN_QFN:QFN-48-1EP_7x7mm_P0.5mm_EP5.6x5.6mm",
    lcsc="C45338530",
    underside=Underside.CLOSED,
):
    VBAT = Pin(1, power_in)
    PC13 = Pin(2, bidirectional)
    PC14_OSC32_IN = Pin(3, bidirectional, "PC14-OSC32_IN")
    PC15_OSC32_OUT = Pin(4, bidirectional, "PC15-OSC32_OUT")
    PH0_OSC_IN = Pin(5, bidirectional, "PH0-OSC_IN")
    PH1_OSC_OUT = Pin(6, bidirectional, "PH1-OSC_OUT")
    NRST = Pin(7, bidirectional)
    VSSA = Pin(8, power_in)
    VDDA = Pin(9, power_in)
    PA0 = Pin(10, bidirectional)
    PA1 = Pin(11, bidirectional)
    PA2 = Pin(12, bidirectional)
    PA3 = Pin(13, bidirectional)
    PA4 = Pin(14, bidirectional)
    PA5 = Pin(15, bidirectional)
    PA6 = Pin(16, bidirectional)
    PA7 = Pin(17, bidirectional)
    PB0 = Pin(18, bidirectional)
    PB1 = Pin(19, bidirectional)
    PB2 = Pin(20, bidirectional)
    PB10 = Pin(21, bidirectional)
    VCAP = Pin(22, power_out)
    VSS = Pin((23, 35, 47), power_in)
    VDD = Pin((24, 36, 48), power_in)
    PB12 = Pin(25, bidirectional)
    PB13 = Pin(26, bidirectional)
    PB14 = Pin(27, bidirectional)
    PB15 = Pin(28, bidirectional)
    PA8 = Pin(29, bidirectional)
    PA9 = Pin(30, bidirectional)
    PA10 = Pin(31, bidirectional)
    PA11 = Pin(32, bidirectional)
    PA12 = Pin(33, bidirectional)
    PA13 = Pin(34, bidirectional)
    PA14 = Pin(37, bidirectional)
    PA15 = Pin(38, bidirectional)
    PB3 = Pin(39, bidirectional)
    PB4 = Pin(40, bidirectional)
    PB5 = Pin(41, bidirectional)
    PB6 = Pin(42, bidirectional)
    PB7 = Pin(43, bidirectional)
    PH3_BOOT0 = Pin(44, input, "PH3-BOOT0")
    PB8 = Pin(45, bidirectional)
    PB9 = Pin(46, bidirectional)
    EP = Pin(49, power_in)
