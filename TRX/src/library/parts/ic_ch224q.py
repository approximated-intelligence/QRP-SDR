# CH224Q USB PD sink (WCH). Checked against the CH224 datasheet V2.1: pins 1 VHV, 2 CFG2/SCL, 3 CFG3/SDA, 4 DP,
# 5 DM, 6 CC2, 7 CC1, 8 VBUS, 9 CFG1, 10 PG, pad 0 GND (here pad 11); DFN10 2x2 mm, 0.4 mm pitch, exposed pad
# 1.5 x 0.9 mm, which TI's DSQ0010A land pattern matches. The reference circuits carry no external Rd on CC1/CC2.

from netlist_lang import (
    Part,
    Pin,
    Underside,
    bidirectional,
    description,
    input,
    open_collector,
    power_in,
)


@description("CH224Q USB PD sink")
class IC_CH224Q(
    Part,
    value="CH224Q",
    footprint="Package_DFN_QFN:Texas_DSQ0010A_WSON-10-1EP_2x2mm_P0.4mm_EP0.9x1.5mm",
    lcsc="C46061833",
    underside=Underside.CLOSED,
):
    VHV = Pin(1, power_in)
    CFG2_SCL = Pin(2, input, "CFG2/SCL")
    CFG3_SDA = Pin(3, bidirectional, "CFG3/SDA")
    DP = Pin(4, bidirectional)
    DM = Pin(5, bidirectional)
    CC2 = Pin(6, bidirectional)
    CC1 = Pin(7, bidirectional)
    VBUS = Pin(8, input)
    CFG1 = Pin(9, input)
    PG = Pin(10, open_collector)
    GND = Pin(11, power_in)
