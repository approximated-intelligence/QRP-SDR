from netlist_lang import (
    Part,
    Pin,
    Underside,
    annotate,
    bidirectional,
    description,
    input,
    output,
    power_in,
    unspecified,
)


@description("BLE2U-C-ANT")
@annotate(
    "pins P2-P4, P6, P7, P11, P17-P19, P21 are unused today; their datasheet names and types are not filled in (datasheet upload is a stub)"
)
class IC_BLE2U_C_ANT(
    Part,
    value="BLE2U-C-ANT",
    footprint="Custom:BLE2U-C-ANT_13.5x9.5mm",
    lcsc="C9900146207",
    underside=Underside.CLOSED,
):
    GND = Pin((1, 8, 10, 16, 20, 22, 23), power_in)
    P2 = Pin(2, unspecified)
    P3 = Pin(3, unspecified)
    P4 = Pin(4, unspecified)
    VCC = Pin(5, power_in)
    P6 = Pin(6, unspecified)
    P7 = Pin(7, unspecified)
    BLESTA = Pin(9, output)
    P11 = Pin(11, unspecified)
    UD_P = Pin(12, bidirectional, "UD+")
    UD_N = Pin(13, bidirectional, "UD-")
    TXD = Pin(14, output)
    RXD = Pin(15, input)
    P17 = Pin(17, unspecified)
    P18 = Pin(18, unspecified)
    P19 = Pin(19, unspecified)
    P21 = Pin(21, unspecified)
    BLE_MODE = Pin(24, input)
