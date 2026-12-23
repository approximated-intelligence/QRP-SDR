from netlist_lang import (
    Part,
    Pin,
    Underside,
    annotate,
    description,
    input,
    passive,
    power_in,
)


@description("TS3USB221")
@annotate("footprint should be the RSE UQFN-10 1.5x2.0")
class IC_TS3USB221(
    Part,
    value="TS3USB221",
    footprint="Package_SON:USON-10_2.5x1.0mm_P0.5mm",
    lcsc="C128396",
    underside=Underside.CLOSED,
):
    P1D_P = Pin(1, passive, "1D+")
    P1D_N = Pin(2, passive, "1D-")
    P2D_P = Pin(3, passive, "2D+")
    P2D_N = Pin(4, passive, "2D-")
    GND = Pin(5, power_in)
    OE = Pin(6, input)
    D_N = Pin(7, passive, "D-")
    D_P = Pin(8, passive, "D+")
    S = Pin(9, input)
    VCC = Pin(10, power_in)
