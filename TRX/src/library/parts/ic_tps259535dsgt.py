from netlist_lang import (
    Part,
    Pin,
    Underside,
    description,
    input,
    passive,
    power_in,
    power_out,
)


@description("TPS259535DSGT")
class IC_TPS259535DSGT(
    Part,
    value="TPS259535DSGT",
    footprint="Package_SON:Texas_DSG0008A_WSON-8-1EP_2x2mm_P0.5mm_EP0.9x1.6mm_ThermalVias",
    lcsc="C2155672",
    underside=Underside.CLOSED,
):
    dVdt = Pin(1, passive)
    EN_UVLO = Pin(2, input, "EN/UVLO")
    IN = Pin((3, 4), power_in)
    OUT = Pin(5, power_out)
    QOD = Pin(6, passive)
    ILIM = Pin(7, passive, "ILM")
    GND = Pin(8, power_in)
    PAD = Pin(9, power_in)
