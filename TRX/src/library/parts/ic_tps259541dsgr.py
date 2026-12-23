# TPS259541 eFuse, 13.7 V output clamp, auto-retry; pins from the TPS2595 datasheet in the repo (C2155672):
# same as the TPS259535 except pin 6, which is the open-drain fault output FLT instead of QOD.

from netlist_lang import (
    Part,
    Pin,
    Underside,
    description,
    input,
    open_collector,
    passive,
    power_in,
    power_out,
)


@description("TPS259541DSGR")
class IC_TPS259541DSGR(
    Part,
    value="TPS259541DSGR",
    footprint="Package_SON:Texas_DSG0008A_WSON-8-1EP_2x2mm_P0.5mm_EP0.9x1.6mm_ThermalVias",
    lcsc="C2155673",
    underside=Underside.CLOSED,
):
    dVdt = Pin(1, passive)
    EN_UVLO = Pin(2, input, "EN/UVLO")
    IN = Pin((3, 4), power_in)
    OUT = Pin(5, power_out)
    FLT = Pin(6, open_collector)
    ILIM = Pin(7, passive, "ILM")
    GND = Pin(8, power_in)
    PAD = Pin(9, power_in)
