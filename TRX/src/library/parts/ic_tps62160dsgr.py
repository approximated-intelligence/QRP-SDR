# TPS62160 3-17 V step-down, adjustable 0.9-6 V, VFB 0.8 V. Checked against SLVSAM2E: DSG 1 PGND, 2 VIN, 3 EN, 4 AGND,
# 5 FB, 6 VOS, 7 SW, 8 PG (open drain), exposed pad 0.9 x 1.6 mm to AGND (package DSG0008A).

from netlist_lang import (
    Part,
    Pin,
    Underside,
    description,
    input,
    open_collector,
    output,
    power_in,
)


@description("TPS62160DSGR")
class IC_TPS62160DSGR(
    Part,
    value="TPS62160DSGR",
    footprint="Package_SON:Texas_DSG0008A_WSON-8-1EP_2x2mm_P0.5mm_EP0.9x1.6mm_ThermalVias",
    lcsc="C324077",
    underside=Underside.CLOSED,
):
    PGND = Pin(1, power_in)
    VIN = Pin(2, power_in)
    EN = Pin(3, input)
    AGND = Pin(4, power_in)
    FB = Pin(5, input)
    VOS = Pin(6, input)
    SW = Pin(7, output)
    PG = Pin(8, open_collector)
    PAD = Pin(9, power_in)
