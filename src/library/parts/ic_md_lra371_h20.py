from netlist_lang import (
    Part,
    Pin,
    Underside,
    annotate,
    description,
    input,
    power_in,
    tri_state,
)


@description("MD-LRA371-H20 PDM MEMS microphone")
@annotate(
    "an earlier pin audit claims a 6-pad part (1 DATA, 2 L/R, 3 GND, 4 CLK, 5 AVDD, 6 DVDD) that needs a new footprint; check against the datasheet"
)
class IC_MD_LRA371_H20(
    Part,
    value="MD-LRA371-H20",
    footprint="Custom:LGA-5_MD-LRA371-H20",
    lcsc="C50275770",
    underside=Underside.CLOSED,
):
    DATA = Pin(1, tri_state)
    VDD = Pin(2, power_in)
    CLK = Pin(3, input)
    SELECT = Pin(4, input)
    GND = Pin(5, power_in)
