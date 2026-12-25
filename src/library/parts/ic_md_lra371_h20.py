from netlist_lang import Part, Pin, Underside, description, input, power_in, tri_state


@description("MD-LRA371-H20 PDM MEMS microphone")
class IC_MD_LRA371_H20(
    Part,
    value="MD-LRA371-H20",
    footprint="Custom:LGA-6_MD-LRA371-H20",
    lcsc="C50275770",
    underside=Underside.CLOSED,
):
    DATA = Pin(1, tri_state)
    SELECT = Pin(2, input)
    GND = Pin(3, power_in)
    CLK = Pin(4, input)
    VDD = Pin(5, power_in)
    DVDD = Pin(6, power_in)
