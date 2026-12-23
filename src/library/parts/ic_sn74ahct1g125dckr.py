from netlist_lang import Part, Pin, Underside, description, input, power_in, tri_state


@description("SN74AHCT1G125DCKR")
class IC_SN74AHCT1G125DCKR(
    Part,
    value="SN74AHCT1G125DCKR",
    footprint="Package_TO_SOT_SMD:SOT-353_SC-70-5",
    lcsc="C350557",
    underside=Underside.CLOSED,
):
    OE = Pin(1, input)
    A = Pin(2, input)
    GND = Pin(3, power_in)
    Y = Pin(4, tri_state)
    VCC = Pin(5, power_in)
