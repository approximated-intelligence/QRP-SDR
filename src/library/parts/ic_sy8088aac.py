from netlist_lang import Part, Pin, Underside, description, input, output, power_in


@description("SY8088AAC")
class IC_SY8088AAC(
    Part,
    value="SY8088AAC",
    footprint="Package_TO_SOT_SMD:SOT-23-5",
    lcsc="C79313",
    underside=Underside.CLOSED,
):
    EN = Pin(1, input)
    GND = Pin(2, power_in)
    LX = Pin(3, output)
    IN = Pin(4, power_in)
    FB = Pin(5, input)
