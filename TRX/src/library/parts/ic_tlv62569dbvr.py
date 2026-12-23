from netlist_lang import Part, Pin, Underside, description, input, output, power_in


@description("TLV62569DBVR")
class IC_TLV62569DBVR(
    Part,
    value="TLV62569DBVR",
    footprint="Package_TO_SOT_SMD:SOT-23-5",
    lcsc="C141836",
    underside=Underside.CLOSED,
):
    EN = Pin(1, input)
    GND = Pin(2, power_in)
    SW = Pin(3, output)
    VIN = Pin(4, power_in)
    FB = Pin(5, input)
