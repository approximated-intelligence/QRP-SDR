from netlist_lang import Part, Pin, Underside, description, input, output, power_in


@description("TLV3201AIDBVR")
class IC_TLV3201AIDBVR(
    Part,
    value="TLV3201AIDBVR",
    footprint="Package_TO_SOT_SMD:SOT-23-5",
    lcsc="C105188",
    underside=Underside.CLOSED,
):
    OUT = Pin(1, output)
    V_N = Pin(2, power_in, "V-")
    IN_P = Pin(3, input, "IN+")
    IN_N = Pin(4, input, "IN-")
    V_P = Pin(5, power_in, "V+")
