from netlist_lang import Part, Pin, Underside, description, input, passive


@description("IRLML6344")
class Q_IRLML6344(
    Part,
    value="IRLML6344",
    footprint="Package_TO_SOT_SMD:SOT-23",
    lcsc="C53550",
    underside=Underside.CLOSED,
):
    G = Pin(1, input)
    S = Pin(2, passive)
    D = Pin(3, passive)
