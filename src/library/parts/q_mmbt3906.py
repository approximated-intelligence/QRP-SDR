from netlist_lang import Part, Pin, Underside, description, input, passive


@description("MMBT3906 PNP")
class Q_MMBT3906(
    Part,
    value="MMBT3906",
    footprint="Package_TO_SOT_SMD:SOT-23",
    lcsc="C2143",
    underside=Underside.CLOSED,
):
    B = Pin(1, input)
    E = Pin(2, passive)
    C = Pin(3, passive)
