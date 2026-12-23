from netlist_lang import Part, Pin, Underside, description, input, passive


@description("EPC2037")
class Q_EPC2037(
    Part,
    value="EPC2037",
    footprint="Custom:EPC2037_BGA4_0.9x0.9mm_P0.45mm",
    lcsc="C5362207",
    underside=Underside.CLOSED,
):
    G = Pin(1, input)
    S = Pin((2, 4), passive)
    D = Pin(3, passive)
