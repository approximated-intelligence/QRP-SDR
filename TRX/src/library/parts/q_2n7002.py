from netlist_lang import Part, Pin, Underside, description, input, passive


@description("2N7002")
class Q_2N7002(
    Part,
    value="2N7002",
    footprint="Package_TO_SOT_SMD:SOT-23",
    lcsc="C8545",
    underside=Underside.CLOSED,
):
    G = Pin(1, input)
    S = Pin(2, passive)
    D = Pin(3, passive)
