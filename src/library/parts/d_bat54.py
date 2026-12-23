from netlist_lang import Part, Pin, Polarity, Underside, description, passive


@description("BAT54C dual Schottky, common cathode")
class D_BAT54(
    Part,
    value="BAT54C",
    footprint="Package_TO_SOT_SMD:SOT-23",
    lcsc="C37704",
    spice_model="D_BAT54",
    underside=Underside.CLOSED,
):
    A1 = Pin(1, passive, polarity=Polarity.ANODE)
    A2 = Pin(2, passive, polarity=Polarity.ANODE)
    K = Pin(3, passive, polarity=Polarity.CATHODE)
