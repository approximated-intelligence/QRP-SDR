from netlist_lang import Part, Pin, Polarity, Underside, description, passive


@description("SMAJ15A")
class D_SMAJ15A(
    Part,
    value="SMAJ15A",
    footprint="Diode_SMD:D_SMA",
    lcsc="C19077535",
    spice_model="D_SMAJ15A",
    underside=Underside.CLOSED,
):
    K = Pin(1, passive, polarity=Polarity.CATHODE)
    A = Pin(2, passive, polarity=Polarity.ANODE)
