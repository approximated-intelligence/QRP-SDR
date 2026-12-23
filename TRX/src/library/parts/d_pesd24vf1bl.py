from netlist_lang import Part, Pin, Underside, description, passive


@description("PESD24VF1BL bidirectional ESD diode, 24V 0.3pF")
class D_PESD24VF1BL(
    Part,
    value="PESD24VF1BL",
    footprint="Diode_SMD:D_SOD-882",
    lcsc="C2443373",
    underside=Underside.CLOSED,
):
    K1 = Pin(1, passive)
    K2 = Pin(2, passive)
