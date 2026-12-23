from netlist_lang import Part, Pin, Underside, description, passive


@description("USBLC6-2SC6")
class D_USBLC6_2SC6(
    Part,
    value="USBLC6-2SC6",
    footprint="Package_TO_SOT_SMD:SOT-23-6",
    lcsc="C7519",
    underside=Underside.CLOSED,
):
    I_O1_P1 = Pin(1, passive, "I/O1")
    GND = Pin(2, passive)
    I_O2_P3 = Pin(3, passive, "I/O2")
    I_O2_P4 = Pin(4, passive, "I/O2")
    VBUS = Pin(5, passive)
    I_O1_P6 = Pin(6, passive, "I/O1")
