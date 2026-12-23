from netlist_lang import Part, Pin, Underside, description, input, passive, power_in


@description("74CBTLV3253PGG")
class IC_74CBTLV3253PGG(
    Part,
    value="74CBTLV3253PGG",
    footprint="Package_SO:TSSOP-16_4.4x5mm_P0.65mm",
    lcsc="C1547146",
    underside=Underside.TIES,
):
    P1OE = Pin(1, input, "1OE")
    S1 = Pin(2, input)
    P1B4 = Pin(3, passive, "1B4")
    P1B3 = Pin(4, passive, "1B3")
    P1B2 = Pin(5, passive, "1B2")
    P1B1 = Pin(6, passive, "1B1")
    P1A = Pin(7, passive, "1A")
    GND = Pin(8, power_in)
    P2A = Pin(9, passive, "2A")
    P2B1 = Pin(10, passive, "2B1")
    P2B2 = Pin(11, passive, "2B2")
    P2B3 = Pin(12, passive, "2B3")
    P2B4 = Pin(13, passive, "2B4")
    S0 = Pin(14, input)
    P2OE = Pin(15, input, "2OE")
    VCC = Pin(16, power_in)
