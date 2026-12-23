from netlist_lang import Part, Pin, Underside, annotate, description, passive


@description("AOZ8804ADI")
@annotate(
    "pin names not filled in (datasheet upload is a stub); today pads 1, 4 carry D+/D- and 3, 8 are GND"
)
class D_AOZ8804ADI(
    Part,
    value="AOZ8804ADI",
    footprint="Package_SON:USON-10_2.5x1.0mm_P0.5mm",
    lcsc="C21713871",
    underside=Underside.CLOSED,
):
    P1 = Pin(1, passive, "1")
    P2 = Pin(2, passive, "2")
    P3 = Pin(3, passive, "3")
    P4 = Pin(4, passive, "4")
    P5 = Pin(5, passive, "5")
    P6 = Pin(6, passive, "6")
    P7 = Pin(7, passive, "7")
    P8 = Pin(8, passive, "8")
    P9 = Pin(9, passive, "9")
    P10 = Pin(10, passive, "10")
