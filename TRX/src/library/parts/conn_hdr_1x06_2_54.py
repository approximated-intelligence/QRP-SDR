from netlist_lang import Part, Pin, Underside, description, passive


@description("Encoder 6-pin 2.54mm header")
class CONN_HDR_1X06_2_54(
    Part,
    value="Encoder 6-pin 2.54mm header",
    footprint="Connector_PinHeader_2.54mm:PinHeader_1x06_P2.54mm_Vertical",
    lcsc="C37208",
    category="HEADER",
    underside=Underside.CLOSED,
):
    P1 = Pin(1, passive, "1")
    P2 = Pin(2, passive, "2")
    P3 = Pin(3, passive, "3")
    P4 = Pin(4, passive, "4")
    P5 = Pin(5, passive, "5")
    P6 = Pin(6, passive, "6")
