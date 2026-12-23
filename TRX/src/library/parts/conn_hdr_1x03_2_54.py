from netlist_lang import Part, Pin, Underside, description, passive


@description("Debug UART 1x3 2.54mm header")
class CONN_HDR_1X03_2_54(
    Part,
    value="Debug UART 1x3 2.54mm header",
    footprint="Connector_PinHeader_2.54mm:PinHeader_1x03_P2.54mm_Vertical",
    lcsc="C49257",
    category="HEADER",
    underside=Underside.CLOSED,
):
    P1 = Pin(1, passive, "1")
    P2 = Pin(2, passive, "2")
    P3 = Pin(3, passive, "3")
