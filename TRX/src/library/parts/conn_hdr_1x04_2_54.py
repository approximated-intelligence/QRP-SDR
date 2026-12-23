from netlist_lang import Part, Pin, Underside, description, passive


@description("OLED I2C 1x4 2.54mm header")
class CONN_HDR_1X04_2_54(
    Part,
    value="OLED I2C 1x4 2.54mm header",
    footprint="Connector_PinHeader_2.54mm:PinHeader_1x04_P2.54mm_Vertical",
    lcsc="C2691448",
    category="HEADER",
    underside=Underside.CLOSED,
):
    P1 = Pin(1, passive, "1")
    P2 = Pin(2, passive, "2")
    P3 = Pin(3, passive, "3")
    P4 = Pin(4, passive, "4")
