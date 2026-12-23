from netlist_lang import Part, Pin, Underside, description, passive


@description("SWD 2x5 1.27mm Cortex-M")
class CONN_HDR_2X05_1_27_SMD(
    Part,
    value="SWD 2x5 1.27mm Cortex-M",
    footprint="Connector_PinHeader_1.27mm:PinHeader_2x05_P1.27mm_Vertical_SMD",
    lcsc="C2935458",
    category="HEADER",
    underside=Underside.CLOSED,
):
    VTref = Pin(1, passive)
    SWDIO = Pin(2, passive)
    GND = Pin((3, 5), passive)
    SWCLK = Pin(4, passive)
    SWO = Pin(6, passive)
    KEY = Pin(7, passive)
    NC_TDI = Pin(8, passive, "NC/TDI")
    GNDDetect = Pin(9, passive)
    nRESET = Pin(10, passive)
