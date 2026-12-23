from netlist_lang import Part, Pin, Underside, description, passive, power_out


@description("USB-C 16-pin")
class CONN_USBC_16P_HRO(
    Part,
    value="USB-C 16-pin",
    footprint="Connector_USB:USB_C_Receptacle_HRO_TYPE-C-31-M-12",
    lcsc="C19189138",
    category="USB",
    underside=Underside.CLOSED,
):
    GND = Pin(("A1", "A12", "B1", "B12"), passive)
    VBUS = Pin(("A4", "A9", "B4", "B9"), power_out)
    CC1 = Pin("A5", passive)
    DP1 = Pin("A6", passive)
    DN1 = Pin("A7", passive)
    SBU1 = Pin("A8", passive)
    CC2 = Pin("B5", passive)
    DP2 = Pin("B6", passive)
    DN2 = Pin("B7", passive)
    SBU2 = Pin("B8", passive)
    SHIELD = Pin(("S1", "S2", "S3", "S4"), passive)
