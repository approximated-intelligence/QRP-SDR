from netlist_lang import Part, Pin, Polarity, Underside, description, passive


@description("Green 0805")
class LED_GREEN_0805(
    Part,
    value="Green 0805",
    footprint="LED_SMD:LED_0805_2012Metric",
    lcsc="C2297",
    spice_model="D_LED",
    underside=Underside.CLOSED,
):
    K = Pin(1, passive, polarity=Polarity.CATHODE)
    A = Pin(2, passive, polarity=Polarity.ANODE)
