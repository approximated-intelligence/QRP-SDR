from netlist_lang import Part, Pin, Underside, description, output, power_in


@description("27MHz TCXO +-0.5ppm 1.68-3.63V")
class OSC_TCXO_27M_3225(
    Part,
    value="27MHz TCXO +-0.5ppm 1.68-3.63V",
    footprint="Oscillator:Oscillator_SMD_SeikoEpson_SG8002CE-4Pin_3.2x2.5mm",
    lcsc="C6508794",
    underside=Underside.CLOSED,
):
    GND = Pin((1, 2), power_in)
    OUT = Pin(3, output)
    VDD = Pin(4, power_in)
