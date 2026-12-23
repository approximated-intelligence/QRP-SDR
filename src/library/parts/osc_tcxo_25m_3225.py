from netlist_lang import (
    Part,
    Pin,
    Underside,
    annotate,
    description,
    input,
    output,
    power_in,
)


@description("25MHz TCXO +-2ppm 3.3V")
@annotate(
    "part pending: YXC OW2 25 MHz (C48888230) or Abracon ATX-11 27 MHz (C6508794)"
)
class OSC_TCXO_25M_3225(
    Part,
    value="25MHz TCXO +-2ppm 3.3V",
    footprint="Oscillator:Oscillator_SMD_SeikoEpson_SG8002CE-4Pin_3.2x2.5mm",
    lcsc="C3003285",
    underside=Underside.CLOSED,
):
    OE = Pin(1, input)
    GND = Pin(2, power_in)
    OUT = Pin(3, output)
    VDD = Pin(4, power_in)
