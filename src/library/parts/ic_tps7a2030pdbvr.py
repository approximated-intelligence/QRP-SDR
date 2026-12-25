# TPS7A2030 low-noise 3.0 V LDO, 1.6-6.0 V in, same DBV pinout as the TPS7A2033: 1 IN, 2 GND, 3 EN, 4 NC, 5 OUT.

from netlist_lang import (
    Part,
    Pin,
    Underside,
    description,
    input,
    no_connect,
    power_in,
    power_out,
)


@description("TPS7A2030PDBVR")
class IC_TPS7A2030PDBVR(
    Part,
    value="TPS7A2030PDBVR",
    footprint="Package_TO_SOT_SMD:SOT-23-5",
    lcsc="C963429",
    underside=Underside.CLOSED,
):
    IN = Pin(1, power_in)
    GND = Pin(2, power_in)
    EN = Pin(3, input)
    NC = Pin(4, no_connect)
    OUT = Pin(5, power_out)
