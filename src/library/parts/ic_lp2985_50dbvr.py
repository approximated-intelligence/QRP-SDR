# LP2985-50 5 V 150 mA LDO, 2.2-16 V in. Checked against SLVS522O: DBV 1 VIN, 2 GND, 3 ON/OFF (active-low shutdown,
# tie to VIN), 4 BYPASS (10 nF), 5 VOUT.

from netlist_lang import (
    Part,
    Pin,
    Underside,
    description,
    input,
    passive,
    power_in,
    power_out,
)


@description("LP2985-50DBVR")
class IC_LP2985_50DBVR(
    Part,
    value="LP2985-50DBVR",
    footprint="Package_TO_SOT_SMD:SOT-23-5",
    lcsc="C74511",
    underside=Underside.CLOSED,
):
    VIN = Pin(1, power_in)
    GND = Pin(2, power_in)
    ON_OFF = Pin(3, input, "ON/OFF")
    BYPASS = Pin(4, passive)
    VOUT = Pin(5, power_out)
