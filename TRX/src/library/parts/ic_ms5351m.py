from netlist_lang import (
    Part,
    Pin,
    Underside,
    bidirectional,
    description,
    input,
    output,
    passive,
    power_in,
)


@description("MS5351M")
class IC_MS5351M(
    Part,
    value="MS5351M",
    footprint="Package_SO:MSOP-10_3x3mm_P0.5mm",
    lcsc="C1509083",
    underside=Underside.TIES,
):
    VDD = Pin(1, power_in)
    XA = Pin(2, input)
    XB = Pin(3, passive)
    SCL = Pin(4, input)
    SDA = Pin(5, bidirectional)
    CLK2 = Pin(6, output)
    VDDO = Pin(7, power_in)
    GND = Pin(8, power_in)
    CLK1 = Pin(9, output)
    CLK0 = Pin(10, output)
