from netlist_lang import Part, Pin, Underside, description, input, output, power_in


@description("TS922")
class IC_TS922(
    Part,
    value="TS922",
    footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
    lcsc="C93687",
    underside=Underside.OPEN,
):
    OUT1 = Pin(1, output)
    IN1_N = Pin(2, input, "IN1-")
    IN1_P = Pin(3, input, "IN1+")
    VCC_N = Pin(4, power_in, "VCC-")
    IN2_P = Pin(5, input, "IN2+")
    IN2_N = Pin(6, input, "IN2-")
    OUT2 = Pin(7, output)
    VCC_P = Pin(8, power_in, "VCC+")
