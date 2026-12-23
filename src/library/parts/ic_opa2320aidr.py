from netlist_lang import Part, Pin, Underside, description, input, output, power_in


@description("OPA2320AIDR")
class IC_OPA2320AIDR(
    Part,
    value="OPA2320AIDR",
    footprint="Package_SO:SOIC-8_3.9x4.9mm_P1.27mm",
    lcsc="C2863402",
    underside=Underside.OPEN,
):
    OUTA = Pin(1, output)
    INA_N = Pin(2, input, "-INA")
    INA_P = Pin(3, input, "+INA")
    V_N = Pin(4, power_in, "V-")
    INB_P = Pin(5, input, "+INB")
    INB_N = Pin(6, input, "-INB")
    OUTB = Pin(7, output)
    V_P = Pin(8, power_in, "V+")
