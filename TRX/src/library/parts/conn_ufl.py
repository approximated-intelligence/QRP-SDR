from netlist_lang import Part, Pin, Underside, description, passive


@description("U.FL-R-SMT-1")
class CONN_UFL(
    Part,
    value="U.FL-R-SMT-1",
    footprint="Connector_Coaxial:U.FL_Hirose_U.FL-R-SMT-1_Vertical",
    lcsc="C88374",
    category="COAXIAL",
    underside=Underside.CLOSED,
):
    SIG = Pin(1, passive)
    GND = Pin(2, passive)
