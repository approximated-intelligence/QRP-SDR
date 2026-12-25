from netlist_lang import Part, Pin, Underside, description, passive


@description("CUI SJ-43516-SMT-TR")
class CONN_JACK_3_5_SJ43516(
    Part,
    value="CUI SJ-43516-SMT-TR",
    footprint="Custom:Jack_3.5mm_CUI_SJ-43516-SMT",
    lcsc="C4992780",
    category="AUDIO",
    underside=Underside.CLOSED,
):
    S = Pin(1, passive)
    T = Pin(2, passive)
    R1 = Pin(3, passive)
    R2 = Pin(4, passive)
    SW = Pin(5, passive)
    RS = Pin(6, passive)
