from netlist_lang import Chain, Rule
from parts import MH_M3, MH_M3_GND, global_

__doc__ = "Four M3 holes (DNP); H2 and H4 are plated with a GND ring for the enclosure ground."
H1 = MH_M3("M3")
H2 = MH_M3_GND("M3 enclosure ground")
H3 = MH_M3("M3")
H4 = MH_M3_GND("M3 enclosure ground")
place_h1 = Rule(applies_to=(H1,), at="NW", inset_mm=2.6, side="top", search_mm=0.0)
place_h2 = Rule(applies_to=(H2,), at="NE", inset_mm=3.2, side="top", search_mm=0.0)
place_h3 = Rule(applies_to=(H3,), at="SW", inset_mm=2.6, side="top", search_mm=0.0)
place_h4 = Rule(applies_to=(H4,), at="SE", inset_mm=3.2, side="top", search_mm=0.0)
h2_enclosure_ground = Chain("enclosure ground at H2", global_.GND - H2.P1)
h4_enclosure_ground = Chain("enclosure ground at H4", global_.GND - H4.P1)
