from netlist_lang import Chain, Port
from parts import CAP_100U_0805, RES_4R7_0603, RES_100K_0402, global_

__doc__ = "One headphone output: series R, AC-coupling cap, bleeder."
IN = Port("amplifier output")
OUT = Port("AC-coupled headphone output")
R1 = RES_4R7_0603("IN - R1 4.7R - C1 100uF - OUT")
C1 = CAP_100U_0805("IN - R1 4.7R - C1 100uF - OUT")
R2 = RES_100K_0402("OUT - R2 100k - GND")
in_to_out = Chain("IN - R1 4.7R - C1 100uF - OUT", IN - R1 - C1 - OUT)
out_to_gnd = Chain("OUT - R2 100k - GND", OUT - R2 - global_.GND)
