from netlist_lang import Chain, Port
from parts import PAD_CAPTOUCH_11X9_5, RES_1M_0402, global_

__doc__ = "Capacitive touch pad with 1M bleeder."
SENSE = Port("touch pad, to the MCU touch input")
E1 = PAD_CAPTOUCH_11X9_5("SENSE - E1.1")
R1 = RES_1M_0402("SENSE - R1 1M - GND")
sense_to_gnd = Chain("SENSE - R1 1M - GND", SENSE - R1 - global_.GND)
sense_to_e1_1 = Chain("SENSE - E1.1", SENSE - E1.P1)
