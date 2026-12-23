from netlist_lang import Chain, Port, SubBlock, description
from parts import RES_1K_0402

from blocks import touch_pad

__doc__ = "Touch paddle that also has a jack contact, isolated by a series resistor."
MCU = Port("MCU input pin, also the touch pad")
JACK = Port("key jack contact")
R1 = RES_1K_0402("JACK - R1 1k - MCU")


@description("touch paddle")
class pad(SubBlock, block=touch_pad):
    SENSE = MCU


jack_to_mcu = Chain("JACK - R1 1k - MCU", JACK - R1 - MCU)
