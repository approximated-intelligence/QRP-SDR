from netlist_lang import Chain, Domain, Junction, Macro, Port, Rule, description
from parts import (
    CAP_1U_0402,
    CONN_JACK_3_5_SJ43516,
    RES_2K2_0402,
    SPK_32R_15X6,
    global_,
)

__doc__ = "TRRS headset jack with internal speaker on the switch contact and electret bias for the headset mic."
TIP = Port("left headphone signal, jack tip")
RING1 = Port("right headphone signal, jack ring 1")
MIC_ADC = Port("AC-coupled headset mic, to the MCU ADC")
mic = Junction("jack mic contact, biased from RAIL by R1, AC-coupled by C1")
LS1 = SPK_32R_15X6("J1.SW - LS1 Speaker 32Ω - GND")
R1 = RES_2K2_0402("mic - R1 2.2k - RAIL")
C1 = CAP_1U_0402("mic - C1 1uF - MIC_ADC")


@description("CUI SJ-43516-SMT-TR")
class J1(CONN_JACK_3_5_SJ43516):
    S = mic
    T = TIP
    R1 = RING1
    R2 = global_.GND


j1_sw_to_gnd = Chain("J1.SW - LS1 Speaker 32Ω - GND", J1.SW - LS1 - global_.GND)
mic_to_rail = Chain("mic - R1 2.2k - RAIL", mic - R1 - global_.RAIL)
mic_to_mic_adc = Chain("mic - C1 1uF - MIC_ADC", mic - C1 - MIC_ADC)
speaker = Macro(LS1, domain=Domain.AUDIO, susceptible=(Domain.HF,), cluster="Audio_UI")
place_speaker = Rule(
    applies_to=(speaker,),
    edge="W",
    south_of=J1,
    attracted_to="NW",
    weight=200.0,
    rot=0,
    priority=9,
)
