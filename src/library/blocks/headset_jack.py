from netlist_lang import Chain, Domain, Junction, Macro, Port, description
from parts import (
    CAP_1U_0402,
    CAP_10U_0603,
    CONN_HDR_1X06_2_54,
    CONN_JACK_3_5_SJ43516,
    RES_1K_0402,
    RES_2K2_0402,
    global_,
)

__doc__ = "TRRS headset jack with internal speaker on the switch contact and electret bias for the headset mic."
TIP = Port("left headphone signal, jack tip")
RING1 = Port("right headphone signal, jack ring 1")
MIC_ADC = Port("AC-coupled headset mic, to the MCU ADC")
PTT_IN = Port("PTT contact from the off-board audio header")
mic = Junction("jack mic contact, biased from mic_bias by R1, AC-coupled by C1")
R1 = RES_2K2_0402("mic - R1 2.2k - mic_bias")
C1 = CAP_1U_0402("mic - C1 1uF - MIC_ADC")
mic_bias = Junction("electret bias node: ANALOG through R2 1k, held by C2 10uF")
R2 = RES_1K_0402("ANALOG - R2 1k - mic_bias - C2 10uF - GND")
C2 = CAP_10U_0603("ANALOG - R2 1k - mic_bias - C2 10uF - GND")
analog_to_mic_bias = Chain(
    "ANALOG - R2 1k - mic_bias - C2 10uF - GND",
    global_.ANALOG - R2 - mic_bias - C2 - global_.GND,
)
spk = Junction("tip switch contact: the speaker plays while no headset plug is in")


@description("CUI SJ-43516-SMT-TR")
class J1(CONN_JACK_3_5_SJ43516):
    S = mic
    T = TIP
    R1 = RING1
    R2 = global_.GND
    RS = global_.NC
    SW = spk


MIC2_ADC = Port("AC-coupled off-board electret mic, to the MCU ADC")
mic2 = Junction("off-board electret mic, biased from mic_bias by R3, AC-coupled by C3")
R3 = RES_2K2_0402("mic2 - R3 2.2k - mic_bias")
C3 = CAP_1U_0402("mic2 - C3 1uF - MIC2_ADC")
mic2_to_bias = Chain("mic2 - R3 2.2k - mic_bias", mic2 - R3 - mic_bias)
mic2_to_adc = Chain("mic2 - C3 1uF - MIC2_ADC", mic2 - C3 - MIC2_ADC)


@description("off-board audio header: speaker, mic, PTT")
class J2(CONN_HDR_1X06_2_54):
    P1 = spk.silkscreen("SPK")
    P2 = global_.GND.silkscreen("GND")
    P3 = mic2.silkscreen("MIC")
    P4 = global_.GND.silkscreen("GND")
    P5 = PTT_IN.silkscreen("PTT")
    P6 = global_.GND.silkscreen("GND")


audio_header = Macro(
    J2, domain=Domain.AUDIO, susceptible=(Domain.HF,), cluster="Audio_UI"
)
mic_to_rail = Chain("mic - R1 2.2k - mic_bias", mic - R1 - mic_bias)
mic_to_mic_adc = Chain("mic - C1 1uF - MIC_ADC", mic - C1 - MIC_ADC)
