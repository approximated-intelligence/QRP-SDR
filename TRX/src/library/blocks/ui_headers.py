from netlist_lang import Chain, Junction, Port, Rule, description
from parts import (
    CAP_1N_0402_C0G,
    CONN_HDR_1X03_2_54,
    CONN_HDR_1X04_2_54,
    CONN_HDR_1X06_2_54,
    RES_10K_0402,
    RES_100R_0402,
    global_,
)

__doc__ = "Off-board UI: debug UART, encoder/buttons, OLED."
UART_RX = Port("debug UART RX, into the MCU")
UART_TX = Port("debug UART TX, from the MCU")
ENC_A = Port("encoder A")
ENC_B = Port("encoder B")
ENC_SW = Port("encoder push switch")
PTT = Port("PTT button, to the MCU")
ptt_in = Junction("PTT header pin")
OLED_SDA = Port("OLED I2C data")
OLED_SCL = Port("OLED I2C clock")


@description("Debug UART 1x3 2.54mm header")
class J1(CONN_HDR_1X03_2_54):
    P1 = UART_RX.silkscreen("RX")
    P2 = UART_TX.silkscreen("TX")
    P3 = global_.GND.silkscreen("GND")


@description("Encoder header, KY-040 order")
class J2(CONN_HDR_1X06_2_54):
    P1 = ENC_A.silkscreen("A")
    P2 = ENC_B.silkscreen("B")
    P3 = ENC_SW.silkscreen("SW")
    P4 = global_.RAIL.silkscreen("3V1")
    P5 = global_.GND.silkscreen("GND")
    P6 = global_.NC


@description("PTT button header")
class J4(CONN_HDR_1X03_2_54):
    P1 = ptt_in.silkscreen("PTT")
    P2 = global_.GND.silkscreen("GND")
    P3 = global_.NC


R1 = RES_100R_0402("ptt_in - R1 100R - PTT")
R2 = RES_10K_0402("RAIL - R2 10k - PTT")
C1 = CAP_1N_0402_C0G("PTT - C1 1nF - GND")
ptt_series = Chain("ptt_in - R1 100R - PTT", ptt_in - R1 - PTT)
ptt_pullup = Chain("RAIL - R2 10k - PTT", global_.RAIL - R2 - PTT)
ptt_filter = Chain("PTT - C1 1nF - GND", PTT - C1 - global_.GND)
place_j4 = Rule(
    applies_to=(J4,), edge="N", attracted_to="N", weight=35.0, rot=90, priority=6
)


@description("OLED I2C 1x4 2.54mm header")
class J3(CONN_HDR_1X04_2_54):
    P1 = global_.GND.silkscreen("GND")
    P2 = global_.RAIL.silkscreen("3V1")
    P3 = OLED_SCL.silkscreen("SCL")
    P4 = OLED_SDA.silkscreen("SDA")


place_j1 = Rule(
    applies_to=(J1,),
    edge="N",
    west_of=J2,
    attracted_to="N",
    weight=35.0,
    rot=90,
    priority=7,
)
place_j2 = Rule(
    applies_to=(J2,),
    edge="N",
    west_of=J3,
    attracted_to="N",
    weight=35.0,
    rot=90,
    priority=8,
)
place_j3 = Rule(
    applies_to=(J3,), edge="N", attracted_to="N", weight=35.0, rot=90, priority=9
)
