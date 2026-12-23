from netlist_lang import Chain, Domain, Junction, Macro, Port, Role, Rule, description
from parts import (
    CAP_4U7_0402,
    CAP_10U_0603,
    CAP_10U_0805,
    CAP_100N_0402,
    CONN_HDR_2X05_1_27_SMD,
    IC_STM32U375CEU6,
    LED_GREEN_0805,
    LED_RED_0805,
    RES_4K7_0402,
    RES_10K_0402,
    RES_510R_0402,
    RES_680R_0603,
    TP_PAD_D1_5,
    global_,
)

__doc__ = "STM32U375 core: decoupling, VCAP, SWD, status LEDs, I2C/OLED pull-ups, BOOT0 strap."
ENC_A = Port("encoder A")
ENC_B = Port("encoder B")
ENC_SW = Port("encoder push switch")
KEY = Port("KEY touch pad")
PTT = Port("PTT button input")
ADC_I = Port("I baseband ADC input")
ADC_Q = Port("Q baseband ADC input")
DRAIN_DET = Port("PA drain detector ADC input")
KEY_DET = Port("key plug detect input")
MIC_ADC = Port("headset mic ADC input")
PWM_AUD = Port("audio PWM output")
OLED_SCL = Port("OLED I2C clock")
OLED_SDA = Port("OLED I2C data")
PWM_ENV = Port("envelope PWM output")
UART_TX = Port("USART1 TX")
UART_RX = Port("USART1 RX")
USB_DM = Port("USB D-")
USB_DP = Port("USB D+")
CW_DAH = Port("dah paddle input")
PDM_CLK = Port("PDM mic clock output")
PDM_DAT = Port("PDM mic data input")
CW_DIT = Port("dit paddle input")
SCL = Port("I2C clock to the PLL")
SDA = Port("I2C data to the PLL")
BOOT0 = Junction("BOOT0 strap: R8 to GND and TP1")
GPIO_TR = Port("T/R switch control output")
swdio = Junction("SWD data")
nrst = Junction("MCU reset")
swclk = Junction("SWD clock")
led_tx = Junction("TX LED drive")
led_rx = Junction("RX LED drive")
C1 = CAP_100N_0402("100nF decoupling at U1 VDD")
C2 = CAP_100N_0402("100nF decoupling at U1 VDD")
C3 = CAP_100N_0402("100nF decoupling at U1 VDD")
C4 = CAP_10U_0603("10uF bulk at U1 VDD")
C5 = CAP_100N_0402("100nF decoupling at U1 VDDA")
C6 = CAP_10U_0805("10uF bulk at U1 VDDA")
R1 = RES_510R_0402("RAIL - R1 510R - D1.A")
R2 = RES_680R_0603("U1.PA5 - led_tx - R2 680R - D2.A")
R3 = RES_510R_0402("U1.PA7 - led_rx - R3 510R - D3.A")
R4 = RES_4K7_0402("RAIL - R4 4.7k - OLED_SCL")
R5 = RES_4K7_0402("RAIL - R5 4.7k - OLED_SDA")
R6 = RES_4K7_0402("RAIL - R6 4.7k - SCL")
R7 = RES_4K7_0402("RAIL - R7 4.7k - SDA")
R8 = RES_10K_0402("BOOT0 - R8 10k - GND")
TP1 = TP_PAD_D1_5("test point on BOOT0").silkscreen("BOOT0")
PD_BOOST = Port("USB PD boost request to the CH224Q")
TP2 = TP_PAD_D1_5("test point on GND").silkscreen("GND")


@description("STM32U375CEU6")
class U1(IC_STM32U375CEU6):
    VBAT = global_.RAIL.pinout("VBAT/VDD", Role.PWR)
    VDDA = global_.RAIL.pinout("VDDA", Role.PWR)
    VDD = global_.RAIL.pinout("VDD", Role.PWR)
    PC13 = ENC_A.pinout("PC13_ENC_A", Role.SIGNAL)
    PC14_OSC32_IN = ENC_B.pinout("PC14_ENC_B", Role.SIGNAL)
    PC15_OSC32_OUT = KEY.pinout("PC15_KEY", Role.SIGNAL)
    VSSA = global_.GND.pinout("VSSA", Role.GND)
    VSS = global_.GND.pinout("VSS", Role.GND)
    EP = global_.GND.pinout("EP_GND", Role.GND)
    PA0 = ADC_I.pinout("PA0_ADC_I", Role.SIGNAL)
    PA1 = ADC_Q.pinout("PA1_ADC_Q", Role.SIGNAL)
    PA2 = DRAIN_DET.pinout("PA2_DRAIN_DET", Role.SIGNAL, global_.VPA)
    PA3 = global_.NC
    PA4 = MIC_ADC.pinout("PA4_MIC_ADC", Role.SIGNAL)
    PA6 = PWM_AUD.pinout("PA6_PWM_AUD", Role.SIGNAL)
    PB0 = PD_BOOST.pinout("PB0_PD_BOOST", Role.SIGNAL)
    PB1 = PTT.pinout("PB1_PTT", Role.SIGNAL)
    PB10 = OLED_SCL.pinout("PB10_OLED_SCL", Role.SIGNAL)
    PB12 = global_.NC
    PB13 = global_.NC
    PB14 = OLED_SDA.pinout("PB14_OLED_SDA", Role.SIGNAL)
    PA8 = PWM_ENV.pinout("PA8_PWM_ENV", Role.SIGNAL)
    PA9 = UART_TX.pinout("PA9_USART1_TX", Role.SIGNAL)
    PA10 = UART_RX.pinout("PA10_USART1_RX", Role.SIGNAL)
    PA11 = USB_DM.pinout("PA11_USB_DM", Role.SIGNAL)
    PA12 = USB_DP.pinout("PA12_USB_DP", Role.SIGNAL)
    PA15 = CW_DAH.pinout("PA15_CW_DAH", Role.SIGNAL)
    PB3 = PDM_CLK.pinout("PB3_PDM_CLK", Role.SIGNAL)
    PB4 = PDM_DAT.pinout("PB4_PDM_DAT", Role.SIGNAL)
    PB5 = CW_DIT.pinout("PB5_CW_DIT", Role.SIGNAL)
    PB6 = SCL.pinout("PB6_I2C_SCL", Role.SIGNAL)
    PB7 = SDA.pinout("PB7_I2C_SDA", Role.SIGNAL)
    PH3_BOOT0 = BOOT0.pinout("PH3_BOOT0", Role.STRAP_GND, global_.GND)
    PB8 = GPIO_TR.pinout("PB8_GPIO_TR", Role.SIGNAL)
    PB9 = ENC_SW.pinout("PB9_ENC_SW", Role.SIGNAL)
    PB15 = global_.NC
    PH0_OSC_IN = KEY_DET.pinout("PH0_KEY_DET", Role.SIGNAL)
    PH1_OSC_OUT = global_.NC
    PB2 = global_.NC
    PA13 = swdio.pinout("PA13_SWDIO", Role.SIGNAL)
    PA14 = swclk.pinout("PA14_SWCLK", Role.SIGNAL)
    NRST = nrst.pinout("NRST", Role.SIGNAL)


@description("SWD 2x5 1.27mm Cortex-M")
class J1(CONN_HDR_2X05_1_27_SMD):
    VTref = global_.RAIL.silkscreen("3V1")
    nRESET = nrst.silkscreen("RST")
    GND = global_.GND.silkscreen("GND")
    GNDDetect = global_.GND
    SWDIO = swdio.silkscreen("DIO")
    SWCLK = swclk.silkscreen("CLK")
    KEY = global_.NC
    NC_TDI = global_.NC
    SWO = global_.NC


@description("Green 0805")
class D1(LED_GREEN_0805):
    K = global_.GND


@description("Red 0805")
class D2(LED_RED_0805):
    K = global_.GND


@description("Green 0805")
class D3(LED_GREEN_0805):
    K = global_.GND


u1_vdd_decoupling = Chain("100nF decoupling at U1 VDD", U1.VDD - C1 - U1.VSS)
u1_vdd_decoupling_2 = Chain("100nF decoupling at U1 VDD", U1.VDD - C2 - U1.VSS)
u1_vdd_decoupling_3 = Chain("100nF decoupling at U1 VDD", U1.VDD - C3 - U1.VSS)
u1_vdd_bulk = Chain("10uF bulk at U1 VDD", U1.VDD - C4 - U1.VSS)
u1_vdda_decoupling = Chain("100nF decoupling at U1 VDDA", U1.VDDA - C5 - U1.VSSA)
u1_vdda_bulk = Chain("10uF bulk at U1 VDDA", U1.VDDA - C6 - U1.VSSA)
rail_to_d1_a = Chain("RAIL - R1 510R - D1.A", global_.RAIL - R1 - D1.A)
u1_pa5_to_d2_a = Chain(
    "U1.PA5 - led_tx - R2 680R - D2.A",
    U1.PA5.pinout("PA5_LED_TX", Role.SIGNAL, D2.A) - led_tx - R2 - D2.A,
)
u1_pa7_to_d3_a = Chain(
    "U1.PA7 - led_rx - R3 510R - D3.A",
    U1.PA7.pinout("PA7_LED_RX", Role.SIGNAL, D3.A) - led_rx - R3 - D3.A,
)
rail_to_oled_scl = Chain("RAIL - R4 4.7k - OLED_SCL", global_.RAIL - R4 - OLED_SCL)
rail_to_oled_sda = Chain("RAIL - R5 4.7k - OLED_SDA", global_.RAIL - R5 - OLED_SDA)
rail_to_scl = Chain("RAIL - R6 4.7k - SCL", global_.RAIL - R6 - SCL)
rail_to_sda = Chain("RAIL - R7 4.7k - SDA", global_.RAIL - R7 - SDA)
boot0_to_gnd = Chain("BOOT0 - R8 10k - GND", BOOT0 - R8 - global_.GND)
boot0_probe = Chain("test point on BOOT0", BOOT0 - TP1.P1)
gnd_probe = Chain("test point on GND", global_.GND - TP2.P1)
C7 = CAP_4U7_0402("4.7uF at U1 VCAP")
u1_vcap = Chain("4.7uF at U1 VCAP", U1.VCAP.pinout("VCAP", Role.PWR) - C7 - global_.GND)
swd = Macro(
    J1, TP1, R8, domain=Domain.DIGITAL, emit=(Domain.DIGITAL,), cluster="MCU_BLE"
)
mcu_block = Macro(
    U1,
    swd,
    D1,
    D2,
    D3,
    R1,
    R2,
    R3,
    R4,
    R5,
    R6,
    R7,
    C1,
    C2,
    C3,
    C4,
    C5,
    C6,
    TP2,
    C7,
    domain=Domain.DIGITAL,
    emit=(Domain.DIGITAL,),
    cluster="MCU_BLE",
)
place_mcu_block = Rule(applies_to=(mcu_block,), at="CENTER", anchor=U1, rot=45)
place_u1 = Rule(applies_to=(U1,), rot=45, escape_halo_mm=3.0)
place_j1 = Rule(applies_to=(J1,), max_mm={U1: 14.0})
