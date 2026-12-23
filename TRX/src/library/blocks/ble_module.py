from netlist_lang import Chain, Domain, Macro, Port, Role, Rule, description
from parts import (
    CAP_10U_0603,
    CAP_100N_0402,
    D_BAT54,
    IC_BLE2U_C_ANT,
    RES_0R_0402,
    RES_1K_0402,
    global_,
)

__doc__ = "BLE2U module with UART level/wired-AND parts. AUDIT: LCSC code C9900146207 invalid."
MODE = Port("module mode select, from the MCU")
STA = Port("module status, to the MCU")
MCU_TX = Port("UART data from the MCU TX")
MCU_RX = Port("UART data to the MCU RX")
HDR_TX = Port("debug header TX, from the MCU TX through R2")
HDR_RX = Port("debug header RX, into the MCU RX through D1")
USB_DP = Port("module USB D+, to the USB mux")
USB_DM = Port("module USB D-, to the USB mux")
C1 = CAP_100N_0402("100nF decoupling at U1 VCC")
C2 = CAP_10U_0603("10uF bulk at U1 VCC")
R1 = RES_1K_0402("U1.TXD - R1 1k - MCU_RX")
R2 = RES_0R_0402("MCU_TX - R2 0R - HDR_TX")


@description("BLE2U-C-ANT")
class U1(IC_BLE2U_C_ANT):
    GND = global_.GND.pinout("GND", Role.GND)
    VCC = global_.RAIL.pinout("VCC", Role.PWR)
    BLESTA = STA.pinout("BLESTA", Role.SIGNAL)
    UD_P = USB_DP.pinout("UD+", Role.SIGNAL)
    UD_N = USB_DM.pinout("UD-", Role.SIGNAL)
    RXD = MCU_TX.pinout("RXD", Role.SIGNAL)
    BLE_MODE = MODE.pinout("BLE_MODE", Role.SIGNAL)
    P17 = global_.NC
    P19 = global_.NC
    P4 = global_.NC
    P6 = global_.NC
    P11 = global_.NC
    P7 = global_.NC
    P3 = global_.NC
    P18 = global_.NC
    P21 = global_.NC
    P2 = global_.NC


@description("BAT54C dual Schottky, common cathode")
class D1(D_BAT54):
    A1 = MCU_RX
    K = HDR_RX
    A2 = global_.NC


u1_vcc_decoupling = Chain("100nF decoupling at U1 VCC", U1.VCC - C1 - U1.GND)
u1_vcc_bulk = Chain("10uF bulk at U1 VCC", U1.VCC - C2 - U1.GND)
u1_txd_to_mcu_rx = Chain(
    "U1.TXD - R1 1k - MCU_RX", U1.TXD.pinout("TXD", Role.SIGNAL, MCU_RX) - R1 - MCU_RX
)
mcu_tx_to_hdr_tx = Chain("MCU_TX - R2 0R - HDR_TX", MCU_TX - R2 - HDR_TX)
ble = Macro(
    U1,
    C1,
    C2,
    R1,
    R2,
    D1,
    domain=Domain.UHF,
    emit=(Domain.UHF, Domain.DIGITAL),
    cluster="MCU_BLE",
)
place_ble = Rule(applies_to=(ble,), east_of=U1)
ble_off_pll_vdd = Rule(type="forbid_net", pin=U1.VCC, net="/lo/pll_vdd")
