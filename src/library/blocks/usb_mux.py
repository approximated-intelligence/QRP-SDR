from netlist_lang import Chain, Port, Role, description
from parts import IC_TS3USB221, RES_1K_0402, global_

__doc__ = "TS3USB221 USB 2:1 mux (BLE / MCU). AUDIT: footprint should be the RSE UQFN-10 1.5x2.0."
COM_DP = Port("USB D+ from the connector")
COM_DM = Port("USB D- from the connector")
A_DP = Port("USB D+ to the BLE module")
A_DM = Port("USB D- to the BLE module")
B_DP = Port("USB D+ to the MCU")
B_DM = Port("USB D- to the MCU")
SEL = Port("mux select from the MCU")
BOOT0 = Port("MCU BOOT0 strap, follows the mux select through R1")
R1 = RES_1K_0402("SEL - R1 1k - BOOT0")


@description("TS3USB221")
class U1(IC_TS3USB221):
    P1D_P = A_DP.pinout("1D+", Role.SIGNAL)
    P1D_N = A_DM.pinout("1D-", Role.SIGNAL)
    P2D_P = B_DP.pinout("2D+", Role.SIGNAL)
    P2D_N = B_DM.pinout("2D-", Role.SIGNAL)
    GND = global_.GND.pinout("GND", Role.GND)
    OE = global_.GND.pinout("OE", Role.GND)
    D_N = COM_DM.pinout("D-", Role.SIGNAL)
    D_P = COM_DP.pinout("D+", Role.SIGNAL)
    S = SEL.pinout("S", Role.SIGNAL)
    VCC = global_.RAIL.pinout("VCC", Role.PWR)


sel_to_boot0 = Chain("SEL - R1 1k - BOOT0", SEL - R1 - BOOT0)
