from netlist_lang import Chain, Domain, Junction, Macro, description
from parts import CAP_1U_0603, CAP_10N_0402, CAP_10U_0805, IC_LP2985_50DBVR, global_

__doc__ = "LP2985-50 5 V aux LDO from VBUS_PROT (5 or 9 V) for AUX5: quiet-LDO input, gate driver, display, USB ESD reference."
byp = Junction("LP2985 reference bypass: C3 10nF to GND")
C1 = CAP_1U_0603("1uF at U1 VIN")
C2 = CAP_10U_0805("10uF at U1 VOUT")
C3 = CAP_10N_0402("byp - C3 10nF - GND")


@description("LP2985-50DBVR")
class U1(IC_LP2985_50DBVR):
    VIN = global_.VBUS_PROT
    GND = global_.GND
    ON_OFF = global_.VBUS_PROT
    BYPASS = byp
    VOUT = global_.AUX5


u1_vin_decoupling = Chain("1uF at U1 VIN", U1.VIN - C1 - U1.GND)
u1_vout_bulk = Chain("10uF at U1 VOUT", U1.VOUT - C2 - U1.GND)
byp_to_gnd = Chain("byp - C3 10nF - GND", byp - C3 - global_.GND)
aux5_ldo = Macro(U1, C1, C2, C3, domain=Domain.DIGITAL, cluster="Power_USB")
