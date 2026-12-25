from netlist_lang import Chain, Domain, Macro
from parts import CAP_10U_0805, FB_100R_100M_0603, global_

__doc__ = "AUX5 on plain 5 V USB: VBUS_PROT through ferrite FB1 with 10uF, for the quiet LDO input and the gate driver."
FB1 = FB_100R_100M_0603("VBUS_PROT - FB1 50-100R @100MHz - AUX5")
C1 = CAP_10U_0805("10uF on AUX5")
vbus_prot_to_aux5 = Chain(
    "VBUS_PROT - FB1 50-100R @100MHz - AUX5", global_.VBUS_PROT - FB1 - global_.AUX5
)
aux5_bulk = Chain("10uF on AUX5", global_.AUX5 - C1 - global_.GND)
aux5_bead = Macro(FB1, C1, domain=Domain.DIGITAL, cluster="Power_USB")
