from netlist_lang import Chain, Domain, Macro, description
from parts import CAP_1U_0402, CAP_4U7_0402, CAP_100N_0402, IC_TPS7A2030PDBVR, global_

__doc__ = "TPS7A2030 low-noise LDO from AUX5 for ANALOG (3.0 V): ADC reference (VDDA), Tayloe mixer, IQ amps, mic bias."
C1 = CAP_1U_0402("1uF at U1 IN")
C2 = CAP_4U7_0402("4.7uF at U1 OUT")
C3 = CAP_100N_0402("100nF at U1 OUT")


@description("TPS7A2030PDBVR")
class U1(IC_TPS7A2030PDBVR):
    IN = global_.AUX5
    GND = global_.GND
    EN = global_.AUX5
    NC = global_.NC
    OUT = global_.ANALOG


u1_in_decoupling = Chain("1uF at U1 IN", U1.IN - C1 - U1.GND)
u1_out_bulk = Chain("4.7uF at U1 OUT", U1.OUT - C2 - U1.GND)
u1_out_decoupling = Chain("100nF at U1 OUT", U1.OUT - C3 - U1.GND)
analog_ldo = Macro(U1, C1, C2, C3, domain=Domain.HF, cluster="RF_Analog")
