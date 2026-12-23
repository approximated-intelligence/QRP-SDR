from netlist_lang import Chain, Domain, Junction, Macro, Port, Role, description
from parts import (
    CAP_10U_0805,
    CAP_100N_0402,
    IC_TPS62160DSGR,
    IND_2U2_0603,
    RES_1K_0402,
    RES_28K7_0402,
    RES_64K9_0402,
    RES_100K_0402,
    TP_PAD_D1_5,
    global_,
)

__doc__ = "TPS62160 envelope buck producing VPA, PWM-controlled through an RC into FB (0.8 V)."
PWM = Port("envelope PWM from the MCU, sets VPA")
EN = Port("PA buck enable from the T/R control, high = TX")
fb = Junction("feedback node: R3 from VPA, R4 to GND, PWM injected through R2")
pwm_rc = Junction("PWM after the R1/C1 low-pass")
sw = Junction("switch node: U1 SW to the inductor L1")
L1 = IND_2U2_0603("U1.SW - sw - L1 2.2uH >=1A <=50mR - VPA")
R1 = RES_1K_0402("PWM - R1 1k - pwm_rc - C1 100nF - GND")
C1 = CAP_100N_0402("PWM - R1 1k - pwm_rc - C1 100nF - GND")
R2 = RES_64K9_0402("pwm_rc - R2 64.9k 1% - fb - R3 100k - VPA")
R3 = RES_100K_0402("pwm_rc - R2 64.9k 1% - fb - R3 100k - VPA")
R4 = RES_28K7_0402("fb - R4 28.7k 0.5% - GND")
C2 = CAP_100N_0402("100nF decoupling at U1 VIN")
C3 = CAP_10U_0805("10uF bulk at U1 VIN")
C4 = CAP_100N_0402("100nF decoupling on VPA")
C5 = CAP_10U_0805("10uF bulk on VPA")
TP1 = TP_PAD_D1_5("test point on VPA").silkscreen("PA ENV")
R5 = RES_100K_0402("EN - R5 100k - GND")


@description("TPS62160DSGR")
class U1(IC_TPS62160DSGR):
    EN = EN.pinout("GPIO_TR", Role.SIGNAL)
    VIN = global_.VBUS_PROT.pinout("VIN", Role.PWR)
    PGND = global_.GND.pinout("PGND", Role.GND)
    AGND = global_.GND.pinout("AGND", Role.GND)
    PAD = global_.GND.pinout("GND", Role.GND)
    FB = fb.pinout("FB", Role.SIGNAL, PWM)
    VOS = global_.VPA.pinout("VOS", Role.PWR)
    PG = global_.NC


u1_sw_to_vpa = Chain(
    "U1.SW - sw - L1 2.2uH >=1A <=50mR - VPA",
    U1.SW.pinout("SW", Role.SIGNAL) - sw - L1 - global_.VPA,
)
pwm_to_gnd = Chain(
    "PWM - R1 1k - pwm_rc - C1 100nF - GND", PWM - R1 - pwm_rc - C1 - global_.GND
)
pwm_rc_to_vpa = Chain(
    "pwm_rc - R2 64.9k 1% - fb - R3 100k - VPA", pwm_rc - R2 - fb - R3 - global_.VPA
)
fb_to_gnd = Chain("fb - R4 28.7k 0.5% - GND", fb - R4 - global_.GND)
u1_vin_decoupling = Chain("100nF decoupling at U1 VIN", U1.VIN - C2 - U1.PGND)
u1_vin_bulk = Chain("10uF bulk at U1 VIN", U1.VIN - C3 - U1.PGND)
vpa_decoupling_c4 = Chain("100nF decoupling on VPA", global_.VPA - C4 - global_.GND)
vpa_bulk_c5 = Chain("10uF bulk on VPA", global_.VPA - C5 - global_.GND)
vpa_probe = Chain("test point on VPA", global_.VPA - TP1.P1)
en_to_gnd = Chain("EN - R5 100k - GND", EN - R5 - global_.GND)
buck_env = Macro(
    U1,
    L1,
    R1,
    C1,
    R2,
    R3,
    R4,
    C2,
    C3,
    C4,
    C5,
    TP1,
    R5,
    domain=Domain.SWITCHING,
    emit=(Domain.SWITCHING,),
    cluster="Power_USB",
)
