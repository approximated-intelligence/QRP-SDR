from netlist_lang import (
    Chain,
    Domain,
    Junction,
    Macro,
    Port,
    Role,
    SubBlock,
    description,
)
from parts import (
    CAP_1U_0603,
    CAP_2N2_0402_C0G,
    CAP_10U_0805,
    CAP_100N_0402,
    FB_100R_100M_0603,
    IC_74LVC1G04,
    IC_TS922,
    RES_10K_0402,
    global_,
)

from blocks import hp_out_leg

__doc__ = "TS922 sidetone/RX audio amp: PWM RC filter in, two output legs."
PWM = Port("audio PWM from the MCU, before the RC low-pass")
TIP = Port("left headphone output, to the jack tip")
RING1 = Port("right headphone output, to the jack ring 1")
amp_in = Junction("second RC node, to both op-amp + inputs")
pwm_rc = Junction("PWM after the first R1/C3 low-pass")
out_l = Junction("op-amp A output, wired as a unity-gain follower")
out_r = Junction("op-amp B output, wired as a unity-gain follower")
C1 = CAP_100N_0402("100nF decoupling at U1 VCC+")
C2 = CAP_1U_0603("1uF bulk at U1 VCC+")
R1 = RES_10K_0402("pwm_buf - R1 10k - pwm_rc - C3 2.2nF C0G - GND")
C3 = CAP_2N2_0402_C0G("pwm_buf - R1 10k - pwm_rc - C3 2.2nF C0G - GND")
R2 = RES_10K_0402("pwm_rc - R2 10k - in - C4 2.2nF C0G - GND")
C4 = CAP_2N2_0402_C0G("pwm_rc - R2 10k - in - C4 2.2nF C0G - GND")
pwm_buf = Junction("PWM re-driven by U2 from ANALOG, into the R1/C3 low-pass")
amp_vcc = Junction("TS922 supply: AUX5 through bead FB1, C5 10uF")
FB1 = FB_100R_100M_0603("AUX5 - FB1 bead - amp_vcc - C5 10uF - GND")
C5 = CAP_10U_0805("AUX5 - FB1 bead - amp_vcc - C5 10uF - GND")
C6 = CAP_100N_0402("100nF decoupling at U2 VCC")


@description("74LVC1G04 PWM re-driver on ANALOG")
class U2(IC_74LVC1G04):
    A = PWM
    Y = pwm_buf
    VCC = global_.ANALOG
    GND = global_.GND
    NC = global_.NC


aux5_to_amp_vcc = Chain(
    "AUX5 - FB1 bead - amp_vcc - C5 10uF - GND",
    global_.AUX5 - FB1 - amp_vcc - C5 - global_.GND,
)
u2_vcc_decoupling = Chain("100nF decoupling at U2 VCC", U2.VCC - C6 - U2.GND)


@description("TS922")
class U1(IC_TS922):
    IN1_N = out_l.pinout("IN-_A", Role.SIGNAL)
    OUT1 = out_l.pinout("OUT_A", Role.SIGNAL, TIP)
    IN2_N = out_r.pinout("IN-_B", Role.SIGNAL)
    IN1_P = amp_in.pinout("IN+_A", Role.SIGNAL, pwm_buf)
    IN2_P = amp_in.pinout("IN+_B", Role.SIGNAL, pwm_buf)
    VCC_N = global_.GND.pinout("V-", Role.GND)
    OUT2 = out_r.pinout("OUT_B", Role.SIGNAL, RING1)
    VCC_P = amp_vcc.pinout("V+", Role.PWR)


@description("left headphone leg")
class left(SubBlock, block=hp_out_leg):
    IN = out_l
    OUT = TIP


@description("right headphone leg")
class right(SubBlock, block=hp_out_leg):
    IN = out_r
    OUT = RING1


u1_vcc_p_decoupling = Chain("100nF decoupling at U1 VCC+", U1.VCC_P - C1 - U1.VCC_N)
u1_vcc_p_bulk = Chain("1uF bulk at U1 VCC+", U1.VCC_P - C2 - U1.VCC_N)
pwm_to_gnd = Chain(
    "pwm_buf - R1 10k - pwm_rc - C3 2.2nF C0G - GND",
    pwm_buf - R1 - pwm_rc - C3 - global_.GND,
)
pwm_rc_to_gnd = Chain(
    "pwm_rc - R2 10k - in - C4 2.2nF C0G - GND", pwm_rc - R2 - amp_in - C4 - global_.GND
)
audio_amp = Macro(
    U1,
    U2,
    FB1,
    C5,
    C6,
    C1,
    C2,
    R1,
    C3,
    R2,
    C4,
    left.R1,
    right.R1,
    left.C1,
    right.C1,
    left.R2,
    right.R2,
    domain=Domain.AUDIO,
    susceptible=(Domain.SWITCHING, Domain.HF, Domain.UHF),
    cluster="Audio_UI",
)
