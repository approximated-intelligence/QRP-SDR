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
    CAP_100N_0402,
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
R1 = RES_10K_0402("PWM - R1 10k - pwm_rc - C3 2.2nF C0G - GND")
C3 = CAP_2N2_0402_C0G("PWM - R1 10k - pwm_rc - C3 2.2nF C0G - GND")
R2 = RES_10K_0402("pwm_rc - R2 10k - in - C4 2.2nF C0G - GND")
C4 = CAP_2N2_0402_C0G("pwm_rc - R2 10k - in - C4 2.2nF C0G - GND")


@description("TS922")
class U1(IC_TS922):
    IN1_N = out_l.pinout("IN-_A", Role.SIGNAL)
    OUT1 = out_l.pinout("OUT_A", Role.SIGNAL, TIP)
    IN2_N = out_r.pinout("IN-_B", Role.SIGNAL)
    IN1_P = amp_in.pinout("IN+_A", Role.SIGNAL, PWM)
    IN2_P = amp_in.pinout("IN+_B", Role.SIGNAL, PWM)
    VCC_N = global_.GND.pinout("V-", Role.GND)
    OUT2 = out_r.pinout("OUT_B", Role.SIGNAL, RING1)
    VCC_P = global_.RAIL.pinout("V+", Role.PWR)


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
    "PWM - R1 10k - pwm_rc - C3 2.2nF C0G - GND", PWM - R1 - pwm_rc - C3 - global_.GND
)
pwm_rc_to_gnd = Chain(
    "pwm_rc - R2 10k - in - C4 2.2nF C0G - GND", pwm_rc - R2 - amp_in - C4 - global_.GND
)
audio_amp = Macro(
    U1,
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
