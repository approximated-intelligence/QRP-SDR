from netlist_lang import Chain, Junction, Port, description
from parts import D_BAT54, Q_IRLML6344, RES_100R_0402, global_

__doc__ = "Back-to-back MOSFET pair with asymmetric RC-diode gate drive."
A = Port("one side of the bidirectional switch")
B = Port("other side of the bidirectional switch")
DRIVE = Port("gate drive of the back-to-back FETs")
gate = Junction("common gate of the back-to-back FETs")
R1 = RES_100R_0402("DRIVE - R1 100R 1% - gate")


@description("IRLML6344")
class Q1(Q_IRLML6344):
    G = gate
    D = A


@description("IRLML6344")
class Q2(Q_IRLML6344):
    G = gate
    S = Q1.S
    D = B


@description("BAT54C dual Schottky, common cathode")
class D1(D_BAT54):
    A1 = gate
    K = DRIVE
    A2 = global_.NC


drive_to_gate = Chain("DRIVE - R1 100R 1% - gate", DRIVE - R1 - gate)
