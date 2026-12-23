from netlist_lang import Domain, Macro, Port, Rule, SubBlock, description

from blocks import class_e_match, class_e_switch, pa_ocp

__doc__ = (
    "Complete Class-E PA: switch, OCP and output network; the hot loop is internal."
)
CLK = Port("RF drive clock from the PLL")
DRAIN_DET = Port("divided VPA for the MCU ADC")
RF_OUT = Port("matched PA output")


@description("class-E switch and driver")
class sw(SubBlock, block=class_e_switch):
    IN = CLK
    DRAIN_DET = DRAIN_DET


@description("over-current protection")
class ocp(SubBlock, block=pa_ocp):
    GATE = sw.GATE
    SENSE = sw.SOURCE


@description("class-E load network")
class match(SubBlock, block=class_e_match):
    DRAIN = sw.DRAIN
    OUT = RF_OUT


pa_subsys = Macro(
    sw.pa_stage, ocp.pa_ocp, match.class_e_match, domain=Domain.HF, cluster="RF_Analog"
)
place_pa_ocp = Rule(
    applies_to=(ocp.U1, ocp.C1, ocp.C2, ocp.R1, ocp.R2), west_of=sw.pa_stage, priority=4
)
place_sw_q1 = Rule(
    applies_to=(sw.Q1,),
    attracted_to="E",
    weight=26.0,
    max_mm={
        sw.U1: 4.5,
        sw.R1: 4.5,
        sw.L2: 6.0,
        ocp.R3: 8.5,
        ocp.Q1: 4.5,
        match.C2: 10.0,
        match.C1: 10.0,
        match.L1: 10.0,
        match.L2: 10.0,
        match.C4: 10.0,
        match.C5: 10.0,
    },
)
