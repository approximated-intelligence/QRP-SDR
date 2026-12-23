from netlist_lang import Domain, Macro, Port, SubBlock, description

from blocks import class_e_pa, lpf_ja2gqp, tr_switch

__doc__ = "Transmitter: Class-E PA -> T/R switch -> LPF -> antenna; RX tap from the T/R switch."
CLK = Port("RF drive clock from the PLL")
DRAIN_DET = Port("divided VPA for the MCU ADC")
TR_CTRL = Port("TX/RX select from the MCU")
RX_OUT = Port("RX tap, to the receiver")


@description("class-E PA")
class pa(SubBlock, block=class_e_pa):
    CLK = CLK
    DRAIN_DET = DRAIN_DET


@description("T/R switch")
class trsw(SubBlock, block=tr_switch):
    PA = pa.RF_OUT
    CTRL = TR_CTRL
    RX = RX_OUT


@description("low-pass filter")
class lpf(SubBlock, block=lpf_ja2gqp):
    IN = trsw.ANT


tx_path = Macro(trsw.tr_switch, lpf.lpf, lpf.TP3, domain=Domain.HF, cluster="RF_Analog")
