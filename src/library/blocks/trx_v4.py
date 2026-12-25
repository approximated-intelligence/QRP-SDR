from netlist_lang import Domain, Macro, Rule, SubBlock, description

from blocks import (
    analog_ldo,
    audio_amp,
    aux5_bead,
    buck_3v1,
    buck_env,
    efuse_tps2595,
    headset_jack,
    keyer,
    mounting,
    ms5351_tcxo,
    quiet_ldo,
    rx_chain,
    stm32_core,
    tx_chain,
    ui_headers,
    usb_c_port_5v,
)

__doc__ = "TRX V4 board"


@description("STM32U375 core")
class mcu(SubBlock, block=stm32_core):
    pass


@description("USB-C connector")
class usb_port(SubBlock, block=usb_c_port_5v):
    DP = mcu.USB_DP
    DM = mcu.USB_DM
    BOOST = mcu.PD_BOOST


@description("eFuse on VBUS")
class efuse(SubBlock, block=efuse_tps2595):
    VIN = usb_port.VBUS_F


@description("3.1 V rail buck")
class buck_3v1(SubBlock, block=buck_3v1):
    pass


@description("PA envelope buck")
class buck_env(SubBlock, block=buck_env):
    PWM = mcu.PWM_ENV
    EN = mcu.GPIO_TR


@description("headset jack")
class headset(SubBlock, block=headset_jack):
    MIC_ADC = mcu.MIC_ADC
    MIC2_ADC = mcu.MIC2_ADC


@description("headphone amplifier")
class audio_amp(SubBlock, block=audio_amp):
    PWM = mcu.PWM_AUD
    TIP = headset.TIP
    RING1 = headset.RING1


@description("CW key jack and paddles")
class keyer(SubBlock, block=keyer):
    KEY = mcu.KEY
    DET = mcu.KEY_DET
    DAH = mcu.CW_DAH
    DIT = mcu.CW_DIT


@description("off-board UI headers")
class ui(SubBlock, block=ui_headers):
    ENC_A = mcu.ENC_A
    ENC_B = mcu.ENC_B
    ENC_SW = mcu.ENC_SW
    OLED_SCL = mcu.OLED_SCL
    OLED_SDA = mcu.OLED_SDA
    PTT = mcu.PTT
    UART_RX = mcu.UART_RX
    UART_TX = mcu.UART_TX
    PTT_IN = headset.PTT_IN


@description("mounting holes")
class mounting(SubBlock, block=mounting):
    pass


@description("PLL clock")
class lo(SubBlock, block=ms5351_tcxo):
    SCL = mcu.SCL
    SDA = mcu.SDA


@description("receiver")
class rx(SubBlock, block=rx_chain):
    OUT_I = mcu.ADC_I
    OUT_Q = mcu.ADC_Q
    LO0 = lo.CLK0
    LO90 = lo.CLK1


@description("transmitter")
class tx(SubBlock, block=tx_chain):
    DRAIN_DET = mcu.DRAIN_DET
    TR_CTRL = mcu.GPIO_TR
    CLK = lo.CLK2
    RX_OUT = rx.IN


@description("5 V aux supply (bead from VBUS_PROT; LDO in the 9 V PD design)")
class aux5(SubBlock, block=aux5_bead):
    pass


@description("quiet 3.0 V LDO for the clock")
class quiet(SubBlock, block=quiet_ldo):
    pass


@description("low-noise 3.0 V LDO for the analog front end")
class analog(SubBlock, block=analog_ldo):
    pass


mcu_core = Macro(
    mcu.mcu_block, rx.mixer.adc_input, domain=Domain.DIGITAL, cluster="MCU_BLE"
)
usb_front = Macro(
    usb_port.usb_parts,
    efuse.C2,
    efuse.C3,
    efuse.U1,
    efuse.R1,
    efuse.R2,
    efuse.R3,
    efuse.C1,
    domain=Domain.DIGITAL,
    emit=(Domain.DIGITAL,),
    cluster="Power_USB",
)
efuse_probes = Macro(
    efuse.TP1,
    efuse.TP2,
    domain=Domain.DIGITAL,
    emit=(Domain.DIGITAL,),
    cluster="Power_USB",
)
power_subsys = Macro(
    usb_front, efuse_probes, buck_3v1.buck_3v1, buck_env.buck_env, cluster="Power_USB"
)
mic_path = Macro(
    headset.R3,
    headset.C3,
    headset.R1,
    headset.C1,
    headset.R2,
    headset.C2,
    domain=Domain.AUDIO,
    emit=(Domain.DIGITAL,),
    susceptible=(Domain.SWITCHING, Domain.HF),
    cluster="Audio_UI",
)
audio_ui = Macro(
    headset.J1,
    audio_amp.audio_amp,
    mic_path,
    headset.audio_header,
    keyer.thumb_paddles,
    cluster="Audio_UI",
)
rf_frontend = Macro(
    lo.pll_clock,
    tx.pa.pa_subsys,
    tx.tx_path,
    rx.rx_chain,
    tx.lpf.TP2,
    domain=Domain.HF,
    cluster="RF_Analog",
)
ui_headers_on_bottom = Rule(
    applies_to=(
        ui.J1,
        ui.J2,
        keyer.J1,
        ui.J3,
        ui.R1,
        ui.R2,
        ui.C1,
        headset.J1,
        headset.J2,
    ),
    side="bottom",
)
place_usb_port_j1 = Rule(
    applies_to=(usb_port.J1,),
    edge="W",
    attracted_to="NW",
    weight=250.0,
    rot=90,
    max_mm={efuse.U1: 14.0},
    priority=12,
)
place_keyer_j1 = Rule(
    applies_to=(keyer.J1,),
    edge="W",
    south_of=usb_port.J1,
    attracted_to="NW",
    weight=250.0,
    rot=180,
    priority=11,
    north_of=headset.audio_header,
)
place_headset_j1 = Rule(
    applies_to=(headset.J1,),
    edge="W",
    south_of=headset.audio_header,
    attracted_to="NW",
    weight=250.0,
    rot=180,
    priority=10,
)
place_audio_header = Rule(
    applies_to=(headset.audio_header,),
    edge="W",
    south_of=keyer.J1,
    north_of=headset.J1,
    attracted_to="NW",
    weight=250.0,
    rot=90,
    priority=10,
)
place_audio_amp = Rule(
    applies_to=(audio_amp.audio_amp,),
    east_of=(headset.J1, headset.audio_header),
    attracted_to="W",
    weight=24.0,
)
place_mic = Rule(
    applies_to=(mic_path,), north_of=audio_amp.audio_amp, attracted_to="SW", weight=18.0
)
place_usb_front = Rule(
    applies_to=(usb_front,),
    east_of=usb_port.J1,
    attracted_to="NW",
    weight=35.0,
    priority=14,
)
place_buck_3v1 = Rule(
    applies_to=(buck_3v1.buck_3v1,),
    east_of=usb_front,
    attracted_to="W",
    weight=22.0,
    priority=5,
)
place_buck_env = Rule(
    applies_to=(buck_env.buck_env,),
    south_of=buck_3v1.buck_3v1,
    attracted_to="W",
    weight=20.0,
    priority=5,
)
place_pa_stage = Rule(
    applies_to=(tx.pa.sw.pa_stage,),
    attracted_to="E",
    north_of=keyer.thumb_paddles,
    west_of=tx.lpf.L1,
    weight=20.0,
    priority=5,
)
place_class_e_match = Rule(
    applies_to=(tx.pa.match.class_e_match,),
    east_of=tx.pa.sw.Q1,
    west_of=tx.trsw.tr_switch,
    north_of=keyer.thumb_paddles,
    attracted_to="E",
    weight=22.0,
    priority=4,
)
place_tr_switch = Rule(
    applies_to=(tx.trsw.tr_switch,),
    west_of=tx.lpf.lpf,
    north_of=keyer.thumb_paddles,
    attracted_to="E",
    weight=20.0,
    priority=3,
)
place_lpf = Rule(
    applies_to=(tx.lpf.lpf,),
    west_of=tx.lpf.J1,
    north_of=keyer.thumb_paddles,
    attracted_to="E",
    weight=24.0,
    priority=4,
)
place_rx_chain = Rule(
    applies_to=(rx.rx_chain,), south_of=(ui.J3, ui.J2, ui.J1), weight=18.0, priority=2
)
place_lo_u1 = Rule(applies_to=(lo.U1,), max_mm={lo.X1: 6.0, rx.mixer.U1: 12.0})
tp_bottom_access = Rule(applies_to=(mcu.TP2, buck_3v1.TP1, efuse.TP1), side="bottom")
place_tx_lpf_tp2 = Rule(
    applies_to=(tx.lpf.TP2,),
    max_mm={
        tx.lpf.TP1: 12.0,
        rx.match.TP1: 12.0,
        lo.TP2: 12.0,
        lo.TP3: 12.0,
        tx.lpf.TP3: 12.0,
    },
)
guard_buck_env_tp1 = Rule(
    applies_to=(buck_env.TP1,), min_mm={mcu.TP2: 5.0, tx.lpf.TP2: 4.0}
)
guard_buck_3v1_tp1 = Rule(
    applies_to=(buck_3v1.TP1,),
    min_mm={mcu.TP2: 5.0, tx.lpf.TP2: 4.0},
    max_mm={buck_3v1.U1: 10.0},
)
guard_tx_pa_sw_tp1 = Rule(
    applies_to=(tx.pa.sw.TP1,), min_mm={mcu.TP2: 5.0, tx.lpf.TP2: 4.0}
)
guard_rx_match_tp1 = Rule(
    applies_to=(rx.match.TP1,), min_mm={mcu.TP2: 5.0, tx.lpf.TP2: 4.0}
)
guard_lo_tp2 = Rule(applies_to=(lo.TP2,), min_mm={mcu.TP2: 5.0, tx.lpf.TP2: 4.0})
guard_lo_tp3 = Rule(applies_to=(lo.TP3,), min_mm={mcu.TP2: 5.0, tx.lpf.TP2: 4.0})
guard_lo_tp1 = Rule(applies_to=(lo.TP1,), min_mm={mcu.TP2: 5.0, tx.lpf.TP2: 4.0})
guard_tx_lpf_tp1 = Rule(
    applies_to=(tx.lpf.TP1,), min_mm={mcu.TP2: 5.0, tx.lpf.TP2: 4.0}
)
tp_top_access = Rule(
    applies_to=(
        rx.mixer.TP1,
        lo.TP1,
        tx.pa.sw.TP1,
        lo.TP2,
        lo.TP3,
        rx.match.TP1,
        tx.lpf.TP2,
        tx.lpf.TP1,
        tx.lpf.TP3,
        buck_env.TP1,
        rx.mixer.i_filter.TP1,
        rx.mixer.q_filter.TP1,
    ),
    side="top",
)
place_rx_bpf = Rule(
    applies_to=(rx.match.rx_bpf,), west_of=tx.trsw.tr_switch, priority=2
)
tp_silk_halo = Rule(
    applies_to=(
        mcu.TP1,
        efuse.TP2,
        mcu.TP2,
        buck_3v1.TP1,
        buck_env.TP1,
        rx.mixer.TP1,
        lo.TP1,
        tx.pa.sw.TP1,
        rx.mixer.i_filter.TP1,
        rx.mixer.q_filter.TP1,
        lo.TP2,
        lo.TP3,
        rx.match.TP1,
        tx.lpf.TP2,
        tx.lpf.TP1,
        tx.lpf.TP3,
        efuse.TP1,
    ),
    escape_halo_mm=2.2,
)
guard_tx_lpf_tp3 = Rule(
    applies_to=(tx.lpf.TP3,), min_mm={mcu.TP2: 5.0, tx.lpf.TP2: 4.0}
)
place_efuse_tp1 = Rule(
    applies_to=(efuse.TP1,),
    max_mm={efuse.U1: 10.0},
    min_mm={mcu.TP2: 4.0, tx.lpf.TP2: 4.0},
)
band_40m_hand_solder_silk = Rule(
    applies_to=(
        tx.pa.match.C1,
        tx.pa.match.C2,
        tx.pa.match.L1,
        tx.pa.match.L2,
        tx.pa.match.C4,
        tx.pa.match.C5,
        tx.lpf.C1,
        tx.lpf.C2,
        tx.lpf.L1,
        tx.lpf.C3,
        tx.lpf.C4,
        tx.lpf.L2,
        tx.lpf.C5,
        tx.lpf.C6,
        rx.match.C1,
        rx.match.L1,
        rx.match.C2,
        rx.mixer.C3,
        rx.mixer.C4,
        rx.mixer.C5,
        rx.mixer.C6,
    ),
    silkscreen=False,
)
place_buck_env_tp1 = Rule(applies_to=(buck_env.TP1,), max_mm={tx.pa.sw.L2: 8.0})
place_adc_input = Rule(
    applies_to=(rx.mixer.i_filter.C3, rx.mixer.q_filter.C3), max_mm={mcu.U1: 16.0}
)
