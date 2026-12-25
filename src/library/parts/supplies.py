from netlist_lang import NoConnect, Supply


class global_:
    GND = Supply("Ground: the reference plane and every pin tied to it.", voltage="0 V")
    RAIL = Supply("3.1 V logic and analog rail from the 3V1 buck.", voltage="3.1 V")
    VBUS_PROT = Supply(
        "USB VBUS after the eFuse.", voltage="5 V (USB VBUS after the eFuse)"
    )
    VPA = Supply(
        "PA drain supply from the envelope buck.",
        voltage="variable, set by PWM_ENV through the envelope buck",
    )
    QUIET = Supply(
        "3.0 V low-noise rail from the quiet LDO: clock generator and TCXO.",
        voltage="3.0 V",
    )
    ANALOG = Supply(
        "3.0 V low-noise analog rail from the analog LDO: VDDA, Tayloe mixer, IQ amps, mic bias.",
        voltage="3.0 V",
    )
    AUX5 = Supply(
        "5 V aux rail from the 5 V LDO: quiet LDO input, gate driver, display, USB ESD reference.",
        voltage="5 V",
    )
    NC = NoConnect(
        "No connection: each pin connected to NC stays on its own (KiCad unconnected-(REF-PadN))."
    )
