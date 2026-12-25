__doc__ = "TRX V4 with USB PD: 5 V at boot, 9 V on request for TX (CH224Q), AUX5 from the LP2985"
schema_version = "2.0"
extends = "trx_v4_base"
variant = "pd9v"
library = {"replace": {"usb_c_port_5v": "usb_c_port_pd", "aux5_bead": "aux5_ldo"}}
