from netlist_lang import Mechanical, Probe, TwoPin, description


@description("100nF")
class CAP_100N_0402(
    TwoPin, value="100nF", footprint="Capacitor_SMD:C_0402_1005Metric", lcsc="C1525"
):
    pass


@description("100uF")
class CAP_100U_0805(
    TwoPin, value="100uF", footprint="Capacitor_SMD:C_0805_2012Metric", lcsc="C141660"
):
    pass


@description("10nF")
class CAP_10N_0402(
    TwoPin, value="10nF", footprint="Capacitor_SMD:C_0402_1005Metric", lcsc="C15195"
):
    pass


@description("10nF C0G")
class CAP_10N_1206_C0G(
    TwoPin, value="10nF C0G", footprint="Capacitor_SMD:C_1206_3216Metric", lcsc="C97928"
):
    pass


@description("10uF")
class CAP_10U_0603(
    TwoPin, value="10uF", footprint="Capacitor_SMD:C_0603_1608Metric", lcsc="C19702"
):
    pass


@description("10uF")
class CAP_10U_0805(
    TwoPin, value="10uF", footprint="Capacitor_SMD:C_0805_2012Metric", lcsc="C15850"
):
    pass


@description("180pF C0G 1%")
class CAP_180P_0402_C0G(
    TwoPin,
    value="180pF C0G 1%",
    footprint="Capacitor_SMD:C_0402_1005Metric",
    lcsc="C106999",
):
    pass


@description("1nF C0G 5%")
class CAP_1N_0402_C0G(
    TwoPin,
    value="1nF C0G 5%",
    footprint="Capacitor_SMD:C_0402_1005Metric",
    lcsc="C883557",
):
    pass


@description("1.5nF C0G ±1%")
class CAP_1N5_0805_C0G(
    TwoPin,
    value="1.5nF C0G ±1%",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C541572",
):
    pass


@description("1.8nF C0G 2%")
class CAP_1N8_0402_C0G(
    TwoPin,
    value="1.8nF C0G 2%",
    footprint="Capacitor_SMD:C_0402_1005Metric",
    lcsc="C385028",
):
    pass


@description("1uF")
class CAP_1U_0402(
    TwoPin, value="1uF", footprint="Capacitor_SMD:C_0402_1005Metric", lcsc="C52923"
):
    pass


@description("1uF")
class CAP_1U_0603(
    TwoPin, value="1uF", footprint="Capacitor_SMD:C_0603_1608Metric", lcsc="C15849"
):
    pass


@description("240pF C0G")
class CAP_240P_0805_C0G(
    TwoPin,
    value="240pF C0G",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C520005",
):
    pass


@description("27pF C0G ±1%")
class CAP_27P_0603_C0G(
    TwoPin,
    value="27pF C0G ±1%",
    footprint="Capacitor_SMD:C_0603_1608Metric",
    lcsc="C519484",
):
    pass


@description("2.2nF C0G")
class CAP_2N2_0402_C0G(
    TwoPin,
    value="2.2nF C0G",
    footprint="Capacitor_SMD:C_0402_1005Metric",
    lcsc="C2987940",
):
    pass


@description("2.2nF C0G ±1%")
class CAP_2N2_0805_C0G(
    TwoPin,
    value="2.2nF C0G ±1%",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C1517809",
):
    pass


@description("360pF C0G")
class CAP_360P_0805_C0G(
    TwoPin,
    value="360pF C0G",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C327150",
):
    pass


@description("430pF C0G")
class CAP_430P_0805_C0G(
    TwoPin,
    value="430pF C0G",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C3899545",
):
    pass


@description("47pF C0G ±1%")
class CAP_47P_0603_C0G(
    TwoPin,
    value="47pF C0G ±1%",
    footprint="Capacitor_SMD:C_0603_1608Metric",
    lcsc="C519486",
):
    pass


@description("4.7uF 10V X5R 20% 0402, Samsung CL05A475MP5NRNC (STM32 VCAP)")
class CAP_4U7_0402(
    TwoPin, value="4.7uF", footprint="Capacitor_SMD:C_0402_1005Metric", lcsc="C23733"
):
    pass


@description("560pF C0G ±1%")
class CAP_560P_0805_C0G(
    TwoPin,
    value="560pF C0G ±1%",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C527188",
):
    pass


@description("680pF C0G 1%")
class CAP_680P_0402_C0G(
    TwoPin,
    value="680pF C0G 1%",
    footprint="Capacitor_SMD:C_0402_1005Metric",
    lcsc="C307451",
):
    pass


@description("910pF C0G")
class CAP_910P_0603_C0G(
    TwoPin,
    value="910pF C0G",
    footprint="Capacitor_SMD:C_0603_1608Metric",
    lcsc="C3037659",
):
    pass


@description("5-30pF trimmer")
class CAP_TRIM_5_30P_TZC3(
    TwoPin,
    value="5-30pF trimmer",
    footprint="Capacitor_SMD:C_Trimmer_Murata_TZC3",
    lcsc="C2988749",
    spice_value="18p",
):
    pass


@description("50-100R @100MHz")
class FB_100R_100M_0603(
    TwoPin,
    value="50-100R @100MHz",
    footprint="Inductor_SMD:L_0603_1608Metric",
    lcsc="C107332",
    pass_power=True,
):
    pass


@description("10uH")
class IND_10U_0603(
    TwoPin,
    value="10uH",
    footprint="Inductor_SMD:L_0603_1608Metric",
    pass_power=True,
    lcsc="C1035",
):
    pass


@description("10uH RF choke")
class IND_10U_1812(
    TwoPin,
    value="10uH RF choke",
    footprint="Inductor_SMD:L_1812_4532Metric",
    lcsc="C2928632",
    pass_power=True,
):
    pass


@description("10uH Isat>=2A DCR<=70mR")
class IND_10U_6x6(
    TwoPin,
    value="10uH Isat>=2A DCR<=70mR",
    footprint="Inductor_SMD:L_6.3x6.3_H3",
    pass_power=True,
):
    pass


@description("150nH")
class IND_150N_1812(
    TwoPin,
    value="150nH",
    footprint="Inductor_SMD:L_1812_4532Metric",
    lcsc="C49241325",
    pass_power=True,
):
    pass


@description("220nH")
class IND_220N_1812(
    TwoPin,
    value="220nH",
    footprint="Inductor_SMD:L_1812_4532Metric",
    lcsc="C52259870",
    pass_power=True,
):
    pass


@description("270nH")
class IND_270N_1812(
    TwoPin,
    value="270nH",
    footprint="Inductor_SMD:L_1812_4532Metric",
    lcsc="C52259871",
    pass_power=True,
):
    pass


@description("2.2uH >=1A <=50mR")
class IND_2U2_0603(
    TwoPin,
    value="2.2uH >=1A <=50mR",
    footprint="Inductor_SMD:L_0603_1608Metric",
    lcsc="C394950",
    pass_power=True,
):
    pass


@description("68nH")
class IND_68N_1812(
    TwoPin,
    value="68nH",
    footprint="Inductor_SMD:L_1812_4532Metric",
    lcsc="C22416540",
    pass_power=True,
):
    pass


@description("82nH")
class IND_82N_1812(
    TwoPin,
    value="82nH",
    footprint="Inductor_SMD:L_1812_4532Metric",
    lcsc="C19191668",
    pass_power=True,
):
    pass


@description("M3")
class MH_M3(
    Mechanical, value="M3", footprint="MountingHole:MountingHole_3.2mm_M3", dnp=True
):
    pass


@description("M3 GND")
class MH_M3_GND(
    Probe,
    value="M3 GND",
    footprint="MountingHole:MountingHole_3.2mm_M3_ISO14580_Pad",
    dnp=True,
):
    pass


@description("TOUCH")
class PAD_CAPTOUCH_11X9_5(
    Probe, value="TOUCH", footprint="Custom:CapTouch_Pad_11x9.5mm", probe=True, dnp=True
):
    pass


@description("0R")
class RES_0R_0402(
    TwoPin,
    value="0R",
    footprint="Resistor_SMD:R_0402_1005Metric",
    lcsc="C17168",
    pass_power=True,
):
    pass


@description("50mΩ 1%")
class RES_0R05_2512(
    TwoPin, value="50mΩ 1%", footprint="Resistor_SMD:R_2512_6332Metric", lcsc="C346860"
):
    pass


@description("100k")
class RES_100K_0402(
    TwoPin, value="100k", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C25741"
):
    pass


@description("100R 1%")
class RES_100R_0402(
    TwoPin, value="100R 1%", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C25076"
):
    pass


@description("10k")
class RES_10K_0402(
    TwoPin, value="10k", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C25744"
):
    pass


@description("10R")
class RES_10R_0402(
    TwoPin, value="10R", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C25077"
):
    pass


@description("11.3k 1%")
class RES_11K3_0402(
    TwoPin, value="11.3k 1%", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C189473"
):
    pass


@description("18.2k 1%")
class RES_18K2_0402(
    TwoPin,
    value="18.2k 1%",
    footprint="Resistor_SMD:R_0402_1005Metric",
    lcsc="C2998079",
):
    pass


@description("1k")
class RES_1K_0402(
    TwoPin, value="1k", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C11702"
):
    pass


@description("1M")
class RES_1M_0402(
    TwoPin, value="1M", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C26083"
):
    pass


@description("24k")
class RES_24K_0603(
    TwoPin, value="24k", footprint="Resistor_SMD:R_0603_1608Metric", lcsc="C23352"
):
    pass


@description("2.2k")
class RES_2K2_0402(
    TwoPin, value="2.2k", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C25879"
):
    pass


@description("301R 1%")
class RES_301R_0402(
    TwoPin, value="301R 1%", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C453634"
):
    pass


@description("383k 1%")
class RES_383K_0402(
    TwoPin, value="383k 1%", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C45993"
):
    pass


@description("4.7k")
class RES_4K7_0402(
    TwoPin, value="4.7k", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C25900"
):
    pass


@description("4.7R")
class RES_4R7_0603(
    TwoPin, value="4.7R", footprint="Resistor_SMD:R_0603_1608Metric", lcsc="C23164"
):
    pass


@description("50k 1%")
class RES_50K_0402(
    TwoPin, value="50k 1%", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C166559"
):
    pass


@description("510R")
class RES_510R_0402(
    TwoPin, value="510R", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C25123"
):
    pass


@description("5.1k")
class RES_5K1_0402(
    TwoPin, value="5.1k", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C25905"
):
    pass


@description("64.9k 1%")
class RES_64K9_0402(
    TwoPin, value="64.9k 1%", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C416566"
):
    pass


@description("680R")
class RES_680R_0603(
    TwoPin, value="680R", footprint="Resistor_SMD:R_0603_1608Metric", lcsc="C23228"
):
    pass


@description("9.53k 1%")
class RES_9K53_0402(
    TwoPin, value="9.53k 1%", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C966714"
):
    pass


@description("Speaker 32Ω")
class SPK_32R_15X6(
    TwoPin,
    value="Speaker 32Ω",
    footprint="Custom:Speaker_SMD_15x6mm_HDR-150632RA-13P",
    lcsc="C22375255",
):
    pass


@description("TP")
class TP_INLINE_0_9X1_1(
    Probe, value="TP", footprint="Custom:TestPoint_Inline_0.9x1.1mm", probe=True
):
    pass


@description("TP")
class TP_PAD_D1_5(
    Probe, value="TP", footprint="TestPoint:TestPoint_Pad_D1.5mm", probe=True
):
    pass


@description("0R jumper across a cell element of the unified LPF")
class JUMPER_0R_1812(
    TwoPin,
    value="0R jumper",
    footprint="Inductor_SMD:L_1812_4532Metric",
    lcsc="C2907555",
):
    pass


@description("34.8k 0.5%")
class RES_34K8_0402(
    TwoPin,
    value="34.8k 0.5%",
    footprint="Resistor_SMD:R_0402_1005Metric",
    lcsc="C187967",
):
    pass


@description("28.7k 0.5%")
class RES_28K7_0402(
    TwoPin,
    value="28.7k 0.5%",
    footprint="Resistor_SMD:R_0402_1005Metric",
    lcsc="C407736",
):
    pass


@description("1.2R 1%")
class RES_1R2_0603(
    TwoPin, value="1.2R 1%", footprint="Resistor_SMD:R_0603_1608Metric", lcsc="C170507"
):
    pass


@description("100R 1W")
class RES_100R_2512(
    TwoPin, value="100R 1W", footprint="Resistor_SMD:R_2512_6332Metric", lcsc="C35218"
):
    pass


@description("47uF 25V X5R")
class CAP_47U_1206(
    TwoPin,
    value="47uF 25V X5R",
    footprint="Capacitor_SMD:C_1206_3216Metric",
    lcsc="C76659",
):
    pass


@description("1uH Isat 3.2A DCR 65mR")
class IND_1U_4012(
    TwoPin,
    value="1uH Isat 3.2A DCR 65mR",
    footprint="Inductor_SMD:L_Changjiang_FNR4012S",
    lcsc="C167773",
):
    pass


@description("2.2uH Isat 2.3A DCR 104mR")
class IND_2U2_4012(
    TwoPin,
    value="2.2uH Isat 2.3A DCR 104mR",
    footprint="Inductor_SMD:L_Changjiang_FNR4012S",
    lcsc="C167776",
):
    pass


@description("4.7pF C0G ±0.1pF")
class CAP_4P7_0805_C0G(
    TwoPin,
    value="4.7pF C0G ±0.1pF",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C519993",
):
    pass


@description("36pF C0G ±1%")
class CAP_36P_0603_C0G(
    TwoPin,
    value="36pF C0G ±1%",
    footprint="Capacitor_SMD:C_0603_1608Metric",
    lcsc="C519492",
):
    pass


@description("47pF C0G 100V ±2%")
class CAP_47P_0805_C0G(
    TwoPin,
    value="47pF C0G 100V ±2%",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C527195",
):
    pass


@description("180pF C0G 100V")
class CAP_180P_0805_C0G(
    TwoPin,
    value="180pF C0G 100V",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C527205",
):
    pass


@description("220pF C0G ±1%")
class CAP_220P_0805_C0G(
    TwoPin,
    value="220pF C0G ±1%",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C541563",
):
    pass


@description("300pF C0G ±1%")
class CAP_300P_0805_C0G(
    TwoPin,
    value="300pF C0G ±1%",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C541567",
):
    pass


@description("510pF C0G")
class CAP_510P_0805_C0G(
    TwoPin,
    value="510pF C0G",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C309486",
):
    pass


@description("820pF C0G ±2%")
class CAP_820P_0805_C0G(
    TwoPin,
    value="820pF C0G ±2%",
    footprint="Capacitor_SMD:C_0805_2012Metric",
    lcsc="C309484",
):
    pass


@description("100nH")
class IND_100N_1812(
    TwoPin,
    value="100nH",
    footprint="Inductor_SMD:L_1812_4532Metric",
    lcsc="C52259866",
    pass_power=True,
):
    pass


@description("120nH ±2%")
class IND_120N_1812(
    TwoPin,
    value="120nH ±2%",
    footprint="Inductor_SMD:L_1812_4532Metric",
    lcsc="C20417022",
    pass_power=True,
):
    pass


@description("330nH")
class IND_330N_1812(
    TwoPin,
    value="330nH",
    footprint="Inductor_SMD:L_1812_4532Metric",
    lcsc="C52259872",
    pass_power=True,
):
    pass


@description("390nH")
class IND_390N_1812(
    TwoPin,
    value="390nH",
    footprint="Inductor_SMD:L_1812_4532Metric",
    lcsc="C52259873",
    pass_power=True,
):
    pass


@description("2k 1%")
class RES_2K_0402(
    TwoPin, value="2k 1%", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C4109"
):
    pass


@description("2.7k 1%")
class RES_2K7_0402(
    TwoPin, value="2.7k 1%", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C25885"
):
    pass


@description("47k")
class RES_47K_0402(
    TwoPin, value="47k", footprint="Resistor_SMD:R_0402_1005Metric", lcsc="C25792"
):
    pass


@description("5.5-30pF trimmer")
class CAP_TRIM_5_30P_JZ300(
    TwoPin,
    value="5.5-30pF trimmer",
    footprint="Capacitor_SMD:C_Trimmer_Voltronics_JZ",
    lcsc="C3273397",
    spice_value="18p",
):
    pass
