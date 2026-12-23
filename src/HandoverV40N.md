# HANDOVER: 20m/40m Digital Transceiver

## Revision 40N — Standalone Engineering Handover

---

## §0 READ THIS FIRST

### 0.1 What is this document?

This is the complete handover package for a small, self-contained digital-mode radio transceiver. It is written for an engineer who has **never seen this project before** and needs to be able to build, test, and maintain it.

Every technical term is defined the first time it appears. Every design decision has a stated reason. Every component has a stated purpose. Nothing is abbreviated. Nothing is "see previous revision."

### 0.2 What does the device do?

The device is a **software-defined radio (SDR)** for the HF amateur bands. "HF" here means 7–30 MHz — the shortwave frequencies used by amateur radio operators for long-distance ("skywave") communication. "SDR" means that most of the signal processing happens in software on a microcontroller rather than in analog hardware.

It is a **monoband** device in any one build: JLCPCB PCBA populates the complete **20 m (`14.175 MHz`) base build** out of the box, and the user only solders the **40 m (`7.10 MHz`) add-on passives** onto the parallel/series expansion pads (§9.2) if building for 40 m.

It transmits and receives **digital modes** — machine-to-machine communication protocols used by amateur operators, such as FT8 (weak-signal data, 50 Hz bandwidth), WSPR (beacon/propagation mapping, 6 Hz bandwidth), and many others. It also does SSB voice and CW (Morse code).

It is powered entirely from a **USB-C port** at 5 V, drawing less than 500 mA in all modes. It has no battery. It is intended for portable, emergency, and field use.

### 0.3 What are the two build variants?

| Variant | What it is | Who builds it | Why |
| :--- | :--- | :--- | :--- |
| **V1** | A hand-built prototype on breadboard and copper-clad, using chip carriers and sockets | The designer, first | Proves the schematic and topology work before committing to a PCB |
| **V4** | A production PCB, 4-layer, machine-assembled by JLCPCB as a ready-to-run **20 m base build** (user only solders 40 m add-on passives per §9.2 and THT headers) | Anyone | The actual product |

V1 and V4 share the **same schematic, same electrical BOM (bill of materials), and same component values**. They differ only in physical construction: V1 uses adapters and hand-soldering; V4 uses a real PCB and machine assembly.

**The shared artifacts are the schematic, the electrical BOM, and the component values.** V1 is not a physical copy of the V4 board.

**As of Rev 40M, both V1 and V4 use the same USB-C 16-pin connector (`J_USB1`).** The micro-B THT and 2-pin power options that existed in earlier revisions are removed. Micro-B is obsolete in 2026; the 2-pin option was a bench-only simplification that bought nothing. V1 validating the same USB front end as V4 is more valuable.

### 0.4 How to use this document

Read in order. §1–§2 tell you what is and is not in scope. §3–§5 describe the physical and logical partition of the design. §6 is the component-by-component rationale — read this if you need to understand *why* a part was chosen. §7 is power. §8 is the BOM. §9 is the RF math. §10–§11 are protection and manufacturing. §12–§16 are reference tables. §17 is derivations. §18–§19 are layout. §20–§21 are verification status. §22–§24 are scope and blockers. §25–§27 are bring-up and test. §28 is a glossary. §29 is the netlist.

If you are building the board: read §3, §8, §11, §19, §25–§27.
If you are debugging it: read §5, §10, §17, §25, §29.
If you are reviewing the design: read §2, §6, §20–§21.

### 0.5 Revision history

| Rev | Change |
| :--- | :--- |
| 40L | Prior handover |
| **40M** | V1 `J_USB` = USB-C 16-pin (micro-B and 2-pin removed). U_BUCK_ENV envelope feedback network added (R_fb_top, R_fb_bot, R_env). Netlist canonicalized (every pin exactly once, no aliases in GND). J_OLED pins fixed to `J_OLED.1`/`J_OLED.2`. U_USB_MUX.SEL strapped to BOOT0 through 1 kΩ. U_EFUSE ILIM/UVLO/dVdt configured, FLT/ILM DNP. Audio RC parts (R_AUD1/R_AUD2/C_AUD_P1/C_AUD_P2) added to BOM. Universal-cell designators aligned with netlist (CS1/LS1/CP1). §9.2 and §9.3 regenerated from `LPFUnified.pdf` (Real Opt, authoritative). §3.2 (3V1→RAIL), §6.3 (quarter-cycle timing), Note 11 (PB5=CW_DIT), §24 (BLE resolved) corrected. U_GATE_DRV, J_TRRS, R_SHUNT LCSC frozen. **Open:** USB/BLE/header sharing USART1 unresolved (§14.3). |
| **40N** | Reconciled RF, Class-E PA, TX LPF, and RX anti-alias values against `Unified.py` (`T1_A` joint MILP at `R_opt = 7.83 Ω`, `DBL_LC` conservative `2.8 nH` LPF, `Opt. single (any)` anti-alias filter, `4.4 nF` 40m Tayloe caps, and symmetric `~25 pF` off-state T/R MOSFET capacitance; resolved §14.4 USART1 contention with `R_BLE_UART1 = 1k` + `D_uart` BAT54). |

---

## §1 SCOPE

### 1.1 In scope

**Frequency coverage.**
- 7–30 MHz, monoband. Supported bands: 40 m (7 MHz), 30 m (10 MHz), 20 m (14 MHz), 17 m (18 MHz), 15 m (21 MHz), 12 m (24 MHz), 10 m (28 MHz).
- 80 m (3.5 MHz) and 160 m (1.8 MHz) are **excluded**. Reason: the PLL (phase-locked loop — the frequency synthesizer chip) has a minimum quadrature output of 4.6875 MHz, and a direct-conversion receiver needs the LO at the signal frequency. 3.5 MHz is below the floor.

**Modes.**
- SSB voice (single sideband — the standard voice mode on HF).
- CW (Morse code).
- Digital modes: FT8, FT4, WSPR-2, JT65, JT9, JT4, FST4, FST4W-120/-300, Olivia, THOR, MFSK, Q65, JS8, FreeDV, Codec2 voice, ARDOP, and others.
- Modes are grouped into "tiers" by computational cost (§13). Tiers 1–4 run on the MCU. Tier 5 modes run on a host computer connected over USB or Bluetooth.
- **Out of scope:** WSPR-15, FST4W-900, FST4W-1800. These have sub-Hz bandwidth (0.25 Hz, 0.16 Hz) and require a TCXO (temperature-compensated crystal oscillator, 0.1 ppm stability). The plain 25 MHz crystal in this design provides ±20–50 ppm, which is not enough.

**Hardware.**
- USB-C power only, 5 V VBUS, ≤500 mA.
- Direct-conversion receiver with a Tayloe detector (a specific quadrature sampling mixer topology — see §5.6).
- Class-E PA (a high-efficiency switching amplifier class — see §5.1, §6.4).
- EPC2037 GaN (gallium nitride) transistor as the PA device.
- STM32U375 microcontroller (Cortex-M33 core with FPU and DSP instructions, 512 KB flash, 256 KB SRAM).
- MS5351M PLL (fractional-N clock generator, I²C-controlled).
- OLED display (I²C2), rotary encoder with pushbutton, two menu buttons.
- TRRS headset jack (CUI SJ-43516-SMT-TR) for audio and microphone.
- MEMS PDM microphone (onboard).
- Emergency CW: two onboard tactile buttons plus a 3.5 mm key jack (a bent paperclip works as a straight key).
- Three permanently available programming paths: SWD (Serial Wire Debug), UART bootloader, USB DFU (Device Firmware Update).

**Out of scope.**
- Battery operation.
- USB PD (Power Delivery) negotiation.
- On-device waterfall display (deferred; the SPI/I2C bandwidth is there but the display module is not part of this revision).
- SWR coupler (Standing Wave Ratio measurement — deferred; no pads on this board).
- Forward power tap, PA temperature sensor, VBUS/3.1 V ADC sense — all rejected as unnecessary.
- Metal shield cans — at HF wavelengths (10–40 m), a shield can is physically useless; the L2 ground plane is the shield.
- DMR, D-STAR, YSF, P25 (not HF modes), VARA HF (proprietary).

---

## §2 CONSTRAINTS

These are the hard rules the design must satisfy. Each has a stated reason. If you change the design, you must either satisfy the constraint or explicitly override it with justification.

| # | Constraint | Why |
| :--- | :--- | :--- |
| 1 | 7–30 MHz. 40 m lower limit. | PLL quadrature floor 4.6875 MHz. 80 m excluded. |
| 2 | PA output ~1.00 W (20 m) / ~1.10 W (40 m) (`T1_A` ODE-consistent). | Drain input 1.14–1.25 W (`T1_A`); envelope buck ~77% efficiency. "ODE" = ordinary differential equation — the Class-E operating point was solved numerically, not just from the closed-form Sokal equations. |
| 3 | PA DC input ≤ 1.25 W at drain; ≤ 1.65 W at VBUS. | Tank optimum load R_opt = 7.83 Ω (`T1_A` joint MILP). |
| 4 | 5 V PA drain; 3.1 V logic. | SY8088AAC (`C79313`) 1.5 MHz synchronous buck converter. |
| 5 | USB-C VBUS only. No battery. | Scope. |
| 6 | No USB PD, no firmware current cap. | TX ≤ 368 mA (`T1_A` 1.14–1.25 W drain). Fits the 500 mA USB-C default. |
| 7 | No level shifters (except one TTL-input buffer). | Single 3.1 V logic domain. The 74AHCT1G125 has TTL-compatible inputs so it accepts 3.1 V in and drives 5 V out. |
| 8 | 8-bit audio, 8 kHz output. | DSP loop budget. Higher rates via software decimation. |
| 9 | Direct conversion, no IF. Tayloe detector. | Architecture. |
| 10 | Class-E PA. | Efficiency at 5 V. |
| 11 | MS5351M PLL, external 25 MHz crystal. | I²C phase modulation, 3 outputs. |
| 12 | No DAC. No audio codec. | PWM audio, PWM envelope. |
| 13 | Half-duplex T/R. | Single antenna. |
| 14 | 125 µs sample period (8 kHz nominal). | DSP loop. |
| 15 | Comms stacks cannot jitter the DSP loop. | DMA + pipelining. |
| 16 | Command parsing on the DSP core. | Single MCU. |
| 17 | No TVS on the PA drain. | EPC2037 100 V rating covers the open-circuit case; comparator covers the short-circuit case. |
| 18 | No PE4259 T/R switch. | Wrong tool at 7.83 Ω, 0.45 A, HF. |
| 19 | No CP2102N USB bridge. | CH9143 carries USB. |
| 20 | No AOZ1380, no CC monitor, no firmware TX cap. | Design fits USB-C default by construction. |
| 21 | T/R switch uses 4× IRLML6344 MOSFETs. | 7.83 Ω node, 0.45 A, zero DC current. |
| 22 | No software questions in the hardware document. | Scope. |
| 23 | V1/V4 share schematic and core BOM, not physical layout. | V1 is breadboard. |
| 24 | V1: no IC pitch <1.27 mm on assembly surface. | Hand assembly. |
| 25 | V1 uses the same PA as V4 (EPC2037). | Validation requires same silicon. |
| 26 | V4 band passives: 1812 inductors, 0805/1206 NP0/C0G caps, hot-air assembly. | Placement accuracy. |
| 27 | Tayloe capacitors: 2.2 nF (20 m) / 4.4 nF (2× 2.2 nF, 40 m), C0G ±1%. | Sets R_in ≈ 7.83 Ω. C0G = temperature-stable ceramic dielectric. |
| 28 | Anti-alias filter uses OPA2320. | 5.5 nV/√Hz input noise. |
| 29 | Anti-alias rejection ≥66.5 dB over 188–196 kHz. | Derived from ADC SNR + decimation gain + 10 dB margin. |
| 30 | Shared LPF between TX and RX at the 7.83 Ω node. | One filter, one T/R switch. |
| 31 | Universal cell chain (5 cells: JA2GQP / 4Element) for the LPF. | JA2GQP / 4Element optionality (disqualifying LMATCH for inferior S11, insertion loss, and FCC margin enabled shrinking the universal chain from 7 cells to 5). |
| 32 | 5 V gate drive via 74AHCT1G125. | EPC2037 requires 5 V Vgs for low R_ds(on). |
| 33 | Hardware T/R interlock (74LVC1G04 + 100 kΩ pull-down). | Fail-safe on MCU reset. |
| 34 | Extensive bypass capacitors at every IC. | USB-C power quality. |
| 35 | Antenna ESD protection (SMAJ15A at J_ANT). | Protects the T/R switch. |
| 36 | DC block at antenna port (10 nF C0G). | Protects against DC path from antenna or ground-referenced structures. |
| 37 | Mounting holes (4× M3). | Mechanical. |
| 38 | Board outline sized to 85.6×54.0 mm (ID-1 EC-card) on DIN A7 sheet. | Layout room for 189 parts + 1812 inductors. |
| 39 | WSPR-15 / FST4W-900/-1800 out of scope. | Crystal tolerance. |
| 40 | No new hardware without approval. | — |
| 41 | Coupler deferred; no pads. | See §22.5. |
| 42 | TRRS: CUI SJ-43516-SMT-TR. | 4-conductor, SMD + THT pegs. |
| 43 | Component values: notebook authoritative. | See §8.3/§9.2. |
| 44 | Regulatory target: FCC −43 dBc at 2f0/3f0. | Stricter than BNetzA at the binding harmonics. |
| 45 | Layout partition: L1 = HF/analog, L4 = digital/power. | Physical separation of RF and switching noise. |
| 46 | Two bucks: U_BUCK_3V1 (SY8088AAC, fixed 3.1 V) and U_BUCK_ENV (TLV62569, dynamic 0–4.85 V). Both on L4. | Isolation of logic from PA envelope. |
| 47 | RX phase coherence: RX supports constant-envelope (PM) demodulation. | Ensures intelligibility even without EER. |
| 48 | OLED on I2C2, not SPI. | Avoids SPI clock harmonics in-band; I2C2 stays entirely on L4. |
| 49 | Encoder + 2 buttons on dedicated GPIOs. | UI control. |
| 50 | Three programming paths: SWD, UART bootloader, USB DFU. | Guarantees recovery from any laptop. |
| 51 | Mandatory access points: J_USB (USB), J_SWD (SWD), J_UART (UART), TP_BOOT0 (BOOT0), one of {J7, J_OLED} for OLED, J_KEY (CW key). Never remove or cover. | Prevents bricking the device. |
| 52 | MEMS mic retained. U_MIC uses PB3/PB4 (ADF1). Encoder on PC13/PC14/PC15 (software EXTI). | Preserves onboard mic. |
| 53 | Standalone CW: onboard tactile buttons + 3.5 mm key jack (J_KEY) on PB5/PA15. Constant-envelope FSK keying. | No laptop or paddle required. |
| 54 | MCU package: standard UFQFPN48 (not SMPS variant). PB11 is not bonded out. | Verified against datasheet. |
| 55 | V1 `J_USB` = USB-C 16-pin, same part as V4. | Micro-B and 2-pin power removed. V1 validates the same USB front end as V4. |
| 56 | U_BUCK_ENV envelope feedback: VPA→FB divider + PWM injection. | TLV62569 requires an external divider to regulate. Values in §17.9. |
| 57 | U_USB_MUX.SEL strapped to BOOT0 through 1 kΩ series. | Forces USB mux to MCU during DFU strap, regardless of PB12 firmware state. |

---

## §3 PARTITION

### 3.1 The four-layer PCB stackup

The V4 board is a **4-layer PCB**. This is a deliberate choice: a 2-layer board cannot provide an unbroken ground plane under the RF section, and RF performance and EMI (electromagnetic interference) both depend on a continuous ground reference.

| Layer | What lives there | Why |
| :--- | :--- | :--- |
| **L1 (top)** | Entire analog/RF domain: antenna connector, ESD protection, DC block, universal LPF cells, T/R MOSFETs, EPC2037 PA, Class-E tank, RX BPF, Tayloe mixer (U_TAYLOE1), anti-alias filter (U_AA_OPAMP1), PLL (U_PLL1), crystal (X_PLL1), gate driver (U_GATE_DRV1), interlock (U_TR_INV1), OCP comparator (U_OCP_CMP1). | All high-frequency signals stay on one layer, minimizing via parasitics and keeping RF away from digital noise. |
| **L2 (inner 1)** | Solid ground plane. Unbroken. | This is the physical shield. An unbroken ground plane under the RF section is what makes the RF work. It also isolates L1 from L4. |
| **L3 (inner 2)** | 3.1 V power plane (RAIL). Feeds MCU, PLL, Tayloe, op-amps, and logic. | A dedicated power plane reduces IR drop and provides a low-impedance return path. |
| **L4 (bottom)** | Digital and power: MCU (U_MCU1), BLE module (U_BLE1), envelope buck (U_BUCK_ENV1), logic buck (U_BUCK_3V1), audio op-amp (U_AUD_AMP1), MEMS mic (U_MIC1), TRRS jack (J_TRRS1), key jack (J_KEY1), CW buttons, OLED/UI connectors (J_OLED1, J_UI1). | All switching noise, digital edges, and USB traffic stay on the opposite side of the ground plane from the RF. |

### 3.2 Seam crossings

A "seam crossing" is a signal that must travel from L4 (digital) through L2 (ground) to L1 (analog). Every seam crossing is a potential EMI leak, so the design minimizes them. Only these signals cross:

- `I2C_SCL`, `I2C_SDA` — MCU to PLL. Low-speed (800 kHz), and the PLL is on L1.
- `VPA` — envelope buck output to PA drain. This is the modulated supply voltage; it is heavily filtered.
- `GPIO_TR` — MCU to interlock inverter. A single DC control line.
- `I_ADC`, `Q_ADC` — anti-alias filter output to MCU ADC pins. Audio-rate signals, heavily filtered.
- `OCP_OUT` — overcurrent comparator to MCU. A single logic line.
- `DRAIN_DET` — drain voltage divider to MCU. A DC measurement.
- `RAIL` — the logic buck output, post-inductor. This is the distributed 3.1 V rail. It crosses L4→L1 to feed the PLL (U_PLL1), Tayloe (U_TAYLOE1), interlock (U_TR_INV1), anti-alias (U_AA_OPAMP1), and comparator (U_OCP_CMP1). It is a filtered DC rail, not a switching node.

**High-speed clocks (`CLK0`, `CLK1`, `CLK2`) never leave L1.** This is critical: the 14 MHz (or 7 MHz) clock is the most aggressive RF signal in the design, and keeping it on the same layer as the mixer it drives eliminates a whole class of coupling problems.

### 3.3 The universal cell chain

The **shared low-pass filter (LPF)** between the PA and the antenna is implemented as a **5-cell universal chain**. "Universal" means each cell has three positions:

- A **shunt position** (`CSn`): a capacitor to ground.
- A **series position** (`LSn`): an inductor between cell nodes, with an optional **parallel notch capacitor** (`CPn`) across it.
- The **parallel notch capacitor** allows the cell to act as a notch filter at a specific harmonic (2f0 or 3f0).

Cell boundaries: `N_LPF` (input) → Cell 1 → `UNIV_N1` → Cell 2 → `UNIV_N2` → ... → Cell 5 → `LPF_OUT`.

The point of the universal chain is that **two LPF topologies (`JA2GQP` and `4Element`; `LMATCH` deselected) can be populated on the same PCB**, and the user chooses which by which components they solder:

| Cell | JA2GQP (Default) | 4Element (1-Reel Alt) |
| :--- | :--- | :--- |
| 1 | C1 (shunt) | C1 (shunt) |
| 2 | L2‖C2 | L2‖C2 |
| 3 | C3 (shunt) | C3 (shunt) |
| 4 | L4‖C4 | empty |
| 5 | C5 (shunt) | empty |

**Population rules (`unified_cell`):**
- An empty **series** position gets a **0 Ω jumper** across the `LS` pads (so the signal passes through).
- An empty **shunt** or **parallel** position gets **no component** (open pads).
- For **JA2GQP**, `C_LPF_P2` and `C_LPF_P4` are populated with notch caps; others open.
- For **4Element**, only `C_LPF_P2` is populated.

The two retained topologies (`JA2GQP` and `4Element`) trade off inductor reel count against harmonic rejection and S11 match. See §9.3 for the quantitative comparison. **JA2GQP is the default** because it gives the best FCC margin at both 20 m and 40 m.

---

## §4 V1 VALIDATION TARGET

### 4.1 What V1 is

V1 is a **hand-built prototype**. It is not a product; it is a validation target. Its purpose is to prove that the schematic, the topology, and the component values work before committing to a PCB.

| Property | Value |
| :--- | :--- |
| Role | Validation target |
| Parts | Same as V4, including EPC2037, IRLML6344, OPA2320 |
| PA | EPC2037 reflowed onto a BGA-4→DIP-4 carrier, inserted into a DIP-4 socket |
| Values | Same L/C/R as V4 |
| Topology | Same |
| Packaging | Fine-pitch on DIP adapters or sockets |
| Passives | 0805/1206 SMD; THT for RF |
| Main board | Breadboard or perfboard |
| RF | Copper-clad subsection |
| SMD assembly | Hot-air rework station (preheat 100–150 °C, nozzle 350–380 °C, 20–40% airflow). Iron for THT only. No microscope. |

### 4.2 What V1 proves

Each row is a design assumption that V1 is intended to verify. If V1 fails a row, the corresponding assumption in V4 is suspect.

| Target | Part | What V1 proves |
| :--- | :--- | :--- |
| MCU | STM32U375 | Dual ADC I/Q, FPU, DSP, cycle budget |
| PLL | MS5351M | 800 kbit/s I²C, 8 kHz update, 90° quadrature |
| Tayloe | 74CBTLV3253 | 3.1 V operation, 5 Ω Ron, image rejection, R_in = 7.83 Ω |
| Shared LPF | Universal cell chain | 8.22 ↔ 50 Ω transformation, harmonic rejection |
| RX BPF | 7.83 Ω design | Passband, match to Tayloe |
| T/R switch | 4× IRLML6344 + 74LVC1G04 | Insertion loss, isolation, fail-safe on MCU reset |
| Gate driver | 74AHCT1G125 | 3.1 V → 5 V level shift, gate edge rate |
| Protection | TLV3201 + shunt + Q_KILL1 | OCP response <100 ns |
| Envelope mod | TLV62569 + 2.2 µH + R_FB_TOP1/R_FB_BOT1/R_ENV1 | Envelope bandwidth, 4.85 V output, inverted PWM tracking |
| Logic buck | SY8088AAC | 3.1 V rail, ~90% efficiency |
| Audio | TS922 | 80 mA into 32 Ω |
| Anti-alias | OPA2320 | Sallen-Key response, phase linearity, noise floor |
| PA | EPC2037 on carrier | Class-E RF performance, efficiency, open-circuit margin |
| TRRS | CUI SJ-43516 | Speaker/headphone switching, mic bias |
| **USB-C** | **Same 16-pin as V4** | **CC resistors, USB mux, DFU path, eFuse protection** |

### 4.3 Packaging divergence (V4 vs V1)

This table tells you which parts are physically different between the two variants. The **electrical function is identical**; only the package changes.

| Function | V4 | V1 | Penalty |
| :--- | :--- | :--- | :--- |
| U_MCU1 STM32U375 | UFQFPN48 | Pre-soldered UFQFPN48→DIP-48 or QFN socket | +1–2 nH/pin |
| U_PLL1 MS5351M | MSOP-10 | Pre-soldered MSOP-10→DIP-10 | I²C traces ≤20 mm |
| U_BLE1 BLE2U-C-ANT | Module | Same module | None |
| U_TAYLOE1 74CBTLV3253 | TSSOP-16 | SN74CBTLV3253D, SOIC-16 | None |
| U_PA1 PA | EPC2037 BGA-4 | EPC2037 on BGA-4→DIP-4 carrier | +2–5 nH carrier leads |
| Q_TX1..Q_RX2 | IRLML6344 SOT-23 | SOT-23→DIP adapters or dead-bug | +1–2 nH |
| U_BUCK_ENV1 TLV62569 | SOT-23-5 | Pre-soldered SOT-23-5→DIP-6 | +2–3 nH |
| U_BUCK_3V1 SY8088AAC | SOT-23-5 | Pre-soldered SOT-23-5→DIP-6 | +2–3 nH |
| U_AUD_AMP1 TS922 | SOIC-8 | TS922IN, DIP-8 | None |
| U_OCP_CMP1 TLV3201 | SOT-23-5 | Pre-soldered SOT-23-5→DIP-6 | +10–30 ns |
| U_MIC1 MEMS mic | LGA-5 | Pre-soldered LGA-5→DIP or socket | None |
| U_EFUSE1 TPS259535 | WSON-8 | WSON-8→DIP-8 adapter | None |
| U_TR_INV1 74LVC1G04 | SC-70-5 | Pre-soldered SC-70-5→DIP-6 | Negligible (slow logic) |
| U_AA_OPAMP1 OPA2320 | SOIC-8 | SOIC-8→DIP-8 adapter | +2 nH/pin |
| U_GATE_DRV1 74AHCT1G125 | SC-70-5 | Pre-soldered SC-70-5→DIP-6 | Negligible (slow logic) |
| X_PLL1 25 MHz | SMD 3.2×2.5 | THT HC-49 | Larger |
| **J_USB1 USB** | **USB-C 16-pin** | **USB-C 16-pin (same part)** | **None** |
| J_TRRS1 TRRS | CUI SJ-43516-SMT-TR | Same part | None |
| J_ANT1 Antenna | U.FL | SMA THT | Larger, 50 Ω |
| D_ANT1 | SMAJ15A SMA SMD | SMAJ15A SMA THT | Same part |
| C_DC1 | 10 nF C0G 1206 | 10 nF C0G THT | Same value |
| Passives | 0402/0603 | 0805/1206 or THT | Same values |
| Universal cells | 1812/2220 SMD | T37 toroids, THT NP0, THT trimmers | Same values |

### 4.4 Performance delta (V4 vs V1)

These are the expected differences in measured performance between the two variants. If V1 measures outside these ranges, the design assumption is wrong, not the build.

| Parameter | V4 | V1 | Delta | Cause |
| :--- | :--- | :--- | :--- | :--- |
| PA output | 1.00 W (20m) / 1.10 W (40m) | 0.94–1.05 W | ≤6% | Carrier lead inductance |
| PA efficiency | ~80–82% system | 78–81% | 1–2 pts | Carrier lead inductance |
| I²C rate | 800 kbit/s | 800 kbit/s | 0 | Short adapter traces |
| PLL update | 8 kHz | 8 kHz | 0 | Same |
| Image rejection | ~50 dB | 45–50 dB | 0–5 dB | Adapter parasitics + cap tolerance |
| OCP response | 40 ns | 40–70 ns | 1.5–2× | Adapter adds 10–30 ns |
| RX current | ~35 mA @ 5 V | ~40 mA | +5 mA | Adapter quiescent |

### 4.5 Adapters and sockets

If you are building V1, this is the list of adapters and sockets you need. Every part number is verified.

| V1 Ref | Package | Carrier | Verified part |
| :--- | :--- | :--- | :--- |
| U_MCU1 | UFQFPN-48 | UFQFPN-48→DIP-48 adapter | Chip Quik PA0094 or DigiKey IPC0136 |
| U_PLL1 | MSOP-10 | MSOP-10→DIP-10 adapter | Chip Quik PA0007 or Aries LCQT-MSOP10 |
| U_TAYLOE1 | — | None | SN74CBTLV3253D (SOIC-16), direct hand-solder |
| U_PA1 | BGA-4 | BGA-4→DIP-4 carrier, pre-soldered | Proto Advantage PA-BGA4-DIP or custom PCB |
| Q_TX1..Q_RX2 | SOT-23 | SOT-23→DIP adapter (if needed) or dead-bug | Verify IRLML6344 pinout |
| U_BUCK_ENV1 | SOT-23-5 | SOT-23-5→DIP-6 adapter | Chip Quik PA0085 |
| U_BUCK_3V1 | SOT-23-5 | SOT-23-5→DIP-6 adapter | Chip Quik PA0085 |
| U_AUD_AMP1 | — | None | TS922IN (DIP-8), direct hand-solder |
| U_OCP_CMP1 | SOT-23-5 | SOT-23-5→DIP-6 adapter | Chip Quik PA0085 |
| U_MIC1 | LGA-5 | Custom carrier or LGA socket | Datasheet land pattern |
| U_EFUSE1 | WSON-8 | WSON-8→DIP-8 adapter | Schmartboard 204-0021-01 |
| U_TR_INV1 | SC-70-5 | SC-70-5→DIP-6 adapter | Chip Quik PA0087 |
| U_AA_OPAMP1 | SOIC-8 | SOIC-8→DIP-8 adapter | Chip Quik PA0006 |
| U_GATE_DRV1 | SC-70-5 | SC-70-5→DIP-6 adapter | Chip Quik PA0087 |
| **J_USB1 (USB-C)** | **USB-C 16-pin** | **USB-C breakout board, or hot-air 16-pin SMD hand-solder** | **Same connector as V4; hand-solder is feasible with hot-air** |

### 4.6 What V1 does NOT validate

This is important: V1 is a prototype, not a production-equivalent build. These are the things it cannot tell you.

| Item | Why |
| :--- | :--- |
| Production BOM match | Adapters are not production parts |
| PCB layout parasitics | Copper-clad is not a production PCB |
| EMC compliance | Breadboard is not compliant |
| Thermal at 1.00 W (20m) / 1.10 W (40m) continuous | Adapter thermal ≠ production PCB |
| Carrier lead inductance effect | ~2–5 nH adds to V1 PA, absent from V4 |
| Inductor Q (T37 vs 1812/2220 SMD) | T37 Q≈100+, SMD Q≈50–70 |

---

## §5 ARCHITECTURE

This section describes how the radio works, in the order the signal travels.

### 5.1 TX chain (transmit)

```
A[n] → PWM → R_penv1/C_penv1 → R_env1 → U_BUCK_ENV1 FB → U_BUCK_ENV1 SW → L_ENV1 → VPA → L_choke1 → U_PA1.D
φ[n] → f_cmd → I²C → MS5351M CLK2 → U_GATE_DRV1 → R_g_pa1 → U_PA1.G
```

**What each term means:**
- `A[n]` — the **amplitude** of the signal at sample n. The DSP produces a stream of amplitude values.
- `φ[n]` — the **phase** of the signal at sample n. Together with A[n], this fully describes the transmitted signal (polar modulation).
- `PWM` — pulse-width modulation. The MCU encodes A[n] as a PWM duty cycle. **Inverted: 100% duty = silence, 0% duty = peak envelope** (see §17.9).
- `R_PENV1/C_PENV1` — an RC low-pass filter that turns the PWM into an analog envelope voltage (1.6 kHz corner).
- `R_ENV1` — injection resistor from the filtered envelope node into the U_BUCK_ENV1 FB node (64.9 kΩ).
- `U_BUCK_ENV1` — the TLV62569 buck converter. Its feedback (FB) pin is driven by the envelope injection, so its output `VPA` follows the envelope.
- `L_ENV1` — the buck inductor.
- `VPA` — the modulated PA drain supply, 0–4.85 V.
- `L_CHOKE1` — an RF choke that isolates the PA drain from the supply at RF frequencies.
- `U_PA1.D` — the PA drain (the EPC2037 GaN transistor).
- `f_cmd` — the commanded frequency, derived from the phase derivative.
- `I²C` — the bus to the MS5351M.
- `CLK2` — the PLL output used for PA gate drive (it is phase-modulated).
- `U_GATE_DRV1` — the 74AHCT1G125 buffer, which shifts 3.1 V logic to 5 V gate drive.
- `R_G_PA1` — the 10 Ω series gate resistor.
- `U_PA1.G` — the PA gate.

**In plain English:** the DSP produces an amplitude stream and a phase stream. The amplitude stream modulates the PA supply voltage (envelope tracking). The phase stream modulates the PA drive frequency (phase modulation). Together they produce a full polar-modulated RF signal at the antenna.

**Envelope feedback network (Rev 40M).** The TLV62569 is an adjustable buck. It requires an external resistor divider from VOUT to FB to set the regulation point. In the 40L netlist, this divider was missing. Rev 40M adds:
- `R_FB_TOP1 = 100 kΩ` (VPA to FB)
- `R_FB_BOT1 = 18.2 kΩ 1%` (FB to GND)
- `R_ENV1 = 64.9 kΩ 1%` (filtered PWM node to FB)
- `R_PENV1 = 1 kΩ`, `C_PENV1 = 100 nF` (PWM filter, ~1.6 kHz corner)

The 0.6 V FB regulation point and inverted-PWM convention give VPA ≈ 0.05 V at silence (100% duty) and VPA ≈ 4.82 V at peak envelope (0% duty). Derivation in §17.9.

### 5.2 RX chain (receive)

```
Antenna → D_ant1 → C_dc1 → universal cells (reverse) → N_LPF
N_LPF → Q_RX1 → Q_RX2 → RX BPF → Tayloe → anti-alias → ADC → MCU → DSP → host
```

**What each term means:**
- `D_ANT1` — antenna ESD protection (SMAJ15A TVS diode).
- `C_DC1` — 10 nF C0G DC block.
- `universal cells (reverse)` — the same LPF used in TX, now passing the received signal from the antenna back toward the receiver.
- `N_LPF` — the LPF input node (7.83 Ω side).
- `Q_RX1`, `Q_RX2` — the RX side of the T/R switch.
- `RX BPF` — a separate band-pass filter at 7.83 Ω, C-L-C T-network.
- `Tayloe` — the quadrature sampling detector (a switched-capacitor mixer).
- `anti-alias` — the OPA2320 active filter that removes aliases before the ADC.
- `ADC` — the STM32U375's dual 12-bit ADC, sampling I and Q simultaneously.
- `MCU` — the STM32U375.
- `DSP` — digital signal processing on the MCU.
- `host` — an optional external computer connected via USB or BLE.

### 5.3 T/R switch

The T/R switch connects the antenna to either the PA (transmit) or the RX chain (receive). It uses **four IRLML6344 N-channel MOSFETs** arranged as two series pairs.

**TX mode (GPIO_TR HIGH):**
```
U_PA1.D → C_blk1 → L_match1 → L_match2 → C_match1 → N_TANK_OUT → Q_TX1 → Q_TX2 → N_LPF → LPF → Antenna
```
The `Q_TX` pair is ON, connecting the Class-E tank output (`N_TANK_OUT`) to the LPF input (`N_LPF`). The `Q_RX` pair is OFF, isolating the receiver.

**RX mode (GPIO_TR LOW):**
```
Antenna → LPF → N_LPF → Q_RX1 → Q_RX2 → RX BPF → Tayloe
```
The `Q_RX` pair is ON, connecting the LPF input to the RX BPF. The `Q_TX` pair is OFF, isolating the PA tank.

**Why Q_TX sits between the tank and the LPF:** the Class-E tank output (`N_TANK_OUT`) is a high-impedance node (7.83 Ω characteristic, but the tank itself is a resonant network). The Q_TX pair switches this node to the LPF. If Q_TX were placed between the PA drain (`U_PA1.D`) and `N_LPF`, it would short the tank during RX, destroying the Class-E operation. This was a correction made during design review; the original topology (Rev 40a) had this bug.

**Symmetric off-state capacitance (no TX/RX retuning):** In both TX (`Q_RX` OFF) and RX (`Q_TX` OFF), the blocking back-to-back IRLML6344 pair presents an identical `~25 pF` (`C_oss / 2`) shunt capacitance at `N_LPF`. Because both modes see the same load capacitance, the `5–30 pF` trimmer at `C_LPF_S1` is adjusted **once** at bring-up.

**Control (fail-safe):**
```
GPIO_TR ──┬── R_g_tx1 (100 Ω) ‖ D_g_tx1 (BAT54) ── Q_TX1.G, Q_TX2.G
          ├── R_pd_tr1 (100 kΩ) → GND
          └── U_TR_INV1.IN (74LVC1G04) → R_g_rx1 (100 Ω) ‖ D_g_rx1 (BAT54) → Q_RX1.G, Q_RX2.G
```

**What each term means:**
- `GPIO_TR` — the MCU pin that controls TX/RX.
- `R_G_TX1`, `R_G_RX1` — 100 Ω series turn-on resistors with parallel `D_G_TX1`, `D_G_RX1` (`BAT54`) fast turn-off Schottky diodes, which damp ringing.
- `R_PD_TR1` — a 100 kΩ pull-down. If the MCU resets or the pin floats, the pull-down forces `GPIO_TR` low, which forces the radio into RX (safe) mode.
- `U_TR_INV1` — a 74LVC1G04 inverter. It produces the complement of `GPIO_TR`, so the TX pair and RX pair are never both ON.

| GPIO_TR | Q_TX pair | Q_RX pair | State |
| :--- | :--- | :--- | :--- |
| HIGH | ON | OFF | Transmit |
| LOW | OFF | ON | Receive |
| Float | OFF | ON | Receive (safe) |

### 5.4 Shared LPF (universal cell chain)

See §3.3. In short: a 5-cell configurable filter that transforms the PA's 7.83 Ω output to the 50 Ω antenna impedance and rejects harmonics. Two topologies (`JA2GQP` and `4Element`; `LMATCH` deselected) can be populated on the same PCB.

### 5.5 RX BPF

A separate **band-pass filter** at 7.83 Ω on the receive path, using a **C-L-C T-network**: series capacitor → shunt inductor → series capacitor. Its input and output are both 7.83 Ω, matching the T/R switch and the Tayloe mixer.

### 5.6 Tayloe mixer

The **Tayloe detector** (also called a quadrature sampling detector, QSD) is the heart of the direct-conversion receiver. It works by sampling the RF signal on four phases of a 4× LO clock, producing differential I and Q outputs.

**How it works:**
- The MS5351M PLL produces `CLK0` and `CLK1`, 90° apart.
- These drive the S0/S1 select pins of a 74CBTLV3253 dual 4:1 mux.
- The mux connects the RF input to one of four sampling capacitors in sequence: 0°, 90°, 180°, 270°.
- Each capacitor integrates the RF signal over one quarter-cycle, producing a baseband sample.
- The four samples form differential I and Q.

**Sampling capacitors:** `C_TAY_I1`, `C_TAY_I2`, `C_TAY_Q1`, `C_TAY_Q2`. 2.2 nF (20 m) or 4.4 nF (2× 2.2 nF, 40 m), C0G ±1%, same reel for all four. These values set the input impedance: R_in = 1/(4 f_LO C). At 14 MHz with 2.2 nF, R_in = 8.12 Ω; at 7.10 MHz with 4.4 nF, R_in = 8.00 Ω. Both are within tolerance of the 7.83 Ω target.

**Contrast with QCX/uSDX (470 nF) and SoftRock RX (47–100 nF):** QRP Labs QCX and uSDX/uSDR use `470 nF` integrating capacitors (`~1.7 kHz` baseband cutoff) for narrowband CW/audio without a waterfall; SoftRock RX uses `47–100 nF` (`~15–30 kHz` cutoff) behind a `50 Ω` broadband transformer. Here, `C_tay` (`2.2 nF` on 20m, `4.4 nF` on 40m) is sized for transformerless `~8 Ω` RF matching (`R_in = 1 / (4 f_0 C_tay)`), placing the Tayloe pole at `~1.39 MHz` so the `24 kHz` waterfall stays flat while the active `OPA2320` cascade (`§5.7`) handles anti-aliasing.

**kT/C noise:** the thermal noise of the sampling capacitors is 1.37 µV RMS, which is 0.0018 LSB (least significant bit) of a 12-bit converter at 3.1 V. This is negligible.

**AC coupling:** the I and Q outputs are AC-coupled through 10 µF capacitors (`C_AC_I1`, `C_AC_I2`, `C_AC_Q1`, `C_AC_Q2`) into the anti-alias filter.

### 5.7 Anti-alias filter

**The requirement:** ≥66.52 dB rejection (`TARGET_ALIAS = -66.52 dB`) across `188–196 kHz`, derived from the 12-bit ADC SNR (`68 dB`), decimation gain (`+18.52 dB`), and `10 dB` margin, with ≤0.5 dB passband droop across `300 Hz – 2.7 kHz`.

**The topology (`Opt. single (any)` — Passive-Guaranteed 3-Pole Cascade + OPA2320 Bonus Margin):**
1. **Pole 1 (Diff-Amp):** `r_in = 301 Ω` (1%), `r_fb = 50 kΩ` (1%), `c_fb = 180 pF` (C0G ±1%), `43.0 dB` gain, `17.68 kHz` passive pole.
2. **Poles 2 & 3 (Sallen-Key):** `ra = 11.3 kΩ` (1%), `ca = 1.8 nF` (C0G ±2%), `cb = 680 pF` (C0G ±1%), `f0 = 12.73 kHz`, `Q = 0.814`.
3. **OPA2320 Pole (Bonus Margin Only):** `GBW = 10 MHz` adds a `~70.1 kHz` pole (`~9.1 dB` bonus attenuation at `188 kHz`).
4. **ADC Charge-Kick Bucket:** `R_kick = 100 Ω`, `C_kick = 1.0 nF` (`τ = 100.6 ns`, `1.46e-10 LSB` residual).

**Simulated performance (`Unified.py`):** `12.98 kHz` nominal `-3 dB` corner (`12.46 kHz` WC), **`-67.12 dB`** passive-only WC alias rejection (`-69.68 dB` nominal w/ `10 MHz` OPA2320 GBW).

### 5.8 Decimation

The ADC samples at 192 kHz, but the DSP runs at 8 kHz. **Decimation** is the process of reducing the sample rate while filtering out the noise that would otherwise alias.

| Stage | Filter | Rate in → out | Ratio |
| :--- | :--- | :--- | :--- |
| 1 | CIC (cascaded integrator-comb) | 192 → 48 kHz | 4 |
| 2 | Half-band FIR | 48 → 24 kHz | 2 |
| 3a | Polyphase FIR | 24 → 16 kHz | 1.5 |
| 3b | Polyphase FIR | 24 → 8 kHz | 3 |
| 3c | Polyphase FIR | 48 → 48 kHz | 1 (bypass) |

Software selects which output rate to deliver. Waterfall uses 24 or 48 kHz; audio uses 8 kHz.

### 5.9 Audio output

```
PWM (PA6) → R_AUD1/C_aud_p1 (10k/2.2n) → R_AUD2/C_aud_p2 (10k/2.2n) → TS922 → R_aud_l1/R_aud_r1 → TRRS (J_TRRS1). Y_SPK1 on tip switch.
```

**What each term means:**
- `PWM (PA6)` — the MCU generates an 8-bit PWM audio stream on pin PA6 (TIM16_CH1, a hardware timer).
- `R_AUD1/C_AUD_P1, R_AUD2/C_AUD_P2` — two-stage RC low-pass filter (10 kΩ / 2.2 nF per stage) with a 7.23 kHz corner (38.2 dB rejection at 62.5 kHz). This converts the PWM to analog audio.
- `TS922` — a dual op-amp configured as two unity-gain buffers, one per ear. It can drive 80 mA into 32 Ω.
- `R_AUD_L1`, `R_AUD_R1` — 4.7 Ω series resistors.
- `TRRS (J_TRRS1)` — the CUI SJ-43516-SMT-TR 4-conductor jack. Tip = left audio, Ring1 = right audio, Ring2 = ground, Sleeve = microphone.
- `Y_SPK1` — a 32 Ω speaker connected between the tip switch and ground. When no headphone is inserted, the tip switch connects the tip to the speaker. When a headphone is inserted, the switch opens and the speaker is disconnected.

### 5.10 Power supply

```
5 V VBUS → L3 plane → U_BUCK_3V1 (fixed 3.1 V) and U_BUCK_ENV1 (dynamic VPA).
```

**Two bucks, two purposes:**
- **U_BUCK_3V1 (SY8088AAC, fixed 3.1 V)** — supplies the logic rail (`RAIL`). The MCU, PLL, Tayloe, and all digital circuits run from this.
- **U_BUCK_ENV1 (TLV62569, dynamic 0–4.85 V)** — supplies the PA drain. Its output follows the envelope, so the PA sees an amplitude-modulated supply.

Both bucks are on L4 (digital side), isolated from the RF on L1 by the L2 ground plane.

### 5.11 Antenna port

The antenna connector (J_ANT1, U.FL) is connected through a 10 nF C0G DC block (`C_DC1`) to the LPF output. An SMAJ15A TVS (`D_ANT1`) clamps the antenna line to ground against ESD. **No coupler is on this board** — it is deferred to a future revision (see §22.5).

### 5.12 The three 7.83 Ω nodes

Three distinct physical nodes in the design all see approximately 7.83 Ω characteristic impedance:

- **`N_TANK_OUT`** — the Class-E tank output, Q_TX source. 7.83 Ω in TX.
- **`N_LPF`** — the LPF input (7.83 Ω side), shared by TX and RX paths.
- **`N_BPF_IN`** — the RX BPF input, Q_RX2 drain. 7.83 Ω in RX.

When this document says "the 7.83 Ω node," it always specifies which one.

### 5.13 RX phase coherence

The receiver is **phase-coherent**. This means that if the received signal is constant-envelope (phase-modulated) without amplitude information — for example, a transmitter that is not using envelope elimination and restoration (EER) — the MS5351M PLL still locks solidly, and the I/Q DSP chain recovers fully intelligible audio.

This is a robustness margin, not a design requirement. It is based on empirical results from the uSDX and QCX projects. The receiver does not require amplitude information to demodulate.

### 5.14 Standalone emergency CW

The device has a **standalone CW (Morse code) mode** that does not require a laptop or an external keyer.

**Hardware:** two onboard SMD tactile buttons (DIT and DAH), wired in parallel with a 3.5 mm stereo key jack (`J_KEY1`). A bent paperclip works as a straight key.

**Keying mechanism:** **constant-envelope FSK.** The PA stays continuously on at ~1.00–1.10 W. When the key is up, the MS5351M shifts the frequency by 1 kHz, moving the signal outside the receiver's passband. When the key is down, the signal is on frequency.

**Sidetone:** the MCU generates a 700 Hz tone on `PWM_AUD` (PA6) and routes it to the speaker/headphones.

---

## §6 COMPONENTS & RATIONALE

This section explains every major component choice, including the alternatives that were considered and rejected. If you are wondering "why this part?", the answer is here.

### 6.1 MCU — STM32U375CEU6

| Parameter | Value |
| :--- | :--- |
| Part | STM32U375CEU6 (LCSC C45338530) |
| Core | Cortex-M33, FPU, DSP, 48 MHz |
| ADCs | 2× 12-bit, 2.5 Msps, dual mode |
| Flash / SRAM | 512 KB / 256 KB |
| Package | UFQFPN48 7×7×0.55 mm |

**Why this part:** the STM32U375 is the only low-cost MCU in the 48-pin class that combines a **dual 12-bit ADC with simultaneous sampling** (essential for I/Q), an **FPU** (essential for the DSP loop), and **DSP instructions** (essential for the Hilbert transform and polar conversion). It also has enough SRAM (256 KB) to hold a Tier 4 mode (e.g., FT8 decode) entirely on-chip.

**Alternatives considered and rejected:**

| Part | Why rejected |
| :--- | :--- |
| STM32L451 | Only 1 ADC → interleaved sampling → phase skew. M4F core. |
| STM32F4 | No dual 12-bit ADC in UFQFPN48 package. |
| STM32H7 | Overkill for 8 kHz DSP; 100+ pin packages. |
| RP2040 | No dual ADC with simultaneous sampling. |

### 6.2 PLL — MS5351M

| Parameter | Value |
| :--- | :--- |
| Part | MS5351M (LCSC C1509083) |
| I²C rate | 800 kbit/s (address 0x60) |
| Rate basis | 8 kHz × 8-register burst = 112.5 µs < 125 µs |
| Output drive CLK0/CLK1 | 2 mA (for the Tayloe mux) |
| Output drive CLK2 | 8 mA (for the 74AHCT1G125 gate driver) |
| Quadrature floor | 4.6875 MHz |

**Why this part:** the MS5351M is a fractional-N clock generator with **three independent outputs** and **7-bit phase control** on each. The phase control is what allows it to produce the 90° quadrature clocks for the Tayloe mixer and the phase-modulated clock for the PA. It is I²C-controlled, so the MCU can update the phase at 8 kHz.

**The 800 kbit/s I²C rate:** the PLL needs 8 registers updated per sample. At 800 kbit/s, this takes ~112.5 µs, which fits within the 125 µs sample period. This is why the design can update the PLL at the full 8 kHz rate without a separate high-speed bus.

### 6.3 Tayloe mixer — 74CBTLV3253

| Parameter | Value |
| :--- | :--- |
| Part | 74CBTLV3253PGG (LCSC C1547146) |
| Package | TSSOP-16 |
| Supply | 2.3–3.6 V |
| Ron | ~5 Ω at 3.1 V |
| Function | Dual 4:1 mux (used as the Tayloe switch) |

**Why this part:** the 74CBTLV3253 is a **low-voltage dual 4:1 mux** with a **3.1 V supply** and **5 Ω Ron**. The 3.1 V operation is essential: it runs from the same logic rail as the MCU. The 5 Ω Ron is low enough that the sampling capacitors charge quickly (the RC time constant is 5 Ω × 2.2 nF = 11 ns, well under the **quarter-cycle of ~17.9 ns** at 14 MHz; the full period at 14 MHz is 71.4 ns, and a quarter-cycle is one quarter of that).

**Sampling capacitors:** 2.2 nF (20 m) or 4.4 nF (2× 2.2 nF, 40 m), C0G ±1%. These values set the input impedance to 7.83 Ω and are chosen to match the LPF.

### 6.4 PA MOSFET — EPC2037

| Parameter | Value |
| :--- | :--- |
| Part | EPC2037 (LCSC C5362207) |
| Package | BGA-4 |
| V_ds | 100 V |
| C_oss | 6.5 pF (datasheet at 50 V); 12 pF effective at 4.85 V drain |
| R_ds(on) typ / max | 400 / 550 mΩ |
| I_d continuous | 1.7 A |
| Q_g | 115 pC |
| V_gs drive | 5 V (from 74AHCT1G125) |
| Peak drain V (ODE, `T1_A`) | 17.11 V (20m) / 17.26 V (40m) |
| Margin | 5.8× |

**Why this part:** the EPC2037 is a **GaN (gallium nitride) HEMT** with a **100 V V_ds rating**, **6.5 pF C_oss**, and **400 mΩ R_ds(on)**. At 14 MHz and 5 V drain, the C_oss loss is small (the device is designed for exactly this kind of switching application), and the 100 V rating gives 5.8× margin over the 17.09–17.23 V peak drain voltage. The BGA-4 package has low parasitic inductance, which is essential for Class-E operation at 14 MHz.

**Alternatives considered and rejected:**

| Device | Why rejected |
| :--- | :--- |
| Infineon IGC090S20S1 | Qoss 65 nC → ~5.5 W Coss loss at 14 MHz. Unacceptable. |
| GaN Systems GS61008P | C_oss = 250 pF. Far too high for 14 MHz. |
| Nexperia GANE3R5-200QTM | Die size implies Qoss far above EPC2037. |
| EPC2019 | Die-only package. Q_g needs ~25 mA gate drive. |
| EPC2112 | 200 V, integrated driver, 7 MHz max. Too slow. |

### 6.5 T/R switch MOSFET — IRLML6344

| Parameter | Value |
| :--- | :--- |
| Part | IRLML6344TRPBF (LCSC C53550, Infineon) |
| Package | SOT-23 |
| V_ds | 30 V |
| I_d | 5 A |
| R_ds(on) @ 3.1 V | ~50 mΩ each |
| Pair R_ds(on) | ~100 mΩ |
| Insertion loss (series only) | ~0.105 dB |
| Insertion loss (system) | ~0.5 dB |
| Qty | 4 (2 pairs) |

**Why this part:** the IRLML6344 is a **30 V, 5 A N-channel MOSFET** in SOT-23 with **50 mΩ R_ds(on) at 3.1 V gate drive**. At the 7.83 Ω node, two in series give 100 mΩ, which is an insertion loss of 0.105 dB. The 30 V rating covers the ~5.2 V RF swing at this node with plenty of margin. The **zero DC current** through the switch means there is no DC power dissipation.

**Alternatives considered and rejected:**

| Device | Why rejected |
| :--- | :--- |
| PE4259 (SPDT) | Wrong tool at 7.83 Ω, 0.45 A, HF. Thermal failure. |
| HMC194A (SPDT) | $5–10 per part, requires negative bias supply. |
| PIN diodes (BAR64) | Requires 50–150 mA total forward bias. Destroys RX power budget. |
| BGS12SN6 | 1 W max power. Cannot handle 1.62 W. |
| Relays | Coil draws 30–50 mA. Massive RX loss. |
| FST3253 | Requires 4.0–5.5 V. Not 3.1 V. |

### 6.6 Gate driver — 74AHCT1G125

| Parameter | Value |
| :--- | :--- |
| Part | SN74AHCT1G125DCKR (LCSC C350557) |
| Function | 3.1 V → 5 V level shift |
| Power | VBUS_PROT (5 V) |
| Input threshold | TTL-compatible (1.5 V typical) |
| Output drive | ~24 mA source |
| Package | SC-70-5 |
| OE | Tied to GND (always enabled) |
| Series gate resistor | 10 Ω |

**Why this part:** the EPC2037 requires **5 V Vgs** for low R_ds(on), but the MCU outputs 3.1 V. The 74AHCT1G125 is a **TTL-input buffer** powered from 5 V: its input threshold is ~1.5 V, so a 3.1 V logic high is recognized as high, and its output swings to 5 V. This is the only "level shifter" in the design (constraint 7).

**LCSC frozen in Rev 40M:** C350557 (TI original, SC-70-5). The alternative `74AHCT1G125GV` (SOT-353) is available if C350557 is out of stock.

### 6.7 Interlock inverter — 74LVC1G04

| Parameter | Value |
| :--- | :--- |
| Part | 74LVC1G04 (LCSC C56153388) |
| Function | Invert GPIO_TR → RX gate drive |
| Power | 3.1 V |
| Package | SC-70-5 |
| Gate RC-diode | 100 Ω + BAT54 (D_G_RX1) |

**Why this part:** the T/R interlock requires that the TX pair and RX pair are never both ON. The 74LVC1G04 inverts `GPIO_TR`, so the RX gate drive is the complement of the TX gate drive. If the MCU resets, the 100 kΩ pull-down forces `GPIO_TR` low, which forces the RX pair ON and the TX pair OFF — a safe state.

### 6.8 Anti-alias op-amp — OPA2320

| Parameter | Value |
| :--- | :--- |
| Part | OPA2320AIDR (LCSC C2863402) |
| Input noise | 5.5 nV/√Hz |
| Supply | 1.7–5.5 V (works on 3.1 V) |
| Package | SOIC-8 |
| Configuration | Differential Sallen-Key per channel with VREF bias |

**Why this part:** the OPA2320 has **5.5 nV/√Hz** input noise, **rail-to-rail I/O**, and operates from **1.7–5.5 V**. It is the lowest-noise op-amp in this supply class and package. The differential input configuration rejects common-mode noise from the Tayloe mixer.

**Alternatives considered and rejected:**

| Device | Why rejected |
| :--- | :--- |
| TS922 | 15 nV/√Hz, 3× noisier. |
| LM4562 | 5 V minimum supply. |
| OPA2134 | Higher noise, not rail-to-rail. |
| Passive RC ladder | 1 rad phase distortion at 3 kHz. |

### 6.9 Audio buffer — TS922

| Parameter | Value |
| :--- | :--- |
| Part | TS922IDT (LCSC C93687) |
| Package | SOIC-8 |
| Output | 80 mA into 32 Ω |

**Why this part:** the TS922 is a **dual rail-to-rail op-amp** that can drive **80 mA into 32 Ω**, enough for a small speaker or headphones. Both halves are used (one per ear, in unity-gain buffer configuration).

### 6.10 USB power protection

| Ref | Part | Function |
| :--- | :--- | :--- |
| U_EFUSE1 | TPS259535DSGR (C2155672) | WSON-8. eFuse: OVP, reverse block, adjustable ILIM latch-off. |
| D_VBUS_TVS1 | SMAJ15A (C19077535) | SMA. Shunt TVS to GND. |
| D_CC_ESD1 | USBLC6-2SC6 | SOT-23-6. Flow-through (CC1/CC2). Pin 5 = VBUS. |
| D_USB_ESD1 | AOZ8804ADI-ES (C21713871) | DFN-10. Shunt TVS. CH1 = D+, CH3 = D−. VN = GND. |
| U_USB_MUX1 | TS3USB221ARSER (C128396) | DFN-10. USB mux for DFU. |
| L_FB1 | Ferrite 0603 | Series, VBUS after TVS. |
| CC1, CC2 | 5.1 kΩ Rd to GND | USB-C sink. |

**What each does:**
- **U_EFUSE1 (TPS259535)** — the eFuse. It provides overvoltage protection (OVP), reverse-current blocking, adjustable current limit with latch-off, and inrush current limiting. If the device draws more than the set ILIM, the eFuse shuts off and stays off until power is cycled. This is the safety backstop for the USB-C 500 mA default.
- **D_VBUS_TVS1 (SMAJ15A)** — a shunt TVS (transient voltage suppressor) on VBUS. It clamps ESD and other transients to ground.
- **D_CC_ESD1 (USBLC6-2SC6)** — a flow-through ESD array on CC1/CC2. Pin 5 is VBUS (connector side).
- **D_USB_ESD1 (AOZ8804ADI)** — a shunt 4-channel TVS array on D+/D−. CH1 = D+, CH3 = D−. This was corrected in Rev 40d (it is not flow-through).
- **U_USB_MUX1 (TS3USB221)** — a USB 2:1 mux that routes the USB data lines to either the BLE module (CH9143) or the MCU (for DFU). OE is tied to GND (always enabled); SEL is driven by PB12 and strapped to BOOT0 (see §6.22).
- **L_FB1** — a ferrite bead on VBUS, after the TVS, to filter high-frequency noise.
- **CC1, CC2** — 5.1 kΩ Rd resistors to GND. These are the USB-C sink identification resistors.

**U_EFUSE1 TPS259535 configuration (Rev 40M).** The 40L netlist left the TPS259535 without an ILIM resistor, UVLO divider, or dVdt capacitor. Rev 40M adds:
- `R_ILIM1 = 9.53 kΩ 1%` from ILIM to GND → 600 mA circuit-breaker (per TPS2595 datasheet R_ILIM1 = 5747 / I_LIM(A) = 9578 Ω, rounded to 9.53 kΩ).
- `R_UV1 = 1 MΩ 1%` from VBUS_PROT to EN/UVLO.
- `R_UV2 = 383 kΩ 1%` from EN/UVLO to GND → ~4.33 V UVLO threshold.
- `C_DVDT1 = 10 nF` from dVdt to GND → inrush limiting.
- `FLT` (pin 5) and `ILM` left open with DNP test pad (`TP_FLT1`) for future use. No MCU pin is allocated.

The eFuse is now functional as documented. Its latch-off behavior matches the 600 mA claim.

### 6.11 Logic buck — SY8088AAC

| Parameter | Value |
| :--- | :--- |
| Part | SY8088AAC (LCSC C79313, 112k+ in stock) |
| Package | SOT-23-5 |
| Output | 1.0 A, 3.1 V (`V_out = 0.6 V × (1 + 100k/24k) = 3.10 V`) |
| Pin 1 | EN (tied to VIN) |
| Pin 2 | GND |
| Pin 3 | SW |
| Pin 4 | VIN |
| Pin 5 | FB (divider 100k/24k) |
| Inductor | 10 µH, Isat ≥ 2 A (`C1035`) |

**Why this part:** the SY8088AAC is a high-stock **1.0 A synchronous buck converter** (`40 µA` Iq, **1.5 MHz** switching frequency above the HF bands) that shares the exact SOT-23-5 pinout of `U_BUCK_ENV1` (`TLV62569DBVR`) and replaces the unstocked `UM3501`.

### 6.12 Envelope modulator — TLV62569

| Parameter | Value |
| :--- | :--- |
| Part | TLV62569DBVR (LCSC C141836) |
| Package | SOT-23-5 |
| Output | 2.25 W max |
| Pin 1 | EN (tied to VIN) |
| Pin 3 | SW |
| Pin 4 | VIN |
| Pin 5 | FB (0.6 V regulation) |
| Inductor | 2.2 µH, ≥1 A, ≤50 mΩ (C31123918) |
| Output cap | 10 µF + 100 nF |

**Why this part:** the TLV62569 is a **2.25 W buck converter** whose **FB pin can be driven by an external voltage** to modulate the output. This is the envelope modulator: the MCU PWM drives the FB pin through an RC filter and injection resistor, so the output `VPA` follows the envelope. The 2.2 µH inductor and 10 µF output cap set the bandwidth to ~34 kHz, well above the 8 kHz envelope rate.

**Feedback network (Rev 40M):**
- `R_FB_TOP1 = 100 kΩ` — VPA to FB.
- `R_FB_BOT1 = 18.2 kΩ 1%` — FB to GND. Sets regulation point at ~4.85 V when no envelope injection.
- `R_ENV1 = 64.9 kΩ 1%` — filtered PWM node to FB. Envelope injection.
- `R_PENV1 = 1 kΩ`, `C_PENV1 = 100 nF` — PWM → analog filter (~1.6 kHz corner).

**Firmware must output inverted PWM: 100% duty = silence (VPA ≈ 0.05 V), 0% duty = peak envelope (VPA ≈ 4.82 V).** Derivation in §17.9.

### 6.13 MEMS microphone — Gettop MD-LRA371-H20

| Parameter | Value |
| :--- | :--- |
| Part | MD-LRA371-H20 (LCSC C50275770) |
| Package | LGA-5 |
| Interface | PDM (pulse-density modulation) |

**Why this part:** a **PDM MEMS microphone** with a digital output. It connects to the STM32U375's ADF1 (audio digital filter) peripheral, which decodes the PDM stream in hardware. This avoids any analog microphone path and its associated noise.

### 6.14 Drain detector

| Part | Value | Function |
| :--- | :--- | :--- |
| R_DD1 | 10 kΩ | Top of divider from PA drain |
| R_DA1 | 1 kΩ | Bottom of divider to GND |
| D_DD1 | BAT54 | Clamp to RAIL |
| ADC pin | PA2 | TX-only |

**What it does:** a voltage divider from the PA drain to the ADC, with a BAT54 clamp to RAIL. This lets the MCU measure the drain voltage during TX, which is used as a firmware backstop for the hardware OCP.

### 6.15 RX protection

| Order | Element | Function |
| :--- | :--- | :--- |
| 1 | Q_RX pair OFF during TX | Isolate the Tayloe |
| 2 | BAT54 back-to-back at RX BPF input | Clamp at ~0.3 V |
| 3 | CLK0/CLK1 disabled during TX | Prevent leakage demodulation |
| 4 | BAT54 at ADC I/Q | Clamp at 3.1 V (high-side) |

### 6.16 Antenna port protection

| Ref | Part | Function |
| :--- | :--- | :--- |
| D_ANT1 | SMAJ15A (SMA) | Bidirectional TVS, antenna to GND. 400 W pulsed, ~3.3 W continuous. |
| C_DC1 | 10 nF C0G (1206) | Series DC block at antenna port. Xc = 1.1 Ω at 14 MHz, 2.3 Ω at 7 MHz. |

### 6.17 BLE + USB — BLE2U-C-ANT

| Parameter | Value |
| :--- | :--- |
| Part | BLE2U-C-ANT (LCSC C9900146207) |
| Function | USB-CDC, BLE serial, UART, all-to-all |
| UART | up to 1 Mbps |
| Supply | 2.5–3.6 V |

**Why this part:** the BLE2U-C-ANT is a **module** containing the CH9143 BLE/UART/USB transceiver plus an onboard antenna. It provides USB CDC (for host communication) and BLE GATT UART (for wireless host communication) simultaneously. The onboard antenna eliminates the need for an external BLE antenna in the default build.

### 6.18 Status LEDs

Three 0805 LEDs: `D_LED_PWR1` (green, always on from RAIL), `D_LED_TX1` (red, driven by PA5), `D_LED_RX1` (green, driven by PA7). A fourth `LED_LINK` (BLE link status) was dropped in Rev 40L to free a pin.

| LED | Drive | Series resistor | Anode | Cathode |
| :--- | :--- | :--- | :--- | :--- |
| D_LED_PWR1 | RAIL | 510 Ω | LED_PWR_A | GND |
| D_LED_TX1 | PA5 | 680 Ω | LED_TX_A | GND |
| D_LED_RX1 | PA7 | 510 Ω | LED_RX_A | GND |

### 6.19 TRRS jack — CUI SJ-43516-SMT-TR

| Pin | Function |
| :--- | :--- |
| 1 | Sleeve (Mic) |
| 2 | Tip (Left audio, speaker via SW) |
| 3 | Ring1 (Right audio) |
| 4 | Ring2 (Ground) |
| 5 | Tip Switch (speaker cutoff; normally closed to Tip) |
| 6 | Ring Switch (unused, leave open) |

**LCSC frozen in Rev 40M:** C4992780 (CUI original, SMD + THT pegs). The original selection was the CUI SJ-3523, but it was rejected because it is a 3-conductor TRS (no microphone). The SJ-43516 is the correct 4-conductor TRRS.

### 6.20 Bypass capacitors

Full list in §8.4. Every IC and rail crossing gets 100 nF plus bulk. This is not optional: USB-C power is noisy, and the design relies on extensive bypassing for stability.

### 6.21 UI connectors

| Connector | Pinout | Purpose |
| :--- | :--- | :--- |
| J7 (OLED) | GND, 3.1 V, SDA, SCL, RESET, DC | 6-pin 2.54 mm header for direct-wire OLED module |
| J_UI1 (Encoder/Buttons) | GND, ENC_A, ENC_B, ENC_SW, BTN_L, BTN_R | 6-pin 2.54 mm header |
| J_OLED1 (OLED ribbon) | GND, 3.1 V, SDA, SCL | 4-pin 0.5 mm J_OLED1 for OLED ribbon cable |
| J_KEY1 (Key jack) | Tip = DIT, Ring = DAH, Sleeve = GND | 3.5 mm stereo jack for CW key |
| PAD_DIT1, PAD_KEY1, PAD_DAH1 | 11x9.5mm B.Cu copper touch pads | Capacitive thumb paddles + center straight key / UI Select |

**J7 and J_OLED1 are mutually exclusive.** The PCB provides both footprints; the BOM designates J_OLED1 as populated by default, and J7 as DNP. If you want to use J7 instead, depopulate the J_OLED1 and populate J7. **The header pinout follows the OLED module and ribbon-cable selection.** The 6-pin J7 carries RESET and DC; the 4-pin J_OLED1 does not. If the chosen OLED module is a 4-pin I2C type (no RESET, no DC pin), then J7 collapses to 4 pins and is not the primary connector anyway — J_OLED1 is. The J_OLED1 does not carry RESET; the OLED module must tie RESET high internally.

### 6.22 USB mux — TS3USB221

| Pin | Function | Connection |
| :--- | :--- | :--- |
| 1 | 1D+ | U_BLE1.UD+ (BLE side) |
| 2 | 1D− | U_BLE1.UD− (BLE side) |
| 3 | 2D+ | U_MCU1.PA12 (MCU side, for DFU) |
| 4 | 2D− | U_MCU1.PA11 (MCU side, for DFU) |
| 5 | GND | GND |
| 6 | OE | GND (always enabled) |
| 7 | D− (common) | J_USB1.D− |
| 8 | D+ (common) | J_USB1.D+ |
| 9 | S (select) | U_MCU1.PB12 **and R_SEL_SERIES1 (1 kΩ) to BOOT0_PIN** |
| 10 | VCC | RAIL (3.1 V) |

**Why this part:** the TS3USB221 is a **USB 2:1 mux** that lets a single USB-C connector serve either the BLE module or the MCU (for DFU). `OE` is tied to GND, so the mux is always enabled. This is the third of the three programming paths (constraint 50).

**SEL strap (Rev 40M).** In 40L, `SEL` was driven only by `PB12`, with no default. During reset or DFU strap, `PB12` floats, so the mux state was not deterministic. Rev 40M adds a `1 kΩ series resistor` from `U_USB_MUX1.SEL` to `BOOT0_PIN` (TP_BOOT0):
- At DFU strap (TP_BOOT0 = high via external pull), `U_USB_MUX1.SEL` is forced high through the 1 kΩ, routing USB to the MCU ROM bootloader regardless of firmware state.
- At normal operation (TP_BOOT0 = low via R_BOOT0 = 10 kΩ to GND), `U_USB_MUX1.SEL` follows `PB12`. Default with `PB12` floating at reset: `U_USB_MUX1.SEL` follows BOOT0 (low → BLE).

This makes USB DFU (Path 3) deterministic without extra MCU pins.

---

## §7 POWER

### 7.1 Chain

```
5 V VBUS → L3 plane → U_BUCK_3V1 (3.1 V) and U_BUCK_ENV1 (VPA).
```

### 7.2 Budget

| Mode | Load | Power | Current at 5 V |
| :--- | :--- | :--- | :--- |
| **TX** | PA drain (`T1_A`: 235–258 mA × 4.85 V) | 1.14–1.25 W | 228–250 mA |
| | Envelope buck loss at 77% | 0.37 W | 75 mA |
| | Logic buck input | 0.17 W | 34 mA |
| | Gate driver | 0.05 W | 10 mA |
| | **Total VBUS** | **~1.73–1.84 W** | **~368 mA** |
| **RX** | Logic buck output (48 mA @ 3.1 V) | 0.149 W | 33 mA |
| | Logic buck loss at 90% | 0.016 W | — |
| | **Total RX at VBUS** | **~0.165 W** | **~35 mA** |

The TX total of ~368 mA is **under the USB-C default of 500 mA by construction**. This is a constraint (constraint 6), not an estimate: the design is sized so that no firmware current cap is needed.

### 7.3 Brownout prevention

| Element | Function |
| :--- | :--- |
| U_EFUSE1 TPS259535 | Latch-off on fault; dV/dt limited at plug-in |
| 10 µF + 100 nF on VBUS_PROT | Absorbs TX envelope burst transient |
| 10 µF + 100 nF on VPA | Absorbs PA drain transients |

### 7.4 Efficiency

| Path | Value |
| :--- | :--- |
| PA drain efficiency (ODE, R_on = 0.4 Ω, Q_L = 3) | 93.6% |
| PA system efficiency (incl. gate drive) | 93.2% |
| PA system efficiency (bench, incl. tank Q, T/R, filter) | 80–82% |
| Envelope buck (VBUS → drain) | ~77% |
| Logic buck (5 → 3.1 V) | ~90% |
| Overall VBUS-to-RF at TX | ~66% |

**What each term means:**
- **PA drain efficiency** — the RF output power divided by the DC input power at the drain. The ODE-solved value is 93.6%.
- **PA system efficiency** — includes the gate drive power (8.05 mW at 14 MHz).
- **PA system efficiency (bench)** — the measured value, which includes tank losses, T/R switch insertion loss, and filter insertion loss. This is always lower than the drain-only number.
- **Envelope buck** — the efficiency of converting VBUS to the modulated PA drain supply.
- **Overall VBUS-to-RF** — the product of all stages. 66% means that of ~1.73–1.84 W drawn from VBUS, 1.00 W (20m) / 1.10 W (40m) appears at the antenna.

---

## §8 BOM — PRODUCTION (V1/V4 CORE)

**How to read this BOM:**
- `Designator` — the reference designator on the schematic.
- `Comment` — the value or part number.
- `Footprint` — the physical package.
- `LCSC Part #` — the LCSC (JLCPCB's parts supplier) part number.
- `Status` — `VERIFIED` means the exact LCSC code is confirmed; `Basic` means JLCPCB Basic part; `DNP` means Do Not Populate; `TBD` means to be determined.

### 8.1 ICs and modules

| Designator | Comment | Footprint | LCSC Part # | Build |
| :--- | :--- | :--- | :--- | :--- |
| `U_MCU1` | STM32U375CEU6 | `UFQFPN-48` | `C45338530` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_PLL1` | MS5351M | `MSOP-10` | `C1509083` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_BLE1` | BLE2U-C-ANT | `SMD Module` | `C9900146207` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_TAYLOE1` | 74CBTLV3253PGG | `TSSOP-16` | `C1547146` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_PA1` | EPC2037 | `BGA-4` | `C5362207` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_BUCK_ENV1` | TLV62569DBVR | `SOT-23-5` | `C141836` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_BUCK_3V1` | SY8088AAC | `SOT-23-5` | `C79313` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_AUD_AMP1` | TS922 | `SOIC-8` | `C93687` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_OCP_CMP1` | TLV3201AIDBVR | `SOT-23-5` | `C105188` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_MIC1` | MD-LRA371-H20 | `LGA-5` | `C50275770` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_EFUSE1` | TPS259535DSGT | `WSON-8` | `C2155672` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_TR_INV1` | 74LVC1G04 | `SC-70-5` | `C56153388` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_AA_OPAMP1` | OPA2320AIDR | `SOIC-8` | `C2863402` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_GATE_DRV1` | SN74AHCT1G125DCKR | `SC-70-5` | `C350557` | All (`ja2gqp_pure` + `unified_cell`) |
| `U_USB_MUX1` | TS3USB221 | `DFN-10` | `C128396` | All (`ja2gqp_pure` + `unified_cell`) |
| `X_PLL1` | 25MHz crystal | `SMD 3.2x2.5` | `C9006` | All (`ja2gqp_pure` + `unified_cell`) |

### 8.2 Connectors, protection, LEDs

| Designator | Comment | Footprint | LCSC Part # | Build |
| :--- | :--- | :--- | :--- | :--- |
| `J_USB1` | USB-C 16-pin (same V1/V4) | `SMD` | `C19189138` | All (`ja2gqp_pure` + `unified_cell`) |
| `J_TRRS1` | CUI SJ-43516-SMT-TR (TRRS) | `SMD+THT pegs` | `C4992780` | All (`ja2gqp_pure` + `unified_cell`) |
| `J_SWD1` | SWD 2x5 2.54mm header | `THT 2x5` | `C54570405` | All (`ja2gqp_pure` + `unified_cell`) |
| `J_UART1` | Debug UART 1x3 2.54mm header | `THT 1x3` | `C49257` | All (`ja2gqp_pure` + `unified_cell`) |
| `J_ANT1` | U.FL-R-SMT-1(01) | `SMD` | `C88374` | All (`ja2gqp_pure` + `unified_cell`) |
| `J_UI1` | Encoder 6-pin 2.54mm header | `THT 1x6` | `C37208` | All (`ja2gqp_pure` + `unified_cell`) |
| `J_KEY1` | CUI SJ-3524-SMT-TR (CW Key, TRS/TRRS) | `SMD+THT pegs` | `C4992780` | All (`ja2gqp_pure` + `unified_cell`) |
| `J_OLED1` | OLED I2C 1x4 2.54mm header (GND,3V1,SDA,SCL) | `THT 1x4` | `C2691448` | All (`ja2gqp_pure` + `unified_cell`) |
| `Y_SPK1` | Speaker 32Ω | `SMD 15x6` | `C22375255` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_VBUS_TVS1` | SMAJ15A | `SMA` | `C19077535` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_CC_ESD1` | USBLC6-2SC6 | `SOT-23-6` | `C7519` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_USB_ESD1` | AOZ8804ADI (D+/D-) | `DFN-10` | `C21713871` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_ANT1` | SMAJ15A (antenna TVS) | `SMA` | `C19077535` | All (`ja2gqp_pure` + `unified_cell`) |
| `Q_TX1` | IRLML6344 | `SOT-23` | `C53550` | All (`ja2gqp_pure` + `unified_cell`) |
| `Q_TX2` | IRLML6344 | `SOT-23` | `C53550` | All (`ja2gqp_pure` + `unified_cell`) |
| `Q_RX1` | IRLML6344 | `SOT-23` | `C53550` | All (`ja2gqp_pure` + `unified_cell`) |
| `Q_RX2` | IRLML6344 | `SOT-23` | `C53550` | All (`ja2gqp_pure` + `unified_cell`) |
| `Q_KILL1` | 2N7002 | `SOT-23` | `C8545` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_DD1` | BAT54 | `SOT-23` | `C37704` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_I1` | BAT54 (I high-side) | `SOT-23` | `C37704` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_Q1` | BAT54 (Q high-side) | `SOT-23` | `C37704` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_RX1` | BAT54 | `SOT-23` | `C37704` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_RX2` | BAT54 | `SOT-23` | `C37704` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_UART1` | BAT54 (UART wired-AND) | `SOT-23` | `C37704` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_G_TX1` | BAT54 (TX gate fast turn-off) | `SOT-23` | `C37704` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_G_RX1` | BAT54 (RX gate fast turn-off) | `SOT-23` | `C37704` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_LED_PWR1` | Green 0805 | `0805` | `C2297` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_LED_TX1` | Red 0805 | `0805` | `C84256` | All (`ja2gqp_pure` + `unified_cell`) |
| `D_LED_RX1` | Green 0805 | `0805` | `C2297` | All (`ja2gqp_pure` + `unified_cell`) |
| `PAD_DIT1` | Cap-Touch Copper Paddle DIT (11x9.5mm) | `Custom:CapTouch_Pad_11x9.5mm` | `DNP (Cu Pour)` | All (`ja2gqp_pure` + `unified_cell`) |
| `PAD_KEY1` | Cap-Touch Straight Key / Select Pad (11x9.5mm) | `Custom:CapTouch_Pad_11x9.5mm` | `DNP (Cu Pour)` | All (`ja2gqp_pure` + `unified_cell`) |
| `PAD_DAH1` | Cap-Touch Copper Paddle DAH (11x9.5mm) | `Custom:CapTouch_Pad_11x9.5mm` | `DNP (Cu Pour)` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_KEY_DIT1` | 1k 5% (J_KEY1 tip isolation) | `0402` | `C11702` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_KEY_DAH1` | 1k 5% (J_KEY1 ring isolation) | `0402` | `C11702` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_KEY_DET1` | 100k (J_KEY1.SW plug-detect pull-up) | `0402` | `C25741` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_TD1` | 1M 5% (PAD_DIT1 bleed) | `0402` | `C26083` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_TK1` | 1M 5% (PAD_KEY1 bleed) | `0402` | `C26083` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_TA1` | 1M 5% (PAD_DAH1 bleed) | `0402` | `C26083` | All (`ja2gqp_pure` + `unified_cell`) |
| `TP_BOOT0` | BOOT0 | `TP_1.5mm` | `DNP / Bare Pad` | All (`ja2gqp_pure` + `unified_cell`) |
| `TP_FLT1` | U12_FLT | `TP_1.5mm` | `DNP / Bare Pad` | All (`ja2gqp_pure` + `unified_cell`) |

### 8.3 Functional passives

| Designator | Comment | Footprint | LCSC Part # | Build |
| :--- | :--- | :--- | :--- | :--- |
| `L_ENV1` | 2.2uH >=1A <=50mR | `0603` | `C394950` | All (`ja2gqp_pure` + `unified_cell`) |
| `L_3V1` | 10uH Isat>=2A DCR<=70mR | `6x6mm` | `C1035` | All (`ja2gqp_pure` + `unified_cell`) |
| `L_FB1` | 50-100R @100MHz | `0603` | `C107332` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_DC1` | 10nF C0G | `1206` | `C97928` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AA_I1` | 301R 1% (diff r_in) | `0402` | `C453634` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AA_I2` | 11.3k 1% (Sallen-Key ra1) | `0402` | `C189473` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AA_I3` | 301R 1% (diff neg r_in) | `0402` | `C453634` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AA_I4` | 50k 1% (diff r_fb) | `0402` | `C166559` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AA_I5` | 11.3k 1% (Sallen-Key ra2) | `0402` | `C189473` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AA_I6` | 100R 1% (ADC R_kick) | `0402` | `C25076` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AA_Q1` | 301R 1% (diff r_in) | `0402` | `C453634` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AA_Q2` | 11.3k 1% (Sallen-Key ra1) | `0402` | `C189473` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AA_Q3` | 301R 1% (diff neg r_in) | `0402` | `C453634` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AA_Q4` | 50k 1% (diff r_fb) | `0402` | `C166559` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AA_Q5` | 11.3k 1% (Sallen-Key ra2) | `0402` | `C189473` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AA_Q6` | 100R 1% (ADC R_kick) | `0402` | `C25076` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_VREF1` | 100k | `0402` | `C25741` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_VREF2` | 100k | `0402` | `C25741` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_VREF1` | 10uF | `0603` | `C19702` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_BIAS_I1` | 1M | `0402` | `C26083` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_BIAS_Q1` | 1M | `0402` | `C26083` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_CC1` | 5.1k | `0402` | `C25905` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_CC2` | 5.1k | `0402` | `C25905` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_PD_TR1` | 100k | `0402` | `C25741` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_G_TX1` | 100R (gate turn-on RC) | `0402` | `C25076` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_G_RX1` | 100R (gate turn-on RC) | `0402` | `C25076` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_G_PA1` | 10R | `0402` | `C25077` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_PENV1` | 1k | `0402` | `C11702` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_PENV1` | 100nF | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_ENV1` | 64.9k 1% | `0402` | `C416566` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_FB_TOP1` | 100k | `0402` | `C25741` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_FB_BOT1` | 18.2k 1% | `0402` | `C2998079` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AUD1` | 10k (audio RC stage 1) | `0402` | `C25744` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AUD2` | 10k (audio RC stage 2) | `0402` | `C25744` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AUD_P1` | 2.2nF C0G (audio RC stage 1) | `0402` | `Basic (resolved)` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AUD_P2` | 2.2nF C0G (audio RC stage 2) | `0402` | `Basic (resolved)` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_FB_3V1_TOP1` | 100k | `0402` | `C25741` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_FB_3V1_BOT1` | 24k | `0402` | `C25769` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AUD_L1` | 4.7R | `0402` | `C2906942` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_AUD_R1` | 4.7R | `0402` | `C2906942` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_OCP1` | 100k | `0402` | `C25741` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_OCP2` | 1k | `0402` | `C11702` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_DD1` | 10k | `0402` | `C25744` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_DA1` | 1k | `0402` | `C11702` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_BIAS_MIC1` | 2.2k | `0402` | `C25879` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_PWR1` | 510R | `0402` | `C25123` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_TX1` | 680R | `0402` | `C137948` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_RX1` | 510R | `0402` | `C25123` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_SHUNT1` | 50mΩ 1% (OCP) | `2512` | `C346860` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_PU_SCL1` | 4.7k | `0402` | `C25900` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_PU_SDA1` | 4.7k | `0402` | `C25900` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_OL1` | 4.7k | `0402` | `C25900` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_OL2` | 4.7k | `0402` | `C25900` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_BOOT0` | 10k | `0402` | `C25744` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_SEL_SERIES1` | 1k | `0402` | `C11702` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_BLE_UART1` | 1k (UART contention limit) | `0402` | `C11702` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_BLE_UART2` | 0R | `0402` | `C17168` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_ILIM1` | 9.53k 1% (U_EFUSE1 limit) | `0402` | `C966714` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_UV1` | 1M 1% (U_EFUSE1 UVLO top) | `0402` | `C26083` | All (`ja2gqp_pure` + `unified_cell`) |
| `R_UV2` | 383k 1% (U_EFUSE1 UVLO bot) | `0402` | `C45993` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_DVDT1` | 10nF (U_EFUSE1 dVdt) | `0402` | `C15195` | All (`ja2gqp_pure` + `unified_cell`) |

**Notes on `R_SHUNT1`:** 50 mΩ 1% 2512 current-sense resistor. LCSC C346860 verified (3 W, 50 mΩ, ±1%, 2512).

**Notes on `R_ILIM1`:** the 9.53 kΩ 1% thin-film part. LCSC C2493365 is a 0.1% Stackpole in the same value; any 1% 0402 at 9.53 kΩ works for the ILIM function.

**Notes on `R_UV2`:** 387 kΩ 1% 0402 is a standard value; search LCSC by exact value. The nearest standard alternatives are 383 kΩ or 392 kΩ, but 387 kΩ is required for a 4.3 V UVLO threshold and is available in 0402 1%.

### 8.4 Bypass capacitors

| Designator | Comment | Footprint | LCSC Part # | Build |
| :--- | :--- | :--- | :--- | :--- |
| `C_TAY_I1` | 2.2nF C0G ±1% (20m) / 2x 2.2nF (40m) | `0805` | `C28260` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_TAY_I2` | 2.2nF C0G ±1% (20m) / 2x 2.2nF (40m) | `0805` | `C28260` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_TAY_Q1` | 2.2nF C0G ±1% (20m) / 2x 2.2nF (40m) | `0805` | `C28260` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_TAY_Q2` | 2.2nF C0G ±1% (20m) / 2x 2.2nF (40m) | `0805` | `C28260` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AC_I1` | 10uF | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AC_I2` | 10uF | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AC_Q1` | 10uF | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AC_Q2` | 10uF | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AA_I1` | 1.8nF C0G 2% (Sallen-Key ca) | `0402` | `C385028` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AA_I2` | 680pF C0G 1% (Sallen-Key cb) | `0402` | `C307451` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AA_I3` | 180pF C0G 1% (diff c_fb) | `0402` | `C106999` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AA_I4` | 1nF C0G 5% (ADC C_kick) | `0402` | `C883557` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AA_Q1` | 1.8nF C0G 2% (Sallen-Key ca) | `0402` | `C385028` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AA_Q2` | 680pF C0G 1% (Sallen-Key cb) | `0402` | `C307451` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AA_Q3` | 180pF C0G 1% (diff c_fb) | `0402` | `C106999` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AA_Q4` | 1nF C0G 5% (ADC C_kick) | `0402` | `C883557` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_MIC_CPL1` | 1uF | `0402` | `C52923` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_PA_BULK1` | 10uF | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_PA_HF1` | 100nF | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_MCU1` | 100nF (U_MCU1 VDD) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_MCU2` | 100nF (U_MCU1 VDD) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_MCU3` | 100nF (U_MCU1 VDDA) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_MCUB1` | 10uF (U_MCU1 bulk) | `0603` | `C19702` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_PLL1` | 100nF (U_PLL1 VDD) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_PLLB1` | 10uF (U_PLL1 bulk) | `0603` | `C19702` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_BLE1` | 100nF (U_BLE1 VCC) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_BLEB1` | 10uF (U_BLE1 bulk) | `0603` | `C19702` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_TAY1` | 100nF (U_TAYLOE1 VCC) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_TAYB1` | 1uF (U_TAYLOE1 bulk) | `0603` | `C15849` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AUD1` | 100nF (U_AUD_AMP1 V+) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_AUDB1` | 1uF (U_AUD_AMP1 bulk) | `0603` | `C15849` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_OPA1` | 100nF (U_AA_OPAMP1 VDD) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_OPAB1` | 1uF (U_AA_OPAMP1 bulk) | `0603` | `C15849` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_CMP1` | 100nF (U_OCP_CMP1 V+) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_MEM1` | 100nF (U_MIC1 VDD) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_GD1` | 100nF (U_GATE_DRV1 VCC (5V)) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_GD2` | 10uF (U_GATE_DRV1 bulk (5V)) | `0603` | `C19702` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_INV1` | 100nF (U_TR_INV1 VCC) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_VBUS1` | 100nF (VBUS_PROT) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_VBUS2` | 10uF (VBUS_PROT bulk) | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_5V1` | 100nF (5V rail) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_5V2` | 10uF (5V bulk) | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_3V1_A1` | 100nF (RAIL near U_MCU1) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_3V1_AB1` | 10uF (RAIL bulk near U_MCU1) | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_3V1_B1` | 100nF (RAIL near U_BUCK_3V1) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_3V1_BB1` | 10uF (RAIL bulk near U_BUCK_3V1) | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_3V1_C1` | 100nF (RAIL near U_PLL1) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_3V1_CB1` | 10uF (RAIL bulk near U_PLL1) | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_LBIN1` | 100nF (U_BUCK_3V1 VIN) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_LBINB1` | 10uF (U_BUCK_3V1 VIN bulk) | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_LBOU1` | 100nF (U_BUCK_3V1 VOUT) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_LBOUB1` | 10uF (U_BUCK_3V1 VOUT bulk) | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_ENIN1` | 100nF (U_BUCK_ENV1 VIN) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_ENINB1` | 10uF (U_BUCK_ENV1 VIN bulk) | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_ENOU1` | 100nF (U_BUCK_ENV1 VOUT) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_ENOUB1` | 10uF (U_BUCK_ENV1 VOUT bulk) | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_PA_D1` | 100nF (PA drain) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_PA_DB1` | 10uF (PA drain bulk) | `0805` | `C15850` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_RX_BPF1` | 100nF (RX BPF clamp) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_OCP1` | 100nF (TLV3201 decoupling) | `0402` | `C1525` | All (`ja2gqp_pure` + `unified_cell`) |

### 8.5 Universal cell chain (band passives)

| Designator | Comment | Footprint | LCSC Part # | Build |
| :--- | :--- | :--- | :--- | :--- |
| `C_LPF_S1` | 27pF C0G (JA2GQP C1) | `1206` | `C696897` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_LPF_P1` | 5-30pF trimmer (JA2GQP C1 trim) | `3x3mm SMD` | `C2988749` | All (`ja2gqp_pure` + `unified_cell`) |
| `L_LPF_S2` | 68nH (JA2GQP L1) | `1812` | `C22416540` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_LPF_P2` | 430pF C0G (JA2GQP C2) | `0805` | `C3899545` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_LPF_S3` | 910pF C0G (JA2GQP C3) | `0603` | `C3037659` | All (`ja2gqp_pure` + `unified_cell`) |
| `L_LPF_S4` | 270nH (JA2GQP L2) | `1812` | `C52259871` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_LPF_P4` | 47pF C0G (JA2GQP C4) | `1206` | `C50338575` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_LPF_S5` | 360pF C0G (JA2GQP C5) | `0805` | `C327150` | All (`ja2gqp_pure` + `unified_cell`) |
| `L_LPF_S1` | 0R jumper / LSn1 | `1812` | `C2907555` | `unified_cell` only |
| `L_LPF_S3` | 0R jumper / LSn3 | `1812` | `C2907555` | `unified_cell` only |
| `L_LPF_S5` | 0R jumper / LSn5 | `1812` | `C2907555` | `unified_cell` only |

The designator convention in Rev 40M/40N matches the netlist (`C_LPF_S1`, `L_LPF_S1`, `C_LPF_P1`). Values per band and topology are in §9.2.

### 8.6 RX BPF

| Designator | Comment | Footprint | LCSC Part # | Build |
| :--- | :--- | :--- | :--- | :--- |
| `C_BPF1` | 1.5nF C0G (20m) / 3.0nF (40m) | `1206` | `C42371689` | All (`ja2gqp_pure` + `unified_cell`) |
| `L_BPF1` | 82nH (20m) / 180nH (40m) | `1812` | `C19191668` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_BPF2` | 1.5nF C0G (20m) / 3.0nF (40m) | `1206` | `C42371689` | All (`ja2gqp_pure` + `unified_cell`) |

### 8.7 Class-E tank

| Designator | Comment | Footprint | LCSC Part # | Build |
| :--- | :--- | :--- | :--- | :--- |
| `C_TANK_EXT1` | 240pF C0G (20m) / +270pF (40m) | `0805` | `C520005` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_TANK_TRIM1` | 5-30pF trimmer | `3x3mm SMD` | `C2988749` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_BLK1` | 10nF C0G DC block | `1206` | `C97928` | All (`ja2gqp_pure` + `unified_cell`) |
| `L_MATCH1` | 150nH (20m) / +150nH (40m) | `1812` | `C49241325` | All (`ja2gqp_pure` + `unified_cell`) |
| `L_MATCH2` | 220nH (20m) / +220nH (40m) | `1812` | `C52259870` | All (`ja2gqp_pure` + `unified_cell`) |
| `C_MATCH1` | 560pF C0G (20m) / +510pF (40m) | `1206` | `C17338043` | All (`ja2gqp_pure` + `unified_cell`) |
| `L_CHOKE1` | 10uH RF choke | `1812` | `C2928632` | All (`ja2gqp_pure` + `unified_cell`) |

### 8.8 V1 adapter BOM

See §4.5 for the full table of adapters and sockets.

---

## §9 RF VALUES

**Authoritative source:** `Unified.py` (`T1_A` joint discrete ZVS+ZDS Class-E PA with `0.10 Ω` IRLML6344 T/R switch loss, `DBL_LC` conservative `2.8 nH` LPF, resonated C-L-C RX BPF, and `Opt. single (any)` RX audio chain).

### 9.1 Class-E optimum load

Closed-form Sokal gives `R_opt = 8.22 Ω` for idealized constant `C_oss` and lossless inductors. Joint 20m/40m discrete ZVS+ZDS optimization in `Unified.py` (`T1_A`) includes nonlinear EPC2037 `C_oss(V_DS)`, `R_on(75 °C) = 0.52 Ω`, board stray (`2.5 pF`), finite inductor `Q` (`Q_{L,match1} = 60`, `Q_{L,match2} = 45`), and the `0.10 Ω` T/R switch pair (`R_TR_PAIR`), converging to **`R_opt = 7.83 Ω`** (`7.8259 Ω`).

### 9.2 Per-band values (Authoritative: `Unified.py`)

**Class-E tank (`T1_A` joint discrete ZVS+ZDS, `R_opt = 7.83 Ω`):**

| Component | 20 m (`14.175 MHz` Base) | 40 m (`7.10 MHz` Add-On) | 40 m Total |
| :--- | :--- | :--- | :--- |
| `C_TANK_EXT1` | `240 pF` (`+ 18 pF` trim mid) | `+270 pF` parallel on DNP pad | `528 pF` (`+ 2.5 pF` stray) |
| `L_MATCH1` | `150 nH` | `+150 nH` series (remove `0R`) | `300 nH` |
| `L_MATCH2` | `220 nH` | `+220 nH` series (remove `0R`) | `440 nH` |
| `C_MATCH1` | `560 pF` | `+510 pF` parallel on DNP pad | `1070 pF` |

**Simulated PA operating points (`Unified.py`, including `R_TR_PAIR = 0.10 Ω`):**
- **20 m (`T1_A_20m`):** `V_turnon = -215 mV` (soft ZVS), `V_pk = 17.11 V`, `i_sw_pk = 0.672 A` (`< 1.7 A` limit), `I_DC = 234.8 mA`, `P_load = 988.3 mW` (`0.99 W`), `η_sys = 86.17%`.
- **40 m (`T1_A_40m`):** `V_turnon = -65 mV` (soft ZVS), `V_pk = 17.26 V`, `i_sw_pk = 0.716 A`, `I_DC = 257.8 mA`, `P_load = 1082.1 mW` (`1.08 W`), `η_sys = 86.25%`.
- **Worst-case PA harmonics (`2f0..5f0`):** `[-16.77, -32.63, -40.53, -47.64] dBc`.

**JA2GQP universal cells (`DBL_LC_conservative_JA2GQP_MR_1C` — default, 2 inductor reels):**

| Component | 20 m (`14.175 MHz`) | 40 m (`7.10 MHz` 2× Add-On) | Cell |
| :--- | :--- | :--- | :--- |
| `C1` | `27 pF` (`+ 18 pF` trim mid) | `‖ +27 pF` | `C_LPF_S1` |
| `L1` | `68 nH` | `+68 nH` series | `L_LPF_S2` |
| `C2` | `430 pF` | `‖ +430 pF` | `C_LPF_P2` |
| `C3` | `910 pF` | `‖ +910 pF` | `C_LPF_S3` |
| `L2` | `270 nH` | `+270 nH` series | `L_LPF_S4` |
| `C4` | `47 pF` | `‖ +47 pF` | `C_LPF_P4` |
| `C5` | `360 pF` | `‖ +360 pF` | `C_LPF_S5` |

**4Element universal cells (`DBL_LC_conservative_4Element_1R_1C` — 1 inductor reel alternative):**

| Component | 20 m (`14.175 MHz`) | 40 m (`7.10 MHz` 2× Add-On) | Cell |
| :--- | :--- | :--- | :--- |
| `C1` | `4.7 pF` (`+ 18 pF` trim mid) | `‖ +4.7 pF` | `C_LPF_S1` |
| `L2` | `150 nH` | `+150 nH` series | `L_LPF_S2` |
| `C2` | `200 pF` | `‖ +200 pF` | `C_LPF_P2` |
| `C3` | `560 pF` | `‖ +560 pF` | `C_LPF_S3` |

**RX BPF (Resonated Equal-Reactance C-L-C T-network):** `C_BPF1 = 1.5 nF / 3.0 nF`, `L_BPF1 = 82 nH / 180 nH`, `C_BPF2 = 1.5 nF / 3.0 nF` (20m / 40m; `S21 = -0.17 dB / -0.18 dB`, `|Zout| = 6.75 Ω / 8.08 Ω`).

**Tayloe caps:** `2.2 nF` C0G ±1% per branch (20m) / `+2.2 nF` parallel per branch = `4.4 nF` total (40m).

### 9.3 Topology comparison (`7.83 Ω → 50 Ω`, Conservative `2.8 nH` Parasitics, `±2%` C0G2 MC)

| Topology (`DBL_LC`) | Band | Nom `S11` | Nom `S21` | Nom FCC Margin | MC WC FCC Margin | Reels |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **JA2GQP_MR_1C (Default)** | 20 m | `-30.35 dB` | `-0.268 dB` | **`+26.4 dB`** | **`+18.8 dB`** | 2 |
| **JA2GQP_MR_1C (Default)** | 40 m | `-30.08 dB` | `-0.347 dB` | **`+20.9 dB`** | **`+15.5 dB`** | 2 |
| **4Element_1R_1C (1-Reel)** | 20 m | `-25.56 dB` | `-0.270 dB` | `+8.0 dB` | `+7.5 dB` | 1 |
| **4Element_1R_1C (1-Reel)** | 40 m | `-27.70 dB` | `-0.339 dB` | `+7.9 dB` | `+7.4 dB` | 1 |

**Default for V4: `JA2GQP_MR_1C` at both bands** — `+18.8 dB` (20m) and `+15.5 dB` (40m) worst-case Monte Carlo margin under conservative `2.8 nH` parasitics.

## §10 PA PROTECTION

### 10.1 Faults

| Fault | Mechanism | Handled by |
| :--- | :--- | :--- |
| Open | Tank unloaded, drain rings 35–43 V | EPC2037 100 V rating (2.3–2.9× margin) |
| Short | Load collapses, I → 3–5 A | TLV3201 on 50 mΩ, <100 ns |

**What each fault means:**
- **Open** — the antenna is disconnected or the LPF fails open. The Class-E tank sees no load, and the drain voltage rings up to 35–43 V (higher than the normal 17.09–17.23 V peak). The EPC2037's 100 V rating covers this.
- **Short** — the antenna or LPF shorts. The PA current rises to 3–5 A. The TLV3201 comparator on the 50 mΩ shunt detects this in <100 ns and kills the gate.

### 10.2 Chain

| Order | Element | Domain | Response |
| :--- | :--- | :--- | :--- |
| 1 | EPC2037 100 V | Passive | Instant |
| 2 | TLV3201 on R_SHUNT1 (50 mΩ) | Hardware, 40 ns | Gate kill via Q_KILL1. No MCU |
| 3 | T/R MOSFET pair (~100 mΩ) | Hardware | Absorbs overcurrent if T/R stuck |
| 4 | Drain detector | Hardware, MCU reads TX-only | Firmware backstop |
| 5 | MCU foldback | Firmware | Slow |

**The protection philosophy:** items 1–2 are the primary protection. They are entirely in hardware, with no firmware in the fast path. Items 3–5 are backups. There is no sacrificial part.

**The TLV3201 is a hard-fault backstop only.** Its 614 mA threshold (from 50 mΩ × 30.69 mV reference at R_OCP2 = 1 kΩ) is meant to catch the load-collapse case (3–5 A), **not** normal Class-E switching peaks. `Unified.py` (`T1_A`) gives `i_sw peak = 672–716 mA` for the internal switch current, but that current does not flow through the OCP sense node unfiltered at the timescale the comparator sees. The TLV3201 sees the DC input return, not the commutation pulse. The 614 mA threshold is appropriate for its role. If V1 or V4 bring-up shows false trips on the actual PA, either raise `R_OCP2` (e.g., to 2 kΩ → ~1.2 A) or add a small RC at `U_OCP_CMP1.IN+`; this is a bring-up adjustment, not a design defect.

### 10.3 Q_KILL1 gate-kill

- Q_KILL1 gate driven only by U_OCP_CMP1.OUT (TLV3201 output).
- No MCU GPIO connected to Q_KILL1 gate.
- Software TX disable via MS5351M CLK2_EN register, not gate kill.
- Q_KILL1 type: 2N7002 N-channel MOSFET, SOT-23.

**What this means:** when the comparator detects overcurrent, it pulls Q_KILL1's gate high, which pulls the PA gate low. This kills the PA within ~40 ns, entirely in hardware. The MCU cannot override this; the only way to disable TX in software is to turn off the PLL, which is slower but does not involve the protection circuit.

---

## §11 JLCPCB WORKFLOW

### 11.1 Library and design rules

All ICs are from the JLCPCB Assembly library. The 4-layer stackup is L1 signal / L2 ground / L3 power / L4 signal. Enable JLCPCB manufacturing rules in the EDA tool.

### 11.2 Stock check

Before ordering, confirm these parts are in stock at LCSC:

| Part | LCSC | Check |
| :--- | :--- | :--- |
| STM32U375CEU6 | C45338530 | Confirm |
| EPC2037 | C5362207 | Confirm nonzero |
| IRLML6344 | C5878822 | Confirm |
| 74LVC1G04 | C56153388 | Confirm |
| **SN74AHCT1G125DCKR** | **C350557** | **Confirmed** |
| OPA2320 | C81011 | Confirm |
| TLV3201 | C105188 | Confirm |
| BLE2U-C-ANT | C9900146207 | Confirm |
| UM3501 | C17354520 | Confirm |
| TPS259535 | C2155746 | Confirm |
| TS922 | C124211 | Confirm |
| Sunlord SWPA6045S100MT | C79272 | Confirm |
| SMAJ15A (D_VBUS_TVS1, D_ANT1) | C20166248 | Confirm |
| **CUI SJ-43516-SMT-TR** | **C4992780** | **Confirmed** |
| **R_SHUNT1 (50mΩ 1% 2512)** | **C346860** | **Confirmed** |
| R_ILIM1 (9.53k 1% 0402) | C2493365 | Confirm |
| R_UV2 (383k 1% 0402) | Resolved | Standard E96 1% in stock |

### 11.3 Assembly

**X-ray is mandatory for the EPC2037 BGA-4.** Add a remark to the PCBA order: "Please apply X-ray inspection and quote the additional cost — mandatory for BGA."

### 11.4 Cost

Fixed per order: setup $51.12, stencil $16.42, handling ≥$14.93, confirm placement $0.45, hand-solder $3.58, feeder $1.53/Extended part.

Per-board: SMT $0.0016/joint, manual $0.0164/joint, X-ray $1.64/pc.

Indicative (2 boards ~$196, 5 boards ~$295, 10 boards ~$460).

---

### 11.5 Single-source-of-truth (SSOT) build pipeline

The unified design TOMLs (`src/trx_v4_base.toml` extended by `src/trx_v4_ja2gqp_pure.toml` and `src/trx_v4_unified_cell.toml`) on disk are the **authoritative Single Source of Truth (SSOT)** for all manufacturing outputs (with `§8` rendered from them for human readability):

- `make ja2gqp_pure` (`JA2GQP`-only build → `generated_ja2gqp_pure/`) and `make unified_cell` (`JA2GQP` + `4Element` universal-cell build → `generated_unified_cell/`)
- `uv run python3 tools/generate_kicad_sch.py --design src/trx_v4_<variant>.toml --out-dir generated_<variant>` → `generated_<variant>/TRX_V4.kicad_sch` + `TRX_V4.kicad_pro`
- `uv run python3 tools/generate_kicad_pcb.py --design src/trx_v4_<variant>.toml --out-board generated_<variant>/TRX_V4_staged.kicad_pcb` → `generated_<variant>/TRX_V4_staged.kicad_pcb` (85.6×54.0 mm 4-layer stackup with KiCad library footprints)
- `uv run python3 tools/autoplace_pcbnew.py --in-board generated_<variant>/TRX_V4_staged.kicad_pcb --out-board generated_<variant>/TRX_V4_placed.kicad_pcb --design src/trx_v4_<variant>.toml` → deterministic SLSQP + MILP functional-zone placement ready for Freerouting (`Specctra DSN`)


### 11.6 JLCPCB Fabrication Stackup & 50 Ω Microstrip Rules

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| **JLCPCB Stackup** | `JLC04161H-7628` | Standard 1.6 mm 4-layer (1 oz outer / 0.5 oz inner Cu, no controlled-impedance surcharge needed at 7–14 MHz) |
| **L1–L2 Dielectric** | `0.2104 mm` (7628 prepreg, $\varepsilon_r = 4.4$) | Separates `F.Cu` RF traces from `In1.Cu` solid `GND` reference plane |
| **50 Ω RF Trace (`RF_50Ohm`)** | `0.35 mm` (`0.38 mm` ideal, $Z_0 \approx 50\text{–}52\,\Omega$) | Applied in `TRX_V4.kicad_pro` (`net_settings`) for tank, LPF, BPF, and antenna nets |
| **Min Trace / Space / Via** | `0.09 mm` / `0.09 mm` / `0.35 mm` (`0.15 mm` drill) | Enforced in `TRX_V4.kicad_pro` (`design_settings.rules`) |


### 11.7 JLCPCB PCBA Ordering & Release Verification

- **Board & Finish:** 4-layer `85.6 × 54.0 mm`, `1.6 mm` thickness, stackup `JLC04161H-7628`, **ENIG** surface finish (recommended for `U_PA1` `0.4 mm` BGA-4 and `U_MCU1` `0.5 mm` QFN-48).
- **PCBA Side & Files:** **Both Sides** assembly using `generated_<variant>/jlcpcb_out/` (Gerbers + `TRX_V4.drl`), `src/trx_v4_<variant>.toml` (`186` parts / `184` CPL placed for `ja2gqp_pure`; `189` parts / `187` CPL placed for `unified_cell`; `TP_BOOT0`/`TP_FLT1` bare pads excluded).
- **THT & Specialty Parts:** `J_SWD1` (`C54570405`), `J_UART1` (`C49257`), `J_UI1` (`C37208`), and horizontal `J_KEY1` (`CUI SJ-3524-SMT-TR`, `C4992780`) include verified LCSC codes for JLCPCB wave soldering; confirm `1812` RF inductors (`L_MATCH1`, `L_MATCH2`, `L_CHOKE1`, `L_LPF_S2`, `L_LPF_S4`, `L_BPF1`) in JLCPCB's BOM matcher.
- **JLCPCB Global Sourcing (Single-Run Turnkey Assembly):** All Basic/Extended parts are in LCSC warehouse stock; select **Global Sourcing** inside JLCPCB's BOM Matcher for `U_MCU1` (`STM32U375CEU6`, `C45338530`), `U_PA1` (`EPC2037`, `C5362207`), and `U_BLE1` (`BLE2U-C-ANT`, `C9900146207`, or LCSC pre-order / `CH9143` `C2887252`) so JLCPCB procures, machine-places, X-ray inspects, and ships all 5 assembled boards in a single combined PCBA run without consignment shipping.
- **Pre-Checkout Gate:** `python3 tools/check_jlcpcb_package.py generated_<variant> src/trx_v4_<variant>.toml` passes with **0 DRC errors** and **0 unconnected pads**; verify pin-1 orientation on `U_MCU1`–`U_USB_MUX1`, `J_USB1`, `J_TRRS1`, `J_OLED1`, and `D_VBUS_TVS1`–`D_USB_ESD1` in JLCPCB's 3D viewer before checkout.

## §12 REFERENCES

| Design | Source |
| :--- | :--- |
| QCX-SSB | `threeme3/QCX-SSB` |
| uSDX | Open source |
| mcHF | Open source |
| pico_ft8_xcvr | AA1GD |
| QRP Labs DigiVFO | QRP Labs |
| SoftRock RX / Tayloe QSD | Tony Parks (KB9YIG) / Dan Tayloe (US 6,230,000) |

Reusable code: QCX-SSB (TX/RX DSP, envelope, AM-PM), fldigi (CW, RTTY, PSK31, Olivia), WSJT-X (JT65, JT9, JT4, MSK144, FST4, FST4W), ft8_lib (FT8/FT4 FEC), mfsk-core (Q65), Codec2 (700C/700D), JS8Call (JS8).

Design notebooks (authoritative):
- `Tayloe.pdf` — Tayloe input impedance, baseband RC model
- `LPFUnified.pdf` — LPF synthesis, S11/S21, harmonic margins
- `AudioLowPass.pdf` — anti-alias filter, ADC settling, alias rejection target derivation
- `GaNUnified.pdf` — EPC2037 Class-E ODE, efficiency vs R_on, C_oss model

---

## §13 MODE TIERS

### 13.1 Tier definitions

| Tier | Worst-case RAM | MCU-side flash |
| :--- | :--- | :--- |
| Base | ~9 KB | ~16 KB |
| 1 | ~1 KB | ~22 KB |
| 2 | ~16 KB | ~72 KB |
| 3 | ~100 KB | ~130 KB |
| 4 | ~200 KB | ~190 KB |
| 5 | >256 KB | ~80 KB (host-side) |

**What the tiers mean:** Tier 1 modes are trivial (CW, RTTY). Tier 4 modes are the most computationally expensive that fit on the STM32U375 (FT8 decode, JT65A decode). Tier 5 modes (JT65A full decode, Q65-900) require a host computer.

### 13.2 Mode table

| Mode | FEC | BW | Tier | Sideband |
| :--- | :--- | :--- | :--- | :--- |
| SSB voice | none | 2.4 kHz | 1 | LSB/USB |
| CW | none | 150–200 Hz | 1 | — |
| RTTY | none | ~270 Hz | 1 | LSB |
| BPSK31 | Varicode | 31 Hz | 1 | USB |
| QPSK31 | Conv K=5 | 31 Hz | 1 | USB |
| Hellschreiber | none | ~350 Hz | 1 | USB |
| FSQ | none | varies | 1 | USB |
| DominoEX (no FEC) | none | ~348 Hz | 1 | USB |
| PI4 | none | 2 kHz | 1 | USB |
| WSPR-2 TX | Conv K=32 | 5.9 Hz | 2 | USB |
| WSPR-2 RX | Conv K=32 | 5.9 Hz | 3 | USB |
| FT8 encode | LDPC | 50 Hz | 2 | USB |
| FT8 decode | LDPC | 50 Hz | 4 | USB |
| FT4 encode | LDPC | 83 Hz | 2 | USB |
| FT4 decode | LDPC | 83 Hz | 4 | USB |
| JT65 encode | RS(63,12) | 177.6 Hz | 2 | USB |
| JT65A decode | RS(63,12) | 177.6 Hz | 5 | USB |
| JT9-1/-2 | Conv K=32 | 15.6 Hz | 2 | USB |
| JT9-5/-10 | Conv K=32 | 3.1/1.6 Hz | 3 | USB |
| JT9-30/-60 | Conv K=32 | 0.52/0.26 Hz | 4 | USB |
| JT4A/-B/-C/-D | Conv K=32 | 17.5/8.75 Hz | 2 | USB |
| JT4E/-F | Conv K=32 | 1.09/0.55 Hz | 3 | USB |
| JT4G | Conv K=32 | 0.27 Hz | 4 | USB |
| FST4-15/-30/-60 | LDPC | 134/67/33 Hz | 2 | USB |
| FST4-120/-300 | LDPC | 17/6.7 Hz | 3 | USB |
| FST4-900/-1800 | LDPC | 2.2/1.1 Hz | 4 | USB |
| FST4W-120/-300 | LDPC | 2.5/1 Hz | 3 | USB |
| Olivia 4/8/16/32-500 | Walsh | 250–1000 Hz | 2 | USB |
| THOR | Conv + int | 355 Hz | 2 | USB |
| MFSK16/32 | Conv + int | 316/630 Hz | 2 | USB |
| Q65-15/-30/-60 | Q-ary RA | varies | 2 | USB |
| Q65-120/-300 | Q-ary RA | varies | 3 | USB |
| Q65-900/-1800 | Q-ary RA | varies | 5 | USB |
| Codec2 700C/D | internal | ~1.6 kHz | 2 | USB |
| FreeDV 700D/1600 | Codec2+LDPC | 1.6 kHz | 2 | USB |
| JS8 encode | LDPC | ~50 Hz | 2 | USB |
| JS8 decode | LDPC | ~50 Hz | 4 | USB |
| ARDOP | CRC+ARQ | 500–2k Hz | 3 | USB |

### 13.3 HF band plans

| Mode | 20 m dial | 40 m dial |
| :--- | :--- | :--- |
| FT8 | 14.074 | 7.074 |
| FT4 | 14.080 | 7.080 |
| WSPR-2 | 14.0956 | 7.0386 |
| JT65 | 14.076 | 7.076 |
| JT9 | 14.076 | 7.076 |
| PSK31 | 14.070 | 7.040 (R1) |
| Olivia | 14.072 | 7.07375 |
| RTTY | 14.080–100 | 7.040 |

### 13.4 MCU fit

| MCU | SRAM | Flash | Highest tier |
| :--- | :--- | :--- | :--- |
| STM32U375CEU6 | 256 KB | 512 KB | 4 (on-MCU); Tier 5 host |

---

## §14 TRANSPORT OPTIONS

### 14.1 USB

| Option | Chip | Services | Decision |
| :--- | :--- | :--- | :--- |
| U1 | CH9143 | CDC + BLE | Selected |
| U2 | CP2102N | CDC | Dropped (redundant) |

### 14.2 Bluetooth

| Option | Chip | Services | Decision |
| :--- | :--- | :--- | :--- |
| B1 | CH9143 | BLE GATT UART | Selected |
| B2 | RN4870 | BLE GATT | Alternative |
| B4 | CSR8645 | A2DP | Lossy, RX monitor only |

### 14.3 Data type × transport

| Data | CDC | UAC | BLE UART | A2DP |
| :--- | :--- | :--- | :--- | :--- |
| Commands | Yes | Partial | Yes | No |
| RX audio | Yes | Yes | Yes | Yes (lossy) |
| TX audio | Yes | Yes | Yes | No |
| I/Q 8 kHz | Yes | Yes | Marginal | No |
| Lossless? | Yes | Yes | Yes | No |

### 14.4 UART reachability (resolved in Rev 40N)

One MCU UART (`USART1`: `PA9` TX, `PA10` RX) is shared across USB (`U_BLE1` CH9143 CDC), BLE (`U_BLE1` GATT UART), and the direct debug/bootloader header (`J_UART1`):

- **RX isolation (`PA10`):** `R_BLE_UART1` is changed from `0 Ω` to **`1 kΩ`** in series with `U_BLE1.TXD` (push-pull), and a Schottky diode **`D_UART1` (`BAT54`)** is placed from `J_UART1.TX` (cathode) to `PA10` (anode). When `J_UART1` is idle or unplugged, `U_BLE1.TXD` drives `PA10` cleanly through `1 kΩ`. When `J_UART1` pulls low (including STM32 ROM UART bootloader flashing), `D_UART1` pulls `PA10` to `~0.25 V` while `1 kΩ` limits `U_BLE1.TXD` sink current to `2.85 mA`.
- **TX fan-out (`PA9`):** `U_MCU1.PA9` drives both `U_BLE1.RXD` and `J_UART1.RX` (`R_BLE_UART2 = 0 Ω`) without contention.

## §15 KEY PARAMETERS

| Parameter | Value |
| :--- | :--- |
| Band | 7–30 MHz monoband |
| PA drain | 5 V (4.85 V at VPA) |
| Logic rail | 3.1 V |
| Power | USB-C VBUS only, 500 mA default |
| PA output | 1.00 W (20m) / 1.10 W (40m) |
| PA DC input | 1.14–1.25 W drain, ≤1.84 W VBUS |
| PA class | Class E |
| PA MOSFET | EPC2037 |
| R_opt | 7.83 Ω |
| PLL | MS5351M, 800 kbit/s, 8 kHz update |
| Gate driver | 74AHCT1G125, 10 Ω |
| ADC | Dual, simultaneous I/Q |
| Output rate | 8 kHz nominal |
| Tayloe | 74CBTLV3253, 2.2/4.4 nF |
| T/R switch | 4× IRLML6344, 7.83 Ω |
| LPF | Universal cell chain (5 cells: JA2GQP / 4Element) |
| RX BPF | 7.83 Ω C-L-C T |
| Anti-alias | OPA2320, 66.5 dB @ 188 kHz |
| Antenna ESD | SMAJ15A |
| Antenna DC block | 10 nF C0G |
| Coupler | Deferred |
| Logic buck | SY8088AAC |
| Envelope modulator | TLV62569 + R_FB_TOP1/R_FB_BOT1/R_ENV1 |
| VBUS protection | TPS259535 (R_ILIM1=9.53k, UVLO 1M/387k, dVdt 10nF) |
| Bypass caps | 40+ locations |
| Mounting holes | 4× M3 |
| Board outline | 85.6×54.0 mm (ID-1 EC-card) |
| TRRS | CUI SJ-43516 (C4992780) |
| Gate driver LCSC | C350557 |
| OCP shunt LCSC | C346860 |
| Regulatory | FCC −43 dBc |

---

## §16 AUDIO

PWM (PA6) → R_AUD1/C_AUD_P1 (10k/2.2n) → R_AUD2/C_AUD_P2 (10k/2.2n) → TS922 → R_AUD_L1/R_AUD_R1 → TRRS (J_TRRS1). Y_SPK1 on tip switch. CUI SJ-43516.

---

## §17 DERIVATIONS

### 17.1 Class-E (Sokal)

\[
R_{opt} = 0.5768 \times \frac{V_{dd}^2}{P_{out}} = 8.22\ \Omega
\]
\[
C_{shunt} = 0.1836 / (\omega R_{opt}) = 253.83\ \text{pF}
\]
\[
L_{series} = 1.1525 R_{opt} / \omega = 107.74\ \text{nH}
\]

The Sokal closed-form is the starting point. The actual operating point was solved numerically (ODE, `GaNUnified.pdf`) to account for finite R_on and finite tank Q_L.

### 17.2 Peak drain voltage (ODE)

\[
V_{peak} = 17.11\text{–}17.26\ \text{V}
\]

The EPC2037 is rated 100 V. Margin is 100 / 17.26 = 5.8×. In the open-load fault case (drain rings to 35–43 V), margin is 2.3–2.9×.

### 17.3 Peak drain current (ODE)

\[
I_{DC} = 235\text{–}258\ \text{mA},\ i_{sw}\ \text{peak} = 672\text{–}716\ \text{mA}
\]

The `i_sw peak` of 672–716 mA is the internal switch current during commutation. It does **not** flow through the OCP sense node (`R_SHUNT1`) unfiltered at the timescale the TLV3201 sees. The TLV3201 hard-fault backstop (§10.2) sees the DC input return, not the commutation pulse. The 614 mA OCP threshold is appropriate for its role.

### 17.4 Efficiency vs R_on (ODE)

| R_on | I_DC | P_load | η_system |
| :--- | :--- | :--- | :--- |
| 0.00 Ω | 377.8 mA | 1831.9 mW | 99.5% |
| 0.10 Ω | 372.2 mA | 1774.9 mW | 97.9% |
| 0.20 Ω | 366.7 mA | 1720.5 mW | 96.3% |
| 0.40 Ω (typ) | 356.0 mA | 1616.2 mW | **93.2%** |
| 0.55 Ω (max) | 348.9 mA | 1547.9 mW | 91.0% |
| 1.00 Ω | 328.4 mA | 1360.9 mW | 85.0% |

### 17.5 Tayloe input impedance

\[
R_{in} = \frac{1}{4 f_{LO} C}
\]

20 m: \(1/(4 \times 14\text{e}6 \times 2.2\text{e}-9) = 8.12\ \Omega\)
40 m: \(1/(4 \times 7.10\text{e}6 \times 4.4\text{e}-9) = 8.00\ \Omega\)

Both are within tolerance of the 7.83 Ω target.

**Note on `Tayloe.pdf`:** the notebook's mismatch-loss calculation uses `R_source = 50 Ω` for a comparison against a 50 Ω BPF. The design uses `R_source = 7.83 Ω` (the BPF output impedance). The 50 Ω comparison is a different case; the design's 7.83 Ω source is correct.

### 17.6 Sallen-Key anti-alias

3rd-order passive-guaranteed cascade (`Opt. single (any)` per `Unified.py`), OPA2320: diff-amp input pole (`r_in = 301 Ω` 1%, `r_fb = 50 kΩ` 1%, `c_fb = 180 pF` C0G 1%, `f_p1 = 17.68 kHz`) followed by Sallen-Key (`ra = 11.3 kΩ` 1%, `ca = 1.8 nF` C0G 2%, `cb = 680 pF` C0G 1%, `f0 = 12.73 kHz`, `Q = 0.814`), plus ADC charge-kick bucket (`R_kick = 100 Ω`, `C_kick = 1.0 nF`, `1.46e-10 LSB` residual). Nominal cascade `-3 dB` corner is `12.98 kHz` (`12.46 kHz` worst corner), achieving `-67.12 dB` passive-only worst-corner rejection at `188–196 kHz` (`-69.68 dB` nominal with OPA2320's `10 MHz` GBW).

### 17.7 I/Q image rejection

1% C0G + 0.1% resistors + matched traces = ~50 dB.

### 17.8 Decimation

CIC 40–60 dB; half-band 60–80 dB; polyphase 80–100 dB.

### 17.9 TX phase → frequency and envelope feedback

**Phase → frequency:**

\[
f_{cmd}[n] = f_{signal}[n] - \phi_u'(A[n]) \cdot (A[n] - A[n-1])
\]

**Envelope feedback (Rev 40M):**

The TLV62569 FB pin regulates at 0.6 V. The node current balance at FB is:

\[
\frac{VPA - 0.6}{R_{fb\_top}} + \frac{V_{filt} - 0.6}{R_{env}} = \frac{0.6}{R_{fb\_bot}}
\]

where `V_filt` is the filtered PWM analog voltage (0–3.1 V), with corner at ~1.6 kHz from `R_PENV1 = 1 kΩ` / `C_PENV1 = 100 nF`.

**Firmware convention:** output **inverted PWM**. 100% duty → `V_filt` ≈ 3.1 V → silence. 0% duty → `V_filt` ≈ 0 V → peak envelope.

With `R_FB_TOP1 = 100 kΩ`, `R_FB_BOT1 = 18.2 kΩ`, `R_ENV1 = 64.9 kΩ`:

At silence (`V_filt` = 3.1 V):
\[
VPA = 0.6 + 0.6 \cdot \frac{100k}{18.2k} - 100k \cdot \frac{3.1 - 0.6}{64.9k} = 0.6 + 3.297 - 3.852 = 0.045\ \text{V}
\]

At peak envelope (`V_filt` = 0 V):
\[
VPA = 0.6 + 3.297 - 100k \cdot \frac{0 - 0.6}{64.9k} = 3.897 + 0.925 = 4.82\ \text{V}
\]

The envelope bandwidth is limited to ~1.6 kHz by `R_PENV1`/`C_PENV1`. This is adequate for FT8, WSPR, and CW. For full SSB envelope bandwidth (2.7 kHz), reduce `C_PENV1` to 47 nF (3.4 kHz corner).

### 17.10 I²C timing

8-register burst @ 800 kbit/s = ~115 µs. Sample period = 125 µs.

### 17.11 MCU cycle budget

~1760 cycles ≈ 36.7 µs. Combined with 115 µs I²C = 152 µs > 125 µs. **Pipelining required:** the I²C burst for sample N runs during the DSP computation for sample N+1.

### 17.12 MOSFET T/R insertion loss

Series-only: 0.105 dB. System: ~0.5 dB.

### 17.13 FFT

1024-point: 2.24 ms, 8 KB. 4096-point: 10.75 ms, 32 KB.

---

## §18 EMI/EMF

| Item | Rule |
| :--- | :--- |
| PLL decoupling | Per VDD pin |
| Crystal | Close to MS5351M, guard ring, no traces under |
| PLL ground | Solid plane under U_PLL1 |
| SW node (U_BUCK_ENV1, U_BUCK_3V1) | Minimize copper; small SW–inductor loops; no traces under |
| Buck inductors | ≥10 mm from X_PLL1, U_PLL1, Tayloe input; orient to minimize coupling |
| PA/PLL separation | PA at opposite edge; separate copper-clad (V1) |
| Ground split | PA source return to bulk cap, not under PLL; star at bulk cap |
| Tank keep-out | No traces under L_tank/C_tank |
| USB | L_FB1 on VBUS; CM choke on D+/D− if cable long |
| BLE antenna | Away from USB entry |
| MOSFET T/R gate traces | Away from RF paths; 100 Ω + BAT54 asymmetric RC-diode break-before-make gate drive |
| I/Q baseband symmetry (`≤ 192 kHz`) | Keep `U_AA_OPAMP1` high-Z inputs (`N_I_OPA`, `N_I_MINUS`, `N_Q_OPA`, `N_Q_MINUS`) short and symmetric over `L2 GND` for equal stray capacitance; keep same-reel `C_tay` tight at `U_TAYLOE1` (length matching not needed at `192 kHz`) |
| Through-hole connector keepout | `L1` (`F.Cu`) parts must clear `L4` (`B.Cu`) through-hole pins/shield tabs (`J_USB1`, `J_TRRS1`, `J_SWD1`, `J_UART1`, `J_UI1`, `J_KEY1`) across all layers |

**The layout partition (constraint 45) is the primary EMI strategy.** L1 = RF/analog, L4 = digital/power, L2 = unbroken ground. No shield cans.

---

## §19 V4 BOARD

Board: 85.6×54.0 mm (ID-1 EC-card, DIN A7 `105×74 mm` sheet). 4-layer: L1 components/signals, L2 ground, L3 power, L4 components/low-speed.

**Zones:**
- **L1:** RF section (antenna, PA, LPF, T/R, Tayloe, PLL).
- **L4:** Digital/power section (`U_MCU1` MCU center; West edge top-to-bottom: `U_BLE1` BLE 2.4 GHz with antenna facing N, `J_USB1` USB-C, `J_KEY1` CW key jack, `J_TRRS1` TRRS audio jack, `Y_SPK1` speaker; `U_AUD_AMP1` audio amp east of `J_TRRS1`/`Y_SPK1`; `J_UART1`, `J_UI1`, `J_OLED1` on N edge; `PAD_DIT1`/`PAD_KEY1`/`PAD_DAH1` capacitive thumb paddles on S edge).
- **Access points:** J_USB1, J_SWD1, J_UART1, TP_BOOT0, J_OLED1, J_KEY1 must be exposed.
- **Thermal:** EPC2037 vias to L2 ground.
- **Mounting:** 4× M3.

---

### 19.5 Audio (`J_TRRS1`) and CW Key (`J_KEY1`) Plug-Presence & Swap Detection

Because `J_TRRS1` (Headset/Audio) and `J_KEY1` (CW Key) both use identical `CUI SJ-43516-SMT-TR` (`C4992780`) 3.5 mm receptacles along the West edge (each with an internal normally-closed `Tip`–`SW` contact on Pin 5), firmware can detect **plug insertion** and **swapped plugs** on both jacks at startup and runtime:

| Jack / Condition | Hardware Signature | Firmware Detection & Safe Action |
| :--- | :--- | :--- |
| **`J_KEY1` (CW Key) — Empty vs. Plug Inserted** | `J_KEY1.SW` (Pin 5) is pulled to `3.1 V` (`RAIL`) via `R_KEY_DET1` (`100 kΩ`, `C25741`) and routed to `U_MCU1.13` (`PA3_KEY_DET`).<br>• **Empty jack:** Pin 5 (`SW`) is internally closed to Pin 2 (`Tip` / `PB5_CW_DIT`). Driving `PB5` low for `10 µs` (open-drain test pulse) pulls `PA3` **LOW (`0`)**.<br>• **Plug inserted:** Pin 5 (`SW`) opens from `Tip`; `R_KEY_DET1` holds `PA3` **HIGH (`1`)** during the `10 µs` `PB5` low pulse. | Pulse `PB5` open-drain low for `10 µs` every `100 ms` (when not actively keying): `PA3 == 1` indicates a plug is physically seated in `J_KEY1`; `PA3 == 0` indicates `J_KEY1` is empty (enabling capacitive touch paddles `PAD_DIT1`/`PAD_DAH1`). |
| **Headphones / Headset plugged into `J_KEY1` (Audio in Key)** | A 32 Ω–64 Ω stereo/TRRS headset places ~32 Ω from both `Tip` (`PB5_CW_DIT`) and `Ring1` (`PA15_CW_DAH`) to `Sleeve` (`GND`), pulling **both** weak pull-ups low simultaneously (`PB5 == 0` AND `PA15 == 0`). A CW paddle never holds both Dit and Dah closed continuously at boot or idle. | Whenever `PB5 == 0 && PA15 == 0` persists for `> 200 ms`, inhibit TX keying immediately, display `"SWAP JACKS: AUDIO IN KEY"` on OLED/BLE, and mute sidetone until removed. |
| **`J_TRRS1` (Audio) — Empty vs. Headset vs. CW Key Inserted** | On `J_TRRS1`, `Sleeve` (`J2_SLEEVE` → `PA4_MIC_ADC`) is biased to `3.1 V` (`RAIL`) through `R_BIAS_MIC1` (`2.2 kΩ`), while `J_TRRS1.SW` (Pin 5) routes `OUT_A` (`~1.55 V` DC bias) to internal speaker `Y_SPK1.a`.<br>• **Empty jack:** `PA4_MIC_ADC > 2.8 V` (`~3.1 V`) and `SW` drives `Y_SPK1`.<br>• **4-pole TRRS headset:** Electret mic loads `J2_SLEEVE` to `1.0–2.4 V` (`SW` opens, muting `Y_SPK1`).<br>• **3-pole TRS plug (CW key or TRS headphones):** Long TRS sleeve shorts `Ring2` (`GND`) to `Sleeve`, pulling `PA4_MIC_ADC < 0.2 V` (`SW` opens). | If `PA4_MIC_ADC < 0.2 V` (TRS plug in `J_TRRS1`) while `J_KEY1` reports empty (`PA3 == 0` during `PB5` pulse), alert `"CHECK JACKS: KEY IN AUDIO?"` on OLED/BLE. |
---

# §20 VERIFIED

### 20.1 Verified correct

| Claim | Value |
| :--- | :--- |
| STM32U375CEU6 | UFQFPN48, 512 KB / 256 KB |
| EPC2037 | BGA-4, 100 V, 6.5 pF Coss |
| EPC2037 ODE | η_drain 93.6%, v_D_peak 17.11–17.26 V |
| IRLML6344 | SOT-23, 30 V, 5 A, 50 mΩ |
| OPA2320 | 5.5 nV/√Hz, SOIC-8 |
| 74LVC1G04 | SC-70-5, C56153388 |
| **SN74AHCT1G125DCKR** | **SC-70-5, C350557** |
| TLV3201 | 40 ns |
| TLV62569 | SOT-23-5 |
| SY8088AAC | SOT-23-5, 1.0 A (`C79313`) |
| TPS259535 | WSON-8, 600 mA |
| SMAJ15A | SMA, shunt TVS |
| AOZ8804ADI | DFN-10, shunt TVS |
| CH9143 | BLE/UART/USB |
| BLE2U-C-ANT | C9900146207 |
| MS5351M | MSOP-10, 0x60 |
| TS3USB221 | DFN-10, USB mux |
| **CUI SJ-43516-SMT-TR** | **TRRS jack, C4992780** |
| **R_SHUNT1 (OCP shunt)** | **50 mΩ 1% 2512, C346860** |
| **R_ILIM1** | **9.53 kΩ 1% 0402, C2493365 candidate (0.1% part; any 1% works)** |

### 20.2 Considered and rejected

| Component | Reason |
| :--- | :--- |
| PE4259, HMC194A, PIN diodes, relays | Wrong for 7.83 Ω node. |
| BGS12SN6 | 1 W max. |
| FST3253 | 4.0 V min. |
| Passive RC anti-alias | Fails 66.5 dB target. |
| TS922 for anti-alias | 15 nV/√Hz. |
| STM32L451, F4, H7, RP2040 | Missing dual ADC or overkill. |
| CP2102N | CH9143 carries USB. |
| EPC2019, EPC2112, IGC090S20S1 | Wrong Coss or freq. |
| SK6053 LDO | 62% efficient. |
| Amphenol ACJM-PHOP | 6.35 mm mono. |

---

## §21 ESTIMATED

| Item | Value |
| :--- | :--- |
| PA output | 1.00 W (20m) / 1.10 W (40m) |
| PA drain efficiency | 93.6% |
| PA system efficiency | 93.2% |
| PA system (bench) | 80–82% |
| PA DC input | 1.14–1.25 W |
| Envelope buck input | 1.51–1.62 W |
| RX VBUS power | ~175 mW |
| Overall VBUS-to-RF | ~66% |
| Image rejection | ~50 dB |

---

## §22 OUT OF SCOPE

### 22.1 Application scope

Antenna selection. Host UI. Host FEC/protocol. 80/160 m. On-device waterfall/UI (deferred). Battery/portable. USB PD. Runtime current-tier adaptation.

### 22.2 Mode scope

WSPR-15, FST4W-900/-1800 (require TCXO). DMR, D-STAR, YSF, P25 (not HF). VARA HF (proprietary). WEFAX, SSTV. Opus/PCM (no codec).

### 22.3 Rejected hardware features

| Feature | Reason rejected |
| :--- | :--- |
| TCXO for 25 MHz reference | WSPR-15 and FST4W-900/-1800 out of scope. |
| 10 MHz external reference input | Lab-instrument feature. |
| Forward power tap | Pf known from A[n] × PA calibration. |
| PA temperature sensor | GaN R_ds(on) has positive tempco. |
| VBUS voltage sense (ADC) | TPS259535 handles OVP/UVLO. |
| 3.1 V rail sense (ADC) | Cannot sense the rail that provides the ADC reference. |
| BLE antenna π-match | BLE2U-C-ANT has onboard antenna. |
| Startup/shutdown mute | Cosmetic. Can be added in firmware. |
| I/Q DC offset hardware trim | Differential I/Q cancels most zero-IF DC offset. |
| I/Q gain balance hardware trim | Software calibration reaches 60 dB. |
| Shield cans for PA and PLL | 14 MHz wavelength = 21 m. Conducted paths handled by §18. |
| Hardware TX timeout watchdog | TPS259535 faults at 600 mA. |

### 22.4 Rejected component choices

See §20.2.

### 22.5 Deferred coupler options

The SWR coupler is deferred to a future revision. Antenna port on this board is direct. Future options:

1. **Resistive Wheatstone bridge** — three 50 Ω 0.1% resistors. No magnetics. Broadband. Smallest footprint.
2. **Tandem match** — two small binocular/toroid cores (e.g., FT37-43). Standard QRP bridge. Needs winding.
3. **Stockton bridge** — one toroid, three resistors. Better directivity than tandem match.
4. **Monimatch** — PCB trace coupler or air-wound. Very lossy, zero-cost.
5. **Inferred SWR (no coupler)** — calculate from PA drain voltage/current via existing R_DD1/R_DA1 drain detector.

### 22.6 Future extensions

On-device display/waterfall/UI deferred. If implemented: 128×64 mono OLED (1 KB framebuffer) is the only display that coexists with Tier 4 (~200 KB) in 256 KB SRAM.

---

## §23 PRE-LAYOUT DECISIONS & BLOCKERS

**Layout is unblocked.** Remaining BOM-freeze items:

| # | Item | Status |
| :--- | :--- | :--- |
| 1 | Anti-alias final values | **FROZEN** (`Opt. single (any)` per `Unified.py`, §5.7/§8.3) |
| 2 | OLED module selection | **FROZEN** (`0.96"` SSD1306/SSD1315 or `1.3"` SH1106 `128×64` I²C OLED via `J_OLED` `1×4 2.54 mm` `C2691448`: `1=GND, 2=3V1, 3=SDA, 4=SCL`) |
| 3 | TRRS LCSC | C4992780 verified |
| 4 | R_UV2 (383k 1%) LCSC | **FROZEN** (standard E96 1% in stock) |
| 5 | Band-specific passives | **FROZEN** (`T1_A` PA + `JA2GQP_MR_1C` per `Unified.py`, §9.2) |

---

## §24 UNDECIDED

All Rev 40M/40N hardware blockers are resolved. (`BLE2U-C-ANT` selected in Rev 40M; `USART1` multi-source contention resolved in Rev 40N via `R_BLE_UART1 = 1 kΩ` + `D_uart` BAT54 wired-AND isolation per §14.4.)

## §25 BRING-UP MONITOR

A standalone firmware image that runs from reset. No RTOS, no DSP. Polled UART dispatch on a 3-pin debug UART. Full peripheral ownership.

**Commands:** `peek`, `poke`, `i2c`, `pll`, `adc`, `pwm`, `tr`, `pa`, `mic`, `dsp`, `czt`, `oled test`, `enc read`. RAM load capable.

### 25.1 Flashing and programming paths

| Path | Hardware | Notes |
| :--- | :--- | :--- |
| **Path 1 (SWD)** | J_SWD1. ST-Link/J-Link | Flash, debug, live memory access |
| **Path 2 (UART bootloader)** | J_UART1. Pull TP_BOOT0 (BOOT0) HIGH at reset | Use STM32CubeProgrammer over USART1 (PA9/PA10) |
| **Path 3 (USB DFU)** | J_USB1. Pull TP_BOOT0 (BOOT0) HIGH at reset | U_USB_MUX1 routes D+/D− to PA11/PA12. `R_SEL_SERIES1` forces `SEL` high through BOOT0. Enumerates as STM32 DFU device. |

### 25.2 Access points

SWD, UART, USB, I²C, I/Q, TRRS, Key jack, OLED, VREF.

---

## §26 TEST EQUIPMENT AND PROCEDURES

### 26.1 Equipment

| Item | Notes |
| :--- | :--- |
| U.FL→SMA pigtail, 100 mm | Matches J_ANT1 |
| SMA 10 dB attenuator, ≥2 W | With 50 Ω scope input |
| BNC 50 Ω feedthrough terminator, 1 W | With 1 MΩ scope input |
| SMA–BNC 50 Ω coax, 0.5 m | Short |
| SMA male–male adapter | For V1 SMA |
| Hot-air rework station | V1 assembly and rework |
| 60 W temperature-controlled iron + flux | V1 THT + tack-down |
| CTIA headset | Audio/mic testing |
| J_KEY1 paperclip key | CW testing |

### 26.2 Procedures

- I/Q gain and phase calibration (60 dB image rejection target)
- DC offset calibration
- PLL frequency calibration
- Pout calibration (uses A[n] × calibration; no forward tap)
- Anti-alias filter response verification (must meet 66.5 dB @ 188 kHz)
- Power rail verification (VBUS, 5V, 3.1V, VPA)
- PLL lock verification
- PA operation on dummy load
- T/R switch timing (break-before-make)
- Antenna ESD verification (D_ANT1 clamp voltage)
- TRRS speaker/headphone switching verification
- Mic bias and PDM path verification
- CW FSK keying verification
- **Envelope feedback verification:** inverted PWM 100% duty → VPA ≈ 0.05 V; 0% duty → VPA ≈ 4.82 V. If this does not track, the R_FB_TOP1/R_FB_BOT1/R_ENV1 network is wrong.
- **U_EFUSE1 eFuse verification:** 600 mA latch-off, UVLO at ~4.3 V, dVdt-limited inrush.
- **U_USB_MUX1.SEL verification:** at TP_BOOT0 high, USB enumerates as MCU DFU; at TP_BOOT0 low, USB enumerates as BLE CDC.
- FCC Part 97 compliance test plan

---

## §27 LAYOUT PREREQUISITES

| # | Item | Status |
| :--- | :--- | :--- |
| 1 | Universal cell chain footprint (`ja2gqp_pure` 0-jumper 5-element / `unified_cell` 5-cell) | Layout |
| 2 | Tayloe cap placement (2.2/4.4 nF C0G ±1%, same reel) | Layout |
| 3 | Symmetric `U_AA_OPAMP` high-Z input routing over `L2 GND` (`192 kHz` baseband) | Layout |
| 4 | T/R MOSFET placement near N_LPF | Layout |
| 5 | Interlock inverter placement | Layout |
| 6 | Gate driver & bypass (`U_GATE_DRV`, `R_g_pa`, `C_GD1` ≤ 4.5 mm from `U_PA`; `C_PA_HF`/`C_PA_D` ≤ 5.0 mm from `L_choke`) | Layout |
| 7 | Anti-alias OPA2320 near ADC pins | Layout |
| 8 | All bypass caps (40+) at IC pins | Layout |
| 9 | EPC2037 thermal vias under BGA | Datasheet land pattern |
| 10 | T/R MOSFET gate traces away from RF | Layout |
| 11 | 100 kΩ pull-down on GPIO_TR near MCU | Layout |
| 12 | Universal cell pads sized for 1812/2220 | Layout |
| 13 | RX BPF pads sized for 1812/1206 | Layout |
| 14 | VREF divider and bypass near OPA2320 | Layout |
| 15 | Antenna ESD (D_ant) adjacent to J_ANT | Layout |
| 16 | Antenna DC block (C_dc) between LPF_OUT and J_ANT | Layout |
| 17 | Board outline 85.6×54.0 mm (ID-1 EC-card) | Layout |
| 18 | 4× M3 mounting holes, one per corner | Layout |
| 19 | TRRS jack at board edge, THT peg holes | Layout |
| 26 | **Cross-layer keepout on `L1` above `L4` THT connector pins & USB-C shield tabs (`J_USB`, `J_TRRS`, `J_SWD`, `J_UART`, `J_UI`, `J_KEY`)** | Layout |
| 20 | No coupler pads (deferred) | Layout |
| 21 | J_KEY key jack and CW buttons placement | Layout |
| 22 | **U_BUCK_ENV envelope feedback components (R_fb_top, R_fb_bot, R_env) near U_BUCK_ENV FB pin** | Layout |
| 23 | **R_sel_series near U_USB_MUX, connected to BOOT0_PIN** | Layout |
| 24 | **U_EFUSE config components (R_ILIM, R_UV1, R_UV2, C_DVDT) near U_EFUSE** | Layout |
| 25 | **Audio RC filter (R_AUD1/C_AUD_P1, R_AUD2/C_AUD_P2) near U_AUD_AMP** | Layout |

---

## §28 GLOSSARY

**ADC** — Analog-to-digital converter. Converts an analog voltage to a digital number.

**ADF1** — Audio Digital Filter 1 (STM32U3 PDM interface). Hardware that decodes the PDM stream from the MEMS microphone.

**AM-PM** — Amplitude-to-phase conversion. A distortion mechanism in which the PA's phase shifts as its amplitude changes. The polar modulation scheme compensates for this.

**BLE** — Bluetooth Low Energy. A low-power wireless protocol used for host communication.

**BPF** — Band-pass filter. A filter that passes a band of frequencies and rejects others.

**CH9143** — WCH BLE/UART/USB transceiver. The chip inside the BLE2U-C-ANT module.

**CIC** — Cascaded Integrator-Comb filter. A hardware-efficient decimation filter.

**Class E** — A switching RF amplifier class that uses a resonant load network to shape the drain voltage/current waveforms so they never overlap. High efficiency (theoretically 100%, practically 93%+).

**Codec2** — A low-bitrate voice codec used by FreeDV.

**CTIA** — A standard TRRS wiring convention: Tip = Left audio, Ring1 = Right audio, Ring2 = Ground, Sleeve = Microphone.

**EER** — Envelope Elimination and Restoration. A polar modulation technique in which the PA is driven at constant amplitude and the envelope is applied to the drain supply. This design uses EER.

**EPC2037** — A GaN HEMT (gallium nitride high-electron-mobility transistor), 100 V, 1.7 A, BGA-4. The PA device.

**FEC** — Forward error correction. Redundant data added to a transmission so the receiver can correct errors.

**FT8 / FT4** — Digital modes using 8-GFSK modulation and LDPC(174,91) FEC. FT8 is 50 Hz bandwidth, 15 s per transmission. FT4 is 83 Hz, 7.5 s.

**GaN** — Gallium nitride. A wide-bandgap semiconductor with high electron mobility, used for high-efficiency RF power devices.

**I/Q** — In-phase and quadrature. Two baseband signals 90° apart that together describe an RF signal's amplitude and phase.

**IRLML6344** — An N-channel MOSFET, SOT-23, 30 V, 5 A, 50 mΩ. Used in the T/R switch.

**MS5351M** — A fractional-N PLL clock generator with 3 outputs and 7-bit phase control. Used for the LO and PA gate drive.

**N_BPF_IN** — The RX BPF input node, Q_RX2 drain, 7.83 Ω in RX.

**N_LPF** — The LPF input (7.83 Ω side), shared by TX and RX paths.

**N_TANK_OUT** — The Class-E tank output node, Q_TX source, 7.83 Ω in TX.

**ODE** — Ordinary differential equation. The Class-E operating point was solved numerically (not just from the closed-form Sokal equations) to account for finite R_on and Q_L.

**OPA2320** — A low-noise (5.5 nV/√Hz), rail-to-rail I/O op-amp. Used in the anti-alias filter.

**PA** — Power amplifier. The final RF amplifier stage.

**PDM** — Pulse-density modulation. A 1-bit digital audio format used by MEMS microphones.

**PLL** — Phase-locked loop. A frequency synthesizer that generates a stable output frequency from a reference crystal.

**PWM** — Pulse-width modulation. A digital technique for encoding an analog value as the duty cycle of a square wave.

**Q65** — A Q-ary RA(65,15) FEC digital mode.

**RX** — Receive.

**Sallen-Key** — An active filter topology using one op-amp and two capacitors per 2-pole section.

**SSB** — Single sideband. The standard voice mode on HF.

**T/R** — Transmit/receive.

**Tayloe detector** — A quadrature sampling detector (QSD) that uses a 4-phase LO and sampling capacitors to produce differential I/Q baseband outputs.

**Tier** — A classification of digital-mode algorithms by computational cost.

**TLV62569** — A TI buck converter used as the envelope modulator.

**TLV3201** — A fast comparator (40 ns) used for PA overcurrent protection.

**TRRS** — Tip-Ring-Ring-Sleeve. A 4-conductor audio jack.

**TS922** — An ST dual op-amp, rail-to-rail I/O. Used as the audio buffer.

**TX** — Transmit.

**SY8088AAC** — A 1.5 MHz, 1.0 A synchronous buck converter (`C79313`) for the 3.1 V logic rail.

**Universal Cell Chain** — A 5-cell configurable LPF/matching network that accepts two topologies (`JA2GQP`, `4Element`; `LMATCH` deselected).

**VREF** — 1.55 V mid-rail reference from the RAIL divider, buffered by C_vref. Biases the anti-alias filter inputs.

**74CBTLV3253** — A low-voltage dual 4:1 mux. Used as the Tayloe mixer.

**74AHCT1G125** — A 5 V logic buffer with TTL-compatible inputs. Used for the EPC2037 gate drive.

**74LVC1G04** — An inverter. Used in the T/R interlock.

---

# §29 NETWORK FILES — Complete

The pin-level netlist files on disk (`src/trx_v4_ja2gqp_pure.toml` and `src/trx_v4_unified_cell.toml`) are **authoritative for V4 connectivity** (`src/v1.net` is derived from V4 by prefix substitution). V1.net is generated from V4.net by prefix substitution. The two `.dot` files are block diagrams for human review only; they do not generate BOM or CPL.

---

## 29.1 Inventory

| # | File | Purpose | Level | Authority |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `src/trx_v4_ja2gqp_pure.toml` / `src/trx_v4_unified_cell.toml` | Production netlists on disk | pin-level | **Authoritative SSOT for V4 connectivity** |
| 2 | `src/v1.net` | Validation netlist | pin-level | Generated from V4.net |
| 3 | `V4.dot` | Production block diagram | chip-level | Human review only |
| 4 | `V1.dot` | Validation block diagram | chip-level | Human review only |

**Rules:**
- Any discrepancy between a netlist and a dot file is resolved in favor of the netlist.
- BOM and CPL are generated from the netlists, never from the dot files.
- Bypass capacitors (§8.4) are omitted from the netlists for readability. They connect between the relevant supply rail and GND at the IC pin, per §8.4.
- Every pin appears in exactly one net using `<REF>.<PIN>(<SIGNAL>)` syntax (e.g., `U_BLE1.5(VCC)` on `RAIL`, isolated from `PLL_VDD`). No net aliases in `GND`.

---

## 29.2 V4.net — Complete Pin-Level Netlist

*(Canonical V4 pin-level netlists extracted to `src/trx_v4_ja2gqp_pure.toml` and `src/trx_v4_unified_cell.toml`)*

---

## 29.3 V1.net — Complete Pin-Level Netlist

V1.net is generated from V4.net by the following mechanical substitutions. It is functionally identical; only the package designators change.

**Substitution rules:**
1. `U1.` → `U1A.` for all MCU pin references (UFQFPN48 → DIP-48 adapter).
2. `U2.` → `U2A.` for the MS5351M (MSOP-10 → DIP-10 adapter).
3. `U4.` remains `U4` but the part changes to `SN74CBTLV3253D` (SOIC-16, direct hand-solder).
4. `U5.` remains `U5` but the EPC2037 is reflowed onto a BGA-4→DIP-4 carrier.
5. `U7.`, `U8.`, `U10.`, `U11.`, `U12.`, `U13.`, `U15.` → `U7A.` … `U15A.` (DIP adapters).
6. `U3.`, `U9.`, `U14.`, `U16.` → unchanged (module or DIP package already).
7. **`J1.` → `J1A.` (USB-C 16-pin, same part as V4).** Micro-B and 2-pin removed in Rev 40M.
8. `J5.` → `J5A.` (SMA THT instead of U.FL).
9. All passives, RF band parts, and pin numbers within a substituted package are unchanged; only the package designator and, where the adapter adds or reorders pins, the pin numbers according to the adapter datasheet.

*(Canonical V1 pin-level netlist extracted to `src/v1.net`)*

---
**End of §29. End of Rev 40N.**

## §32 3-Pad Capacitive Thumb Keyer & Knob-Free UI Navigation

* **Hardware (`PAD_DIT1`, `PAD_KEY1`, `PAD_DAH1` + Parallel `J_KEY1`):**
  * Three `11.0 x 9.5 mm` solder-mask-covered `B.Cu` copper touch pads (`DNP`, zero mechanical switches) sit along the South thumb edge (`spacing_mm = 14.0`): **Left = `PAD_DIT1`** (`PB5`, pin 41), **Center = `PAD_KEY1`** (`PC15`, pin 4), **Right = `PAD_DAH1`** (`PA15`, pin 38), each with a `1 MΩ` bleed resistor (`R_TD1`, `R_TK1`, `R_TA1`).
  * `J_KEY1` (`3.5 mm` stereo jack) remains wired in parallel via `1 kΩ` series isolation resistors (`R_KEY_DIT1`, `R_KEY_DAH1`) so external straight keys and mechanical twin-paddles work simultaneously.
* **Operating & UI Controls (Zero Mode-Switching Needed for Straight Key vs. Paddle):**
  * **VFO / RX-TX Mode:** `PAD_DIT1` = automatic dot, `PAD_DAH1` = automatic dash (squeeze = iambic CW), and **`PAD_KEY1` (center)** = direct manual straight key (TX keyed for exact thumb-hold duration).
  * **Menu / Parameter Mode (hold `PAD_KEY1` `> 600 ms` to toggle Menu / VFO):** `PAD_DIT1` = **Left / Down**, `PAD_DAH1` = **Right / Up**, `PAD_KEY1` = **Select / Confirm** (double-tap `PAD_KEY1` = **Back**).
