# JLCPCB Upload & PCBA Checkout Guide — `{variant}`

## 1. Files in This Bundle (`{out_dir}/UPLOAD/`)
- `TRX_V4_gerbers.zip` — 4-layer Gerbers + Excellon drill file (`85.6 x 54.0 mm`)
- `BOM_V4.csv` — Bill of Materials (`{bom_count}` total rows, `{jlcpcb_stock_count}` in LCSC stock, `{global_count}` Global Sourcing)
- `CPL_V4.csv` — Component Placement List (`{cpl_count}` placed parts, Top + Bottom)
- `HOWTO.md` — This upload & checkout checklist

## 2. PCB Fabrication Settings
- **Layers:** 4 Layers (`JLC04161H-7628` stackup, `1.6 mm` thickness)
- **Dimensions:** `85.6 mm x 54.0 mm` (ID-1 EC-card)
- **Surface Finish:** **ENIG** (required for `U_PA1` 0.4 mm BGA-4 and `U_MCU` 0.5 mm QFN-48)
- **Impedance Control:** Not required (`50 Ω` microstrip widths are already baked into the Gerbers)

## 3. PCBA Assembly & Global Sourcing
1. Enable **PCBA** -> **Both Sides** -> upload `BOM_V4.csv` and `CPL_V4.csv`.
2. In JLCPCB's **BOM Matcher**, select **Global Sourcing** for these {global_count} specialty parts (assembled on the same single PCBA run without consignment shipping):
{global_list}
3. Confirm all remaining `{jlcpcb_stock_count}` Basic/Preferred/Extended parts auto-match their LCSC part numbers.
4. Add order remark: **`Mandatory X-ray inspection for BGA-4 (U_PA EPC2037).`**
5. Open JLCPCB's **3D Viewer** before checkout and visually verify pin-1 rotation on `{pin1_refs}`.
