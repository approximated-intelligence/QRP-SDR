#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:-ja2gqp_pure}"
GEN="generated_${VARIANT}"
BOM="src/bom_v4_${VARIANT}.csv"
NET="src/v4_${VARIANT}.net"
PCB="$GEN/TRX_V4.kicad_pcb"
FREEROUTING="${FREEROUTING:-./freerouting-2.6.0-linux-x64/bin/freerouting}"

if [ ! -f "$BOM" ] || [ ! -f "$NET" ]; then
  echo "ERROR: Missing $BOM or $NET (valid variants: ja2gqp_pure, 5cell_hybrid)" >&2
  exit 1
fi

export TRX_OUT_DIR="$GEN"
mkdir -p "$GEN/jlcpcb_out" "$GEN/svg_layers"

echo "=== [$VARIANT] 1. Generating KiCad 9 Schematic, Project & Unplaced PCB ==="
rm -f "$GEN/TRX_V4.kicad_sch" "$GEN/TRX_V4.kicad_pro" "$GEN/TRX_V4.kicad_dru" "$GEN/TRX_V4.kicad_pcb"
uv run python3 tools/generate_kicad_sch.py "$BOM" "$NET"
uv run python3 tools/generate_kicad_pcb.py "$BOM" "$NET"
python3 tools/audit_netlist.py "$GEN" "$BOM" "$NET"

echo "=== [$VARIANT] 2. Running 2-Stage Constrained Placement + Zone Fill ==="
python3 tools/autoplace_pcbnew.py "$PCB"

echo "=== [$VARIANT] 3. Exporting DSN, Running Freerouting & Importing Routed SES ==="
python3 tools/autoroute_pcbnew.py "$PCB" "$FREEROUTING"

echo "=== [$VARIANT] 4. Running KiCad 9 Design Rule Check (DRC) ==="
rm -f "$GEN/drc_report.rpt"
kicad-cli pcb drc --output "$GEN/drc_report.rpt" "$PCB"

echo "=== [$VARIANT] 5. Exporting JLCPCB Gerbers, Drill, CPL & Per-Layer PNGs ==="
find "$GEN/jlcpcb_out" "$GEN/svg_layers" -maxdepth 1 -type f -delete
kicad-cli pcb export gerbers -o "$GEN/jlcpcb_out/" "$PCB"
kicad-cli pcb export drill -o "$GEN/jlcpcb_out/" --format excellon --excellon-units mm --generate-map --map-format gerberx2 "$PCB"
kicad-cli pcb export pos -o "$GEN/jlcpcb_out/CPL_V4.csv" --format csv --units mm --side both --use-drill-file-origin "$PCB"

for LYR in F.Cu In1.Cu In2.Cu B.Cu; do
  SAFE="${LYR//./_}"
  MIRROR=""
  [ "$LYR" = "B.Cu" ] && MIRROR="--mirror"
  kicad-cli pcb export svg --mode-single --exclude-drawing-sheet $MIRROR -o "$GEN/svg_layers/${SAFE}.svg" --layers "${LYR},F.SilkS,B.SilkS,Edge.Cuts" "$PCB"
  inkscape "$GEN/svg_layers/${SAFE}.svg" --export-type=png --export-dpi=300 --export-background=white -o "$GEN/svg_layers/${SAFE}.png" 2>/dev/null || true
done

echo "=== [$VARIANT] 6. Validating JLCPCB Package ==="
python3 tools/check_jlcpcb_package.py "$GEN" "$BOM"
