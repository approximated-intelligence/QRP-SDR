LIBRARY := $(wildcard src/library/parts/*.py src/library/blocks/*.py)
FREEROUTING ?= ./third_party/freerouting-2.6.0-linux-x64/bin/freerouting

.PHONY: all kicad10-audit resolve-bom verify-bom spice-verify ja2gqp_pure unified_cell clean code-audit design-audit
.SECONDARY:

all: ja2gqp_pure unified_cell

code-audit: generated/code_audit.md

generated/code_audit.md: tools/*.py Makefile
	mkdir -p generated
	uv run python3 tools/code_audit.py --out-md $@
design-audit: generated_ja2gqp_pure/design_audit.md generated_unified_cell/design_audit.md

generated_%/design_audit.md: src/trx_v4_%.py src/trx_v4_base.py $(LIBRARY) tools/design_audit.py Makefile
	mkdir -p generated_$*
	uv run python3 tools/design_audit.py --design $< --out-md $@

kicad10-audit: generated_ja2gqp_pure/kicad10_audit.md generated_unified_cell/kicad10_audit.md

resolve-bom: third_party/jlcpcb-parts-database/db_build/jlcpcb-components.sqlite3 src/trx_v4_ja2gqp_pure.py src/trx_v4_unified_cell.py tools/resolve_lcsc_parts.py Makefile
	uv run python3 tools/resolve_lcsc_parts.py

verify-bom: generated_ja2gqp_pure/lcsc_bom_verification.md generated_unified_cell/lcsc_bom_verification.md

spice-verify: generated_ja2gqp_pure/spice_report.md generated_unified_cell/spice_report.md

ja2gqp_pure: generated_ja2gqp_pure/TRX_V4.svg generated_ja2gqp_pure/placed_renders/top.png generated_ja2gqp_pure/placed_renders/bottom.png generated_ja2gqp_pure/renders/top.png generated_ja2gqp_pure/renders/bottom.png generated_ja2gqp_pure/UPLOAD/TRX_V4_gerbers.zip generated_ja2gqp_pure/UPLOAD/BOM_V4.csv generated_ja2gqp_pure/UPLOAD/CPL_V4.csv generated_ja2gqp_pure/UPLOAD/HOWTO.md generated_ja2gqp_pure/svg_layers/F_Cu.svg generated_ja2gqp_pure/svg_layers/In1_Cu.svg generated_ja2gqp_pure/svg_layers/In2_Cu.svg generated_ja2gqp_pure/svg_layers/B_Cu.svg

unified_cell: generated_unified_cell/TRX_V4.svg generated_unified_cell/placed_renders/top.png generated_unified_cell/placed_renders/bottom.png generated_unified_cell/renders/top.png generated_unified_cell/renders/bottom.png generated_unified_cell/UPLOAD/TRX_V4_gerbers.zip generated_unified_cell/UPLOAD/BOM_V4.csv generated_unified_cell/UPLOAD/CPL_V4.csv generated_unified_cell/UPLOAD/HOWTO.md generated_unified_cell/svg_layers/F_Cu.svg generated_unified_cell/svg_layers/In1_Cu.svg generated_unified_cell/svg_layers/In2_Cu.svg generated_unified_cell/svg_layers/B_Cu.svg

generated_%/kicad10_audit.md: generated/code_audit.md generated_%/design_audit.md Makefile
	mkdir -p generated_$*
	cat generated/code_audit.md generated_$*/design_audit.md > $@

generated_%/lcsc_bom_verification.md: src/trx_v4_%.py src/trx_v4_base.py $(LIBRARY) tools/verify_lcsc_bom.py Makefile
	mkdir -p generated_$*
	uv run python3 tools/verify_lcsc_bom.py --design $< --report $@

generated_%/TRX_V4.kicad_sch generated_%/TRX_V4.kicad_pro generated_%/TRX_V4.kicad_dru: generated_%/kicad10_audit.md src/trx_v4_%.py src/trx_v4_base.py $(LIBRARY) tools/generate_kicad_sch.py tools/generate_kicad_pcb.py Makefile
	mkdir -p generated_$*
	uv run python3 tools/generate_kicad_sch.py --design src/trx_v4_$*.py --out-dir generated_$*

generated_%/TRX_V4.svg: generated_%/TRX_V4.kicad_sch Makefile
	WXTRACE=KICAD_SEXPR,KICAD_SCH kicad-cli sch export svg -o generated_$* $<

generated_%/TRX_V4.cir: generated_%/TRX_V4.kicad_sch Makefile
	WXTRACE=KICAD_SEXPR,KICAD_SCH kicad-cli sch export netlist --format spice --output $@ $<

generated_%/spice_report.md: generated_%/TRX_V4.cir tools/spice_verify.py Makefile
	uv run python3 tools/spice_verify.py --netlist $< > $@

generated_%/erc_report.rpt: generated_%/TRX_V4.kicad_sch generated_%/TRX_V4.kicad_pro Makefile
	WXTRACE=KICAD_SEXPR,KICAD_SCH kicad-cli sch erc --severity-all --exit-code-violations --output $@ $< 2>generated_$*/erc_stderr.log
	! grep -Eiq '(error|warning|parse|deprecated|invalid)' generated_$*/erc_stderr.log

generated_%/TRX_V4_staged.kicad_pcb: generated_%/kicad10_audit.md src/trx_v4_%.py src/trx_v4_base.py $(LIBRARY) tools/generate_kicad_pcb.py tools/sexpr.py Makefile
	mkdir -p generated_$*
	uv run python3 tools/generate_kicad_pcb.py --design src/trx_v4_$*.py --out-board $@

generated_%/pinout_audit.md: generated_%/TRX_V4_staged.kicad_pcb generated_%/lcsc_bom_verification.md src/trx_v4_%.py src/trx_v4_base.py $(LIBRARY) tools/audit_netlist.py tools/sexpr.py Makefile
	uv run python3 tools/audit_netlist.py --gen-dir generated_$* --design src/trx_v4_$*.py --board $<

generated_%/TRX_V4_placed.kicad_pcb: generated_%/TRX_V4_staged.kicad_pcb generated_%/pinout_audit.md src/trx_v4_%.py src/trx_v4_base.py $(LIBRARY) tools/autoplace_pcbnew.py Makefile
	uv run python3 tools/autoplace_pcbnew.py --in-board $< --out-board $@ --design src/trx_v4_$*.py

generated_%/placed_renders/top.png: generated_%/TRX_V4_placed.kicad_pcb Makefile
	mkdir -p generated_$*/placed_renders
	kicad-cli pcb render --side top --quality basic --zoom 1.58 --width 2400 --height 1520 -o $@ $<

generated_%/placed_renders/bottom.png: generated_%/TRX_V4_placed.kicad_pcb Makefile
	mkdir -p generated_$*/placed_renders
	kicad-cli pcb render --side bottom --quality basic --zoom 1.58 --width 2400 --height 1520 -o $@ $<

generated_%/TRX_V4.dsn: generated_%/TRX_V4_placed.kicad_pcb src/trx_v4_%.py src/trx_v4_base.py $(LIBRARY) tools/autoroute_pcbnew.py tools/sexpr.py Makefile
	uv run python3 tools/autoroute_pcbnew.py dsn --in-board $< --out-dsn $@ --design src/trx_v4_$*.py

generated_%/TRX_V4.ses: generated_%/TRX_V4.dsn Makefile
	rm -f $@
	$(FREEROUTING) -de $< -do $@ --gui.enabled=false --router.fanout.enabled=false --router.autorouter.max_passes=12 --router.optimizer.enabled=true --router.optimizer.max_passes=2
	test -s $@

generated_%/TRX_V4.kicad_pcb: generated_%/TRX_V4_placed.kicad_pcb generated_%/TRX_V4.ses generated_%/TRX_V4.kicad_pro generated_%/TRX_V4.kicad_dru tools/autoroute_pcbnew.py Makefile
	uv run python3 tools/autoroute_pcbnew.py import --in-board $< --in-ses generated_$*/TRX_V4.ses --out-board $@ --design src/trx_v4_$*.py

generated_%/renders/top.png: generated_%/TRX_V4.kicad_pcb Makefile
	mkdir -p generated_$*/renders
	kicad-cli pcb render --side top --quality basic --zoom 1.58 --width 2400 --height 1520 -o $@ $<

generated_%/renders/bottom.png: generated_%/TRX_V4.kicad_pcb Makefile
	mkdir -p generated_$*/renders
	kicad-cli pcb render --side bottom --quality basic --zoom 1.58 --width 2400 --height 1520 -o $@ $<

generated_%/drc_report.rpt: generated_%/TRX_V4.kicad_pcb generated_%/TRX_V4.kicad_pro generated_%/TRX_V4.kicad_dru Makefile
	kicad-cli pcb drc --severity-all --output $@ $< 2>generated_$*/drc_stderr.log
	! grep -Eiq '(error|parse|custom design rules|deprecated|invalid)' generated_$*/drc_stderr.log

generated_%/jlcpcb_out/TRX_V4-F_Cu.gtl: generated_%/TRX_V4.kicad_pcb Makefile
	mkdir -p generated_$*/jlcpcb_out
	kicad-cli pcb export gerbers -o generated_$*/jlcpcb_out/ $<

generated_%/jlcpcb_out/TRX_V4.drl: generated_%/TRX_V4.kicad_pcb Makefile
	mkdir -p generated_$*/jlcpcb_out
	kicad-cli pcb export drill -o generated_$*/jlcpcb_out/ --format excellon --excellon-units mm --generate-map --map-format gerberx2 $<

generated_%/jlcpcb_out/CPL_V4.csv: generated_%/TRX_V4.kicad_pcb Makefile
	mkdir -p generated_$*/jlcpcb_out
	kicad-cli pcb export pos -o $@ --format csv --units mm --side both --use-drill-file-origin $<

generated_%/svg_layers/F_Cu.svg: generated_%/TRX_V4.kicad_pcb Makefile
	mkdir -p generated_$*/svg_layers
	kicad-cli pcb export svg --mode-single --exclude-drawing-sheet -o $@ --layers "F.Cu,F.SilkS,B.SilkS,Edge.Cuts" $<

generated_%/svg_layers/In1_Cu.svg: generated_%/TRX_V4.kicad_pcb Makefile
	mkdir -p generated_$*/svg_layers
	kicad-cli pcb export svg --mode-single --exclude-drawing-sheet -o $@ --layers "In1.Cu,F.SilkS,B.SilkS,Edge.Cuts" $<

generated_%/svg_layers/In2_Cu.svg: generated_%/TRX_V4.kicad_pcb Makefile
	mkdir -p generated_$*/svg_layers
	kicad-cli pcb export svg --mode-single --exclude-drawing-sheet -o $@ --layers "In2.Cu,F.SilkS,B.SilkS,Edge.Cuts" $<

generated_%/svg_layers/B_Cu.svg: generated_%/TRX_V4.kicad_pcb Makefile
	mkdir -p generated_$*/svg_layers
	kicad-cli pcb export svg --mode-single --exclude-drawing-sheet --mirror -o $@ --layers "B.Cu,F.SilkS,B.SilkS,Edge.Cuts" $<

generated_%/jlcpcb_package_check.md: generated_%/spice_report.md generated_%/erc_report.rpt generated_%/drc_report.rpt generated_%/jlcpcb_out/TRX_V4-F_Cu.gtl generated_%/jlcpcb_out/TRX_V4.drl generated_%/jlcpcb_out/CPL_V4.csv src/trx_v4_%.py src/trx_v4_base.py $(LIBRARY) tools/check_jlcpcb_package.py tools/sexpr.py Makefile
	uv run python3 tools/check_jlcpcb_package.py --gen-dir generated_$* --design src/trx_v4_$*.py > $@

generated_%/UPLOAD/BOM_V4.csv: generated_%/jlcpcb_package_check.md src/trx_v4_%.py src/trx_v4_base.py $(LIBRARY) Makefile
	mkdir -p generated_$*/UPLOAD
	uv run python3 -c 'import sys; from pathlib import Path; sys.path.insert(0, "tools"); from ssot import export_bom_csv; export_bom_csv(Path(sys.argv[1]), Path(sys.argv[2]))' src/trx_v4_$*.py $@

generated_%/UPLOAD/CPL_V4.csv: generated_%/jlcpcb_package_check.md generated_%/jlcpcb_out/CPL_V4.csv Makefile
	mkdir -p generated_$*/UPLOAD
	cp generated_$*/jlcpcb_out/CPL_V4.csv $@

generated_%/UPLOAD/HOWTO.md: generated_%/jlcpcb_package_check.md src/trx_v4_%.py src/trx_v4_base.py $(LIBRARY) src/UPLOAD_HOWTO.md.tpl tools/generate_upload_howto.py Makefile
	uv run python3 tools/generate_upload_howto.py --gen-dir generated_$* --design src/trx_v4_$*.py

generated_%/UPLOAD/TRX_V4_gerbers.zip: generated_%/jlcpcb_package_check.md generated_%/jlcpcb_out/TRX_V4-F_Cu.gtl generated_%/jlcpcb_out/TRX_V4.drl tools/pack_gerbers.py Makefile
	uv run python3 tools/pack_gerbers.py --out-zip $@ --jlcpcb-dir generated_$*/jlcpcb_out

clean:
	rm -rf generated generated_ja2gqp_pure generated_unified_cell
