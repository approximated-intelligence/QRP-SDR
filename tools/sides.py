import collections
import sys

import pcbnew

b = pcbnew.LoadBoard(sys.argv[1])
pads = collections.defaultdict(set)
for fp in b.GetFootprints():
    side = "top" if fp.GetLayer() == pcbnew.F_Cu else "bottom"
    for p in fp.Pads():
        if p.GetNetname():
            pads[p.GetNetname()].add((side, fp.GetReference()))
trk = collections.defaultdict(collections.Counter)
vias = collections.Counter()
for t in b.GetTracks():
    if t.Type() == pcbnew.PCB_VIA_T:
        vias[t.GetNetname()] += 1
    else:
        trk[t.GetNetname()][b.GetLayerName(t.GetLayer())] += 1
layers = collections.Counter()
for n, c in trk.items():
    layers.update(c)
print("tracks per layer:", dict(layers), flush=True)
print("nets with pads on both sides:", flush=True)
for n, s in sorted(pads.items()):
    sides = {x for x, _ in s}
    if len(sides) == 2:
        print(
            f"  {n}: top {sorted((r for x, r in s if x == 'top'))} | bottom {sorted((r for x, r in s if x == 'bottom'))} | vias {vias[n]}",
            flush=True,
        )
if len(sys.argv) > 2:
    print("nets routed on both outer layers (side change by via):", flush=True)
    for n, c in sorted(trk.items()):
        if c["F.Cu"] and c["B.Cu"]:
            print(f"  {n}: F {c['F.Cu']} B {c['B.Cu']} vias {vias[n]}", flush=True)
