import json
import math
import sys
from pathlib import Path

import networkx as nx

fps = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
planes = set(sys.argv[2].split(","))


def graph(side, drop=frozenset()):
    G = nx.Graph()
    for f in fps:
        if f["side"] != side:
            continue
        pins = [
            p
            for p in f["pads"]
            if p["net"] and p["net"] not in planes and (p["net"] not in drop)
        ]
        if not pins:
            continue
        pins.sort(key=lambda p: math.atan2(p["y"] - f["y"], p["x"] - f["x"]))
        ids = [f"{f['ref']}.{p['num']}@{i}" for i, p in enumerate(pins)]
        hub = f"H:{f['ref']}"
        for pid, p in zip(ids, pins):
            G.add_edge(hub, pid)
            G.add_edge(pid, f"N:{p['net']}")
        if len(ids) >= 3:
            for a, b in zip(ids, ids[1:] + ids[:1]):
                G.add_edge(a, b)
    return G


for side in ("top", "bottom"):
    G = graph(side)
    ok, _ = nx.check_planarity(G)
    drop = set()
    while not ok:
        ok, cert = nx.check_planarity(G, counterexample=True)
        if ok:
            break
        nets = [n[2:] for n in cert.nodes if n.startswith("N:")]
        deg = {n: G.degree(f"N:{n}") for n in nets}
        pick = min(nets, key=lambda n: (deg[n], n))
        drop.add(pick)
        G = graph(side, frozenset(drop))
        ok, _ = nx.check_planarity(G)
    print(f"{side}: planar after removing {len(drop)} nets: {sorted(drop)}", flush=True)
