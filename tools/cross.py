import collections
import itertools
import math
import sys

import pcbnew

b = pcbnew.LoadBoard(sys.argv[1])
skip = set(sys.argv[2].split(","))
pts = collections.defaultdict(lambda: collections.defaultdict(list))
for fp in b.GetFootprints():
    side = "top" if fp.GetLayer() == pcbnew.F_Cu else "bottom"
    for p in fp.Pads():
        n = p.GetNetname()
        if n and n not in skip:
            q = p.GetPosition()
            pts[side][n].append((pcbnew.ToMM(q.x), pcbnew.ToMM(q.y), fp.GetReference()))


def mst(P):
    if len(P) < 2:
        return []
    inn = {0}
    e = []
    while len(inn) < len(P):
        _d, i, j = min(
            (math.dist(P[i][:2], P[j][:2]), i, j)
            for i in inn
            for j in range(len(P))
            if j not in inn
        )
        inn.add(j)
        e.append((P[i], P[j]))
    return e


def cross(a, b, c, d):

    def o(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    if {a[:2], b[:2]} & {c[:2], d[:2]}:
        return False
    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0


for side in ("top", "bottom"):
    segs = [(n, e) for n, P in pts[side].items() for e in mst(P)]
    pairs = collections.Counter()
    tot = 0
    for (n1, (a, bb)), (n2, (c, d)) in itertools.combinations(segs, 2):
        if n1 != n2 and cross(a, bb, c, d):
            tot += 1
            pairs[tuple(sorted((n1, n2)))] += 1
    per = collections.Counter()
    for (x, y), k in pairs.items():
        per[x] += k
        per[y] += k
    print(
        f"{side}: {len(pts[side])} nets, {len(segs)} connections, {tot} crossings",
        flush=True,
    )
    print(
        "  most involved:",
        ", ".join((f"{n} {k}" for n, k in per.most_common(15))),
        flush=True,
    )
