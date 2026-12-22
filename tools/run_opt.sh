#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 <command> [args...]" >&2
    exit 1
fi

export MKL_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores

unset KMP_AFFINITY GOMP_CPU_AFFINITY

NUMA_INFO=$(python3 - <<'PY'
import os, time

def parse_cpulist(spec: str) -> list[int]:
    out = []
    for part in spec.strip().split(","):
        if "-" in part:
            a, b = map(int, part.split("-", 1))
            out.extend(range(a, b + 1))
        elif part:
            out.append(int(part))
    return out

def phys_only(cpus: list[int]) -> list[int]:
    seen, out = set(), []
    for c in sorted(cpus):
        f = f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"
        first = parse_cpulist(open(f).read())[0] if os.path.exists(f) else c
        if first not in seen:
            seen.add(first)
            out.append(first)
    return out

nodes = {}
ndir = "/sys/devices/system/node"
if os.path.isdir(ndir):
    for e in sorted(os.listdir(ndir)):
        if e.startswith("node") and e[4:].isdigit():
            f = os.path.join(ndir, e, "cpulist")
            if os.path.exists(f):
                cpus = phys_only(parse_cpulist(open(f).read()))
                if cpus:
                    nodes[int(e[4:])] = cpus

if len(nodes) < 2:
    print("")
else:
    def stat():
        d = {}
        for ln in open("/proc/stat"):
            if ln.startswith("cpu") and ln[3:4].isdigit():
                p = ln.split()
                v = list(map(int, p[1:]))
                idle = v[3] + (v[4] if len(v) > 4 else 0)
                d[int(p[0][3:])] = (sum(v) - idle, sum(v))
        return d

    s1 = stat()
    time.sleep(0.2)
    s2 = stat()
    forced = os.environ.get("NUMA_NODE")
    best = int(forced) if forced is not None else min(
        nodes,
        key=lambda n: sum((s2[c][0] - s1[c][0]) / max(s2[c][1] - s1[c][1], 1) for c in nodes[n]) / len(nodes[n]),
    )
    cores = ",".join(map(str, nodes[best]))
    print(f"{best}|{cores}|{len(nodes[best])}")
PY
)

if [[ -n "${NUMA_INFO}" ]] && command -v numactl >/dev/null 2>&1; then
    IFS='|' read -r BEST_NODE PHYS_CORES NTHR <<< "${NUMA_INFO}"
    export _RUNTIME_PINNED=1
    export OMP_NUM_THREADS="${NTHR}"
    export MKL_NUM_THREADS="${NTHR}"
    export OPENBLAS_NUM_THREADS="${NTHR}"
    echo "[run_opt.sh] NUMA node ${BEST_NODE} (phys cores=${PHYS_CORES}, threads=${NTHR})" >&2
    exec numactl --cpunodebind="${BEST_NODE}" --membind="${BEST_NODE}" taskset -c "${PHYS_CORES}" "$@"
else
    exec "$@"
fi
