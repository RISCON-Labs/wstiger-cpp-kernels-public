#!/usr/bin/env python3
"""Developer helper: run every built ws_bench_* binary on one problem and print a compact table.
Usage: quick_table.py <bench_dir> key=value ...   (arguments are passed to every binary)"""
import json, os, statistics, subprocess, sys

def main():
    bdir = sys.argv[1]
    args = sys.argv[2:]
    rows = []
    for exe in sorted(os.listdir(bdir)):
        if not exe.startswith("ws_bench_"):
            continue
        p = subprocess.run([os.path.join(bdir, exe)] + args, capture_output=True, text=True)
        if p.returncode != 0:
            print(f"{exe}: rc={p.returncode} {p.stderr.strip()[:200]}")
            continue
        for line in p.stdout.splitlines():
            rows.append(json.loads(line))
    if not rows:
        return 1
    base = min((statistics.median(r["times_ns"]) for r in rows if r["lib"].startswith("wstiger_v3")), default=None)
    ref = rows[0]
    print(f"workload=W{ref['workload']} kind={ref['kind']} n={ref['n']} q={ref['q']} samples={ref['samples']} digest={ref['problem_digest']}")
    for r in sorted(rows, key=lambda r: statistics.median(r["times_ns"])):
        med = statistics.median(r["times_ns"])
        rel = med / base if base else float("nan")
        print(f"  {r['lib']:<16} {r['mode']:<11} med {med/1e6:9.3f} ms  min {min(r['times_ns'])/1e6:9.3f}  x{rel:6.2f}  value {r['value']:.12g}  gsum {r['grad_sum']:.12g}  fnv {r['grad_fnv'][:8]}  rev {r.get("reverse_ns",0)/1e6:.3f} nodes {r["tape_nodes"]} entries {r["tape_entries"]}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
