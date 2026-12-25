#!/usr/bin/env python3
"""Developer helper: best-mode median time per library on one problem, as ratios to wstiger_v3."""
import json, os, statistics, subprocess, sys
bdir, args = sys.argv[1], sys.argv[2:]
libs = {}
for exe in sorted(os.listdir(bdir)):
    if not exe.startswith("ws_bench_"): continue
    p = subprocess.run([os.path.join(bdir, exe)] + args, capture_output=True, text=True)
    if p.returncode != 0:
        print(f"{exe}: rc={p.returncode} {p.stderr.strip()[:120]}"); continue
    for line in p.stdout.splitlines():
        r = json.loads(line)
        t = statistics.median(r["times_ns"])
        if r["lib"] not in libs or t < libs[r["lib"]][0]: libs[r["lib"]] = (t, r["mode"])
base = libs["wstiger_v3"][0]
print(" ".join(a for a in args if not a.startswith("reps")), "| v2 %.3f ms |" % (base/1e6),
      "  ".join(f"{k}:{v[0]/base:.2f}" for k, v in sorted(libs.items(), key=lambda kv: kv[1][0]) if k != "wstiger_v3"))
