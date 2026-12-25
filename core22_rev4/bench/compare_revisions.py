#!/usr/bin/env python3
"""Time Rev 3 and Rev 4 in alternation on the 14 development problems, for about a minute.

  python3 -I compare_revisions.py TREE     # TREE from make_tree.py, already built
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import time


def run(exe, args):
    out = subprocess.run([exe] + [f"{k}={v}" for k, v in args.items()] + ["reps=5"], capture_output=True, text=True, check=True).stdout
    return min(min(json.loads(line)["times_ns"]) for line in out.splitlines() if line.startswith("{")) / 1e6


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    exes = [f"{sys.argv[1]}/build/bench/ws_bench_wstiger_v{r}" for r in (3, 4)]
    with open(f"{sys.argv[1]}/bench_sota/suites/dev_ext.json", encoding="utf-8") as f:
        problems = json.load(f)["timing"]
    times = {p["id"]: ([], []) for p in problems}
    start, rounds = time.time(), 0
    load = os.getloadavg()[0]
    while time.time() - start < 55:
        for p in problems:
            for i in ((0, 1) if rounds % 2 == 0 else (1, 0)):
                times[p["id"]][i].append(run(exes[i], p["args"]))
        rounds += 1
    print(f"{platform.system()} {platform.machine()}, {rounds} rounds, load average {load:.0f} to {os.getloadavg()[0]:.0f}, {time.strftime('%Y-%m-%d')}")
    print("problem   rev3_best_ms  rev4_best_ms  median_of_rev3/rev4")
    for k, (a, b) in times.items():
        print(f"{k:9} {min(a):12.3f} {min(b):13.3f} {statistics.median(x / y for x, y in zip(a, b)):21.3f}")


if __name__ == "__main__":
    main()
