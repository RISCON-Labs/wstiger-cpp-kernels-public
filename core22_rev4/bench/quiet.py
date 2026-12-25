#!/usr/bin/env python3
"""Run a timing command on a shared Linux machine and record whether other work disturbed it.

  python3 -I quiet.py LOG MAXWAIT -- CMD...

Waits until the machine has used less than 0.2 cores for 16 seconds (at most MAXWAIT seconds, then
exit code 75), starts CMD, and samples the machine every 2 seconds. A sample is disturbed if
processes outside CMD's process group used more than 0.3 cores, or if the whole machine used more
than 1.45 cores. The run is valid if at most 2% of the samples are disturbed. These limits were
fixed before the timing runs, and the script never reads the timing results. The exit code is that
of CMD; the verdict is in LOG.
"""
import json
import os
import subprocess
import sys
import time

PERIOD = 2.0
QUIET_CORES, QUIET_SAMPLES = 0.2, 8
OTHER_CORES, TOTAL_CORES, SHARE = 0.3, 1.45, 0.02
HZ = os.sysconf("SC_CLK_TCK")


def snapshot():
    """Time, busy ticks of the machine, and {pid: (process group, busy ticks)}."""
    with open("/proc/stat", encoding="ascii") as f:
        t = [int(x) for x in f.readline().split()[1:]]
    procs = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
                s = f.read().rsplit(")", 1)[1].split()
        except OSError:
            continue  # the process ended
        procs[int(pid)] = (int(s[2]), int(s[11]) + int(s[12]))
    return time.time(), sum(t[:3]) + sum(t[5:8]), procs


def cores(a, b, group=None):
    """Cores used between two snapshots: by processes outside `group`, and by the whole machine."""
    dt = (b[0] - a[0]) * HZ
    # Processes that start or end within the interval show up only in the machine total.
    other = sum(t - a[2][p][1] for p, (g, t) in b[2].items() if p in a[2] and g != group)
    return other / dt, (b[1] - a[1]) / dt


def main():
    if len(sys.argv) < 5 or sys.argv[3] != "--":
        sys.exit(__doc__)
    log, max_wait, cmd = sys.argv[1], float(sys.argv[2]), sys.argv[4:]
    start, quiet, last = time.time(), 0, snapshot()
    while quiet < QUIET_SAMPLES:
        time.sleep(PERIOD)
        now = snapshot()
        quiet = quiet + 1 if cores(last, now)[1] < QUIET_CORES else 0
        last = now
        if quiet < QUIET_SAMPLES and time.time() - start > max_wait:
            print("the machine never became quiet")
            return 75
    print(f"quiet after {time.time() - start:.0f} s", flush=True)
    p = subprocess.Popen(cmd, start_new_session=True)
    samples, last = [], snapshot()
    while p.poll() is None:
        time.sleep(PERIOD)
        now = snapshot()
        samples.append([round(x, 3) for x in cores(last, now, p.pid)])
        last = now
    over = sum(o > OTHER_CORES or t > TOTAL_CORES for o, t in samples)
    summary = {"samples": len(samples), "over": over, "max_other_cores": max(s[0] for s in samples),
               "max_total_cores": max(s[1] for s in samples),
               "mean_total_cores": round(sum(s[1] for s in samples) / len(samples), 3),
               "valid": over <= SHARE * len(samples), "exit": p.returncode}
    with open(log, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "other_and_total_cores": samples}, f)
    print(json.dumps(summary))
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
