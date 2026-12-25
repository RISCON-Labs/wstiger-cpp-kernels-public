#!/usr/bin/env python3
"""Recompute the tables of core22_rev4/README.md from the archived result files.

  python3 -I summarize.py            print the tables
  python3 -I summarize.py --check    exit 1 unless ../README.md contains exactly these tables
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
X86 = os.path.join(HERE, "results", "x86_epyc7r13_gcc13")
COLS = ["xad_fast", "codipack_jlin", "xad", "adept", "codipack_jidx", "codipack_plin", "stanmath", "codipack_pidx", "cppad"]
WORK = {"W1": "Asian options", "W2": "Correlated baskets", "W3": "ODE systems", "W4": "Dense objectives"}


def table(name):
    with open(os.path.join(X86, name), encoding="utf-8") as f:
        return json.load(f)["gates"]["5"]["metrics"]["table"]


def pairs(t):
    return [(v["speedup"], v["ci_lo"], p, c) for p, r in t.items() for c, v in r["competitors"].items() if v.get("gating")]


def blocks():
    t = table("gates_dev_ext.json")
    out = ["| Problem | Rev 4, ms | Rev 3 | " + " | ".join(f"`{c}`" for c in COLS) + " |", "|---|---:|" + "---:|" * (len(COLS) + 1)]
    for p, r in t.items():
        cells = [f"{r['competitors']['wstiger_v3']['speedup']:.2f}"]
        for c in COLS:
            v = r["competitors"][c]
            s = f"{v['speedup']:.2f} [{v['ci_lo']:.2f}]"
            cells.append(s if v["ci_lo"] > 1 else f"**{s}**")
        out.append(f"| `{p}` | {r['ours_ms']:.3f} | " + " | ".join(cells) + " |")
    b = ["\n".join(out)]
    q = pairs(t)
    b.append(f"{sum(x[1] > 1 for x in q)} of {len(q)} pairs meet the criterion. The closest is {min(q)[0]:.2f} [{min(q)[1]:.2f}], `{min(q)[2]}` against `{min(q)[3]}`.")
    r = table("gates_rehearsal_20261225.json")
    sets = {}
    for s, lo, p, c in pairs(r):
        sets.setdefault(p.split("-")[0], []).append((lo > 1, s, lo, p, c))
    n = [x for v in sets.values() for x in v]
    rows = ["| Practice set | Pairs that meet the criterion | Closest pair |", "|---|---:|---|"]
    for k, v in sorted(sets.items()):
        m = min(v, key=lambda x: x[1])
        rows.append(f"| {k[1:]} | {sum(x[0] for x in v)} of {len(v)} | `{m[3].split('-', 1)[1]}` against `{m[4]}` {m[1]:.2f} [{m[2]:.2f}] |")
    b.append("\n".join(rows))
    b.append(f"{sum(all(x[0] for x in v) for v in sets.values())} of {len(sets)} sets passed, with {sum(x[0] for x in n)} of {len(n)} pairs.")
    return b


def main():
    b = blocks()
    if "--check" not in sys.argv[1:]:
        print("\n\n".join(b))
        return 0
    with open(os.path.join(HERE, "..", "README.md"), encoding="utf-8") as f:
        readme = f.read()
    good = sum(x in readme for x in b)
    print(f"summarize: {good} of {len(b)} blocks match README.md")
    return 0 if good == len(b) else 1


if __name__ == "__main__":
    sys.exit(main())
