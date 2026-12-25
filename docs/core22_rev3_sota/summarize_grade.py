#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Recompute the Core 22 Rev 3 comparison tables from the archived gate files.

  summarize_grade.py            print the Markdown tables
  summarize_grade.py --check    exit 1 unless README.md contains exactly these tables
Standard library only. Nothing is measured here; every number comes from grade/*.json."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["xad_fast", "codipack_jlin", "xad", "adept", "codipack_jidx", "codipack_plin", "stanmath", "codipack_pidx", "cppad"]


def load(name):
    with open(os.path.join(HERE, "grade", name), encoding="utf-8") as f:
        return json.load(f)["gates"]["5"]["metrics"]["table"]


def pairs(table):
    return [(v["speedup"], v["ci_lo"], p, c, v["pass"]) for p, r in table.items()
            for c, v in r["competitors"].items() if v.get("gating")]


def matrix(table):
    out = ["| Problem | Rev 3, ms | " + " | ".join(f"`{c}`" for c in COLS) + " |", "|---|---:|" + "---:|" * len(COLS)]
    for p, r in table.items():
        cells = []
        for c in COLS:
            v = r["competitors"][c]
            text = f"{v['speedup']:.2f} [{v['ci_lo']:.2f}]"
            cells.append(text if v["pass"] else f"**{text}**")
        out.append(f"| `{p}` | {r['ours_ms']:.3f} | " + " | ".join(cells) + " |")
    return out


def misses(table):
    out = []
    for s, lo, p, c, ok in sorted(pairs(table)):
        if not ok:
            out.append(f"`{p}` against `{c}` {s:.2f} [{lo:.2f}]")
    return ", ".join(out) if out else "none"


def blocks():
    a2 = load("gates_holdout.json")
    g = pairs(a2)
    lowest = min(g)
    b = ["\n".join(matrix(a2))]
    b.append(f"{sum(1 for x in g if x[4])} of {len(g)} pairs meet the criterion. Range {min(g)[0]:.2f} to {max(g)[0]:.2f}. "
             f"Lowest interval bound {min(x[1] for x in g):.4f} (`{lowest[2]}` against `{lowest[3]}`).")
    rows = ["| Run | Engine | Pairs that meet the criterion | Pairs that do not |", "|---|---|---:|---|"]
    runs = [("Attempt 1, unseen problems", "Rev 2", "attempt1_miss/gates_holdout.json"),
            ("Development problems, 4", "Rev 3", "gates_dev.json"),
            ("All 14 problem kinds, first run", "Rev 3", "gates_dev_ext_previous_run.json"),
            ("All 14 problem kinds, run at lock time", "Rev 3", "gates_dev_ext.json"),
            ("Attempt 2, unseen problems", "Rev 3", "gates_holdout.json")]
    for name, eng, f in runs:
        t = pairs(load(f))
        rows.append(f"| {name} | {eng} | {sum(1 for x in t if x[4])} of {len(t)} | {misses(load(f))} |")
    b.append("\n".join(rows))
    for name in ("x86_epyc7r13_gcc13/gates_dev_ext.json",):
        if os.path.exists(os.path.join(HERE, "grade", name)):
            t = load(name)
            q = pairs(t)
            b.append("\n".join(matrix(t)))
            b.append(f"{sum(1 for x in q if x[4])} of {len(q)} pairs have an interval above 1.0. "
                     f"Range {min(q)[0]:.2f} to {max(q)[0]:.2f}.")
    return b


def main():
    b = blocks()
    if "--check" not in sys.argv[1:]:
        print("\n\n".join(b))
        return 0
    with open(os.path.join(HERE, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    bad = [i for i, x in enumerate(b) if x not in readme]
    print(f"summarize_grade: {len(b) - len(bad)} of {len(b)} blocks match README.md")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
