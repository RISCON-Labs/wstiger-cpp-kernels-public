#!/usr/bin/env python3
"""Recompute the tables of core22_rev4/README.md from the archived result files.

  python3 -I summarize.py            print the tables
  python3 -I summarize.py --check    exit 1 unless ../README.md contains exactly these tables
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
NOW, BEFORE = "4.3", "4.2"
AMD, AMD_BEFORE = (os.path.join(RESULTS, f"x86_epyc7r13_gcc13_rev{v}") for v in (NOW, BEFORE))
INTEL, INTEL_BEFORE = (os.path.join(RESULTS, f"x86_xeon8488c_gcc13_rev{v}") for v in (NOW, BEFORE))
PRACTICE, SETS = "gates_rehearsal_2026122505_set{}.json", 6
REPEAT = "gates_rehearsal_2026122504_set2.json"  # the practice set in which Rev 4.2 missed a pair
COLS = ["xad_fast", "codipack_jlin", "xad", "adept", "codipack_jidx", "codipack_plin", "stanmath", "codipack_pidx", "cppad"]


def table(name, folder):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return json.load(f)["gates"]["5"]["metrics"]["table"]


def pairs(t):
    return [(v["speedup"], v["ci_lo"], p, c) for p, r in t.items() for c, v in r["competitors"].items() if v.get("gating")]


def speed_table(folder, previous):
    """Time of every library over the time of the current version, with the lower end of the 95% interval.

    The version before was timed in another session, in which the whole server may have run faster or
    slower. Rev 3 was timed in both, so that column compares the two versions through Rev 3.
    """
    t, before = table("gates_dev_ext.json", folder), table("gates_dev_ext.json", previous)
    out = [f"| Problem | Rev {NOW}, ms | Rev {BEFORE} | Rev 3 | " + " | ".join(f"`{c}`" for c in COLS) + " |", "|---|---:|" + "---:|" * (len(COLS) + 2)]
    for p, r in t.items():
        v3, v3_before = (x[p]["competitors"]["wstiger_v3"]["speedup"] for x in (t, before))
        cells = [f"{v3 / v3_before:.2f}", f"{v3:.2f}"]
        for c in COLS:
            v = r["competitors"][c]
            s = f"{v['speedup']:.2f} [{v['ci_lo']:.2f}]"
            cells.append(s if v["ci_lo"] > 1 else f"**{s}**")
        out.append(f"| `{p}` | {r['ours_ms']:.3f} | " + " | ".join(cells) + " |")
    q = sorted(pairs(t))
    miss = [f"`{p}` against `{c}` {s:.2f} [{lo:.2f}]" for s, lo, p, c in q if lo <= 1]
    text = f"{len(q) - len(miss)} of {len(q)} pairs meet the criterion. "
    text += f"The others are {', '.join(miss)}." if miss else f"The closest is {q[0][0]:.2f} [{q[0][1]:.2f}], `{q[0][2]}` against `{q[0][3]}`."
    return ["\n".join(out), text]


def practice_sets(folder):
    """{set: [(ratio, lower end, problem, library), ...]}; each set is its own run, and a set without a file was not run."""
    ran = [k for k in range(1, SETS + 1) if os.path.exists(os.path.join(folder, PRACTICE.format(k)))]
    return {k: [(s, lo, p.split("-", 1)[1], c) for s, lo, p, c in pairs(table(PRACTICE.format(k), folder))] for k in ran}


def blocks():
    b = speed_table(AMD, AMD_BEFORE) + speed_table(INTEL, INTEL_BEFORE)
    amd, intel = practice_sets(AMD), practice_sets(INTEL)

    def cell(v):
        if v is None:
            return "not run | "
        m = min(v)
        return f"{sum(x[1] > 1 for x in v)} of {len(v)} | `{m[2]}` against `{m[3]}` {m[0]:.2f} [{m[1]:.2f}]"

    rows = ["| Practice set | AMD | Closest pair | Intel | Closest pair |", "|---|---:|---|---:|---|"]
    rows += [f"| {k} | {cell(amd.get(k))} | {cell(intel.get(k))} |" for k in range(1, SETS + 1)]
    b.append("\n".join(rows))

    def total(sets):
        n = [x for v in sets.values() for x in v]
        return f"{sum(x[1] > 1 for x in n)} of {len(n)} pairs and {sum(all(x[1] > 1 for x in v) for v in sets.values())} of {len(sets)} sets"

    b.append(f"On AMD, {total(amd)} pass. On Intel, {total(intel)} pass.")

    def repeat(folder):
        """The missed problem of the old set: Rev 4.3 against its closest library, and the whole set."""
        v = pairs(table(REPEAT, folder))
        s, lo, _, c = min(x for x in v if x[2].endswith("T-W2-k0"))
        return f"{s:.2f} [{lo:.2f}] against `{c}`", f"{sum(x[1] > 1 for x in v)} of {len(v)}"

    (a, a_all), (i, i_all) = repeat(AMD), repeat(INTEL)
    b.append(f"It is now {a} on AMD and {i} on Intel, and the whole set passes {a_all} pairs on AMD and {i_all} on Intel.")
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
