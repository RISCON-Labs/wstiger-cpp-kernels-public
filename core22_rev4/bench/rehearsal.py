#!/usr/bin/env python3
"""Draw practice problem sets for Core 22 Rev 4, shaped like a sealed grading run.

  python3 -I rehearsal.py draw --seed 20261225 --sets 6 > rehearsal.json     # write the problems
  python3 -I rehearsal.py set 3 rehearsal.json > set3.json                   # one set, to time it alone
  python3 -I rehearsal.py score rehearsal.json gates_rehearsal*.json         # count the sets that pass

Each set has 8 timing problems and 8 accuracy problems: two kinds of each of the four workloads,
with random sizes and parameters inside GROUND_TRUTH_SPEC.md section 3. A set passes if every
library has its 95% interval above 1.0 on all 8 timing problems. This is practice, not a grading
run: the author of the engine drew the problems.
"""
import json
import random
import sys


def draw(seed, sets):
    r = random.Random(seed)
    suite = {"name": f"rehearsal_{seed}", "description": f"{sets} practice sets, seed {seed}", "rounds": 9, "reps": 5,
             "warmup": 1, "csdir_dirs": 4, "skip_modes": {}, "accuracy": [], "timing": []}
    used = set()

    def new_seed():
        while True:
            s = r.randrange(1_000_000, 9_000_000)
            if s not in used:
                used.add(s)
                return s

    def problem(w, kind, big):
        a = {"workload": w, "kind": kind}
        if w == 1:
            steps = r.randint(20, 400) if big else r.randint(4, 24)
            a.update(steps=steps, samples=max(20, r.randint(40_000, 90_000) // steps) if big else r.randint(6, 24),
                     spot=float(r.randint(80, 120)), strike=float(r.randint(85, 115)), vol=round(r.uniform(0.1, 0.5), 3),
                     rate=round(r.uniform(0.0, 0.08), 4), maturity=round(r.uniform(0.25, 3.0), 2))
        elif w == 2:
            dim = r.randint(2, 14) if big else r.randint(2, 6)
            steps = r.randint(8, 60) if big else r.randint(3, 8)
            a.update(dim=dim, steps=steps, samples=max(8, 240_000 // (steps * (dim * dim // 2 + 6 * dim))) if big else r.randint(6, 18),
                     rho=round(r.uniform(0.0, 0.8), 2), maturity=round(r.uniform(0.25, 2.0), 2))
        elif w == 3:
            dim = r.randint(4, 14) if big else r.randint(4, 6)
            steps = r.randint(60, 300) if big else r.randint(8, 32)
            a.update(dim=dim, steps=steps, obs_every=r.choice([1, 2, 5, 10] if big else [1, 2, 4]),
                     samples=r.randint(2, 6) if big else r.randint(1, 3), horizon=round(r.uniform(0.5, 2.0), 2))
        elif kind == 2:
            a.update(dim=r.randint(100, 800) if big else r.randint(10, 60), samples=r.randint(4, 14) if big else r.randint(2, 6))
        else:
            a.update(dim=r.randint(12, 48) if big else r.randint(4, 10), classes=r.randint(3, 10) if big else r.randint(2, 4),
                     samples=r.randint(50, 140) if big else r.randint(5, 12))
            if kind == 0:
                a["hidden"] = r.randint(10, 32) if big else r.randint(3, 7)
        a["seed"] = new_seed()
        return a

    kinds = {1: 4, 2: 4, 3: 3, 4: 3}
    for i in range(sets):
        for w, n in kinds.items():
            for k in sorted(r.sample(range(n), 2)):
                suite["timing"].append({"id": f"R{i + 1}-T-W{w}-k{k}", "args": problem(w, k, True)})
                suite["accuracy"].append({"id": f"R{i + 1}-A-W{w}-k{k}", "args": problem(w, k, False)})
    return suite


def score(suite, reports):
    table = {}
    for report in reports:
        table.update(report["gates"]["5"]["metrics"]["table"])
    assert set(table) == {p["id"] for p in suite["timing"]}, "the report does not cover every problem"
    sets, pairs = {}, []
    for pid, row in table.items():
        for lib, v in row["competitors"].items():
            if v.get("gating"):
                ok = bool(v.get("valid") and v["ci_lo"] > 1.0)
                pairs.append((v.get("speedup", 0.0), v.get("ci_lo", 0.0), pid, lib, ok))
                sets.setdefault(pid.split("-")[0], []).append(ok)
    good = sum(all(v) for v in sets.values())
    print(f"sets that pass: {good} of {len(sets)}")
    print(f"pairs with an interval above 1.0: {sum(p[4] for p in pairs)} of {len(pairs)}")
    print("lowest pairs: " + ", ".join(f"{p[2]} {p[3]} {p[0]:.3f} [{p[1]:.3f}]" for p in sorted(pairs)[:6]))
    for g in ("1", "2", "3", "4"):
        seen = [report["gates"][g]["pass"] for report in reports if g in report["gates"]]
        if seen:
            print(f"gate {g}: {'pass' if all(seen) else 'FAIL'}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 5 and a[0] == "draw" and a[1] == "--seed" and a[3] == "--sets":
        print(json.dumps(draw(int(a[2]), int(a[4])), indent=1))
    elif len(a) == 3 and a[0] == "set":
        suite = json.load(open(a[2]))
        for k in ("accuracy", "timing"):
            suite[k] = [p for p in suite[k] if p["id"].startswith(f"R{a[1]}-")]
        suite["name"] += f"_set{a[1]}"
        print(json.dumps(suite, indent=1))
    elif len(a) >= 3 and a[0] == "score":
        score(json.load(open(a[1])), [json.load(open(f)) for f in a[2:]])
    else:
        sys.exit(__doc__)
