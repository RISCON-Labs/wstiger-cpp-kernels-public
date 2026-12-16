#!/usr/bin/env python3
"""Core 24 QP v6.12, S-20261216-5334. Independent offline grader.

Only the manifest, seed and 18 designated logs are grading inputs. The VM
configuration, one-time generation, binary identity and physical execution
order cannot be certified from solve rows. For an infrastructure interruption
record the incident and restart that entire block with the same S, manifest
and frozen binaries. Never splice runs. Record restarts in the final report.
The verdict is this script's calculation. Do not resolve the prediction until
an independent implementation agrees on all 30 cells to six decimal places.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import median

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
PREDICTION = "S-20261216-5334"
LINE_SHA = "2397b752af8122feb5bb2b0d4deee57a6acb6b68f69622f1e0aeff7265766202"
MACHINES = ("azure_x86_64", "aws_arm64")
SETTINGS = {"low": ("low_accuracy", 1e-3), "mid": ("mid_accuracy", 1e-6),
            "high": ("high_accuracy", 1e-9)}
BLOCKS = {1: ("piqp", "clarabel", "osqp"), 2: ("proxqp",), 3: ("highs",)}
N, K, B, LIMIT = 105, 3, 10000, 1000.0
EXTERNAL = ("primal_residual", "dual_residual", "duality_gap")
INTERNAL = ("primal_res_internal", "dual_res_internal", "duality_gap_internal")
FLAGS = ("skipped_after_timeout", "hard_timeout", "crash", "sha_mismatch")
METRICS = ("shgeom10_core24", "shgeom10_comp", "d_point", "p2_5")
AUDITS = ("total_solves", "false_solved", "demoted_by_adapter",
          "raw_false_solved", "fsum_gap_exceeded")

# Reference conditions, not measurements of the grading host.
PROTOCOL = {
    "generator": "osqp/osqp_benchmarks@5c79e870c4bd697383f66f5dff26aea29dc1ebfa",
    "grid_per_seed": [7, 3],
    "machines": {
        "azure_x86_64": "sota-g3 Standard_F16as_v6 EPYC 9V74 Ubuntu 24.04.5",
        "aws_arm64": "ap-northeast-2 g5g.2xlarge Graviton2 Ubuntu 24.04.1",
    },
    "execution": "GCC 13.3.0, single-thread CPU only, T4G idle",
    "versions": {"piqp": "0.8.1", "clarabel": "0.11.1", "proxqp": "0.8.4",
                 "highs": "1.16.1", "osqp": "1.1.3", "numpy": "2.5.5",
                 "scipy": "1.18.1", "qpsolvers": "4.13.0", "qpbenchmark": "2.7.1"},
    "cpu": {"low_accuracy": 0, "mid_accuracy": 2, "high_accuracy": 4},
    "core24": {"eps_abs": "tol", "eps_rel": 0.0, "time_limit": LIMIT},
    "comparators": "qpbenchmark.define_solver_settings(), HiGHS threads=1",
    "hard_timeout": 1020, "skip_after_timeout": True,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def derive_seeds(s):
    used = set(range(20261101, 20261109)) | set(range(20261202, 20261205))
    used.update(range(3962127220, 3962127225))
    seeds = []
    for r in range(5):
        v = (s + r) & 0xFFFFFFFF
        while v in used:
            v = (v + 1000) & 0xFFFFFFFF
        seeds.append(v)
        used.add(v)
    return seeds


def load_inputs(args):
    seed = json.loads(args.seed_json.read_bytes())
    require(isinstance(seed, dict), "Invalid seed document")
    s = seed.get("S")
    require(type(s) is int and s == int(LINE_SHA[:8], 16), "Incorrect S")
    seeds = derive_seeds(s)
    for field, expected in (("lineSha256", LINE_SHA), ("prediction_id", PREDICTION),
                            ("count", N), ("seeds", seeds)):
        require(seed.get(field, expected) == expected, f"Seed mismatch: {field}")

    raw = args.problems_json.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw)
    if isinstance(doc, dict):
        require(doc.get("seeds", seeds) == seeds, "Manifest seed mismatch")
        doc = doc.get("problems")
    require(isinstance(doc, list) and len(doc) == N, "Expected 105 manifest problems")

    problems = []
    counts = Counter()
    for i, entry in enumerate(doc):
        require(isinstance(entry, dict), f"Invalid manifest entry {i}")
        name, sha = entry.get("name"), entry.get("sha256")
        require(isinstance(name, str) and name and isinstance(sha, str) and sha,
                f"Missing manifest name or sha256 at {i}")
        problems.append((name, sha))
        if "seed" in entry:
            require(entry["seed"] in seeds, f"Unknown seed at {i}")
            counts[entry["seed"]] += 1
    if counts:
        require(counts == Counter({v: 21 for v in seeds}), "Expected 21 problems per seed")
    return s, seeds, problems, digest


def number(value):
    if type(value) in (int, float):
        try:
            return float(value)
        except OverflowError:
            pass
    # Includes null and the string representations "nan", "inf", "-inf".
    return math.nan


def within(row, keys, tol):
    for key in keys:
        x = number(row.get(key))
        if not math.isfinite(x) or x > tol:
            return False
    return True


def rotation(labels, k, i):
    ordered = sorted(labels)
    offset = (3 * k + i) % len(ordered)
    return ordered[offset:] + ordered[:offset]


def read_block(path, labels, setting, problems, digest):
    rows, order = {}, {}
    header = footer = False
    events = []

    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            require(isinstance(obj, dict) and not footer, f"Unexpected row {line_no}")
            kind = obj.get("type")

            if not header:
                require(kind == "header" and "servers" in obj, "Missing header or servers")
                require(obj.get("manifest_sha256") == digest,
                        "Header manifest SHA-256 mismatch")
                names = obj.get("labels")
                require(isinstance(names, list) and all(isinstance(x, str) for x in names)
                        and sorted(names) == sorted(labels), "Wrong block labels")
                header = True

            elif kind == "footer":
                require(obj.get("manifest_sha256", digest) == digest,
                        "Footer manifest SHA-256 mismatch")
                footer = True

            elif kind in ("repeat_start", "repeat_end"):
                k = obj.get("k")
                require(type(k) is int and 0 <= k < K,
                        f"Invalid {kind} k at line {line_no}")
                continue

            else:
                require(kind == "solve", f"Unexpected record at line {line_no}")
                k, i, label = obj.get("k"), obj.get("i"), obj.get("label")
                require(type(k) is int and 0 <= k < K and type(i) is int and 0 <= i < N
                        and label in labels, f"Invalid solve key at line {line_no}")
                require(obj.get("setting") == setting, f"Wrong setting at line {line_no}")
                require((obj.get("problem"), obj.get("sha256")) == problems[i],
                        f"Problem name or SHA-256 mismatch at line {line_no}")
                key = (label, k, i)
                require(key not in rows, f"Duplicate solve {key}")
                rows[key] = obj
                order.setdefault((k, i), []).append(label)

            if kind in ("header", "footer"):
                for field in ("interruption", "restart", "restarted", "rerun"):
                    if field in obj:
                        events.append([kind, field, obj[field]])

    require(header and footer, "Missing header or completion footer")
    require(len(rows) == len(labels) * K * N,
            f"Incomplete block: {len(rows)} solve rows")

    # The schema does not equate JSONL serialization order with execution order.
    differences = sum(order[k, i] != rotation(labels, k, i)
                      for k in range(K) for i in range(N))
    return rows, {"solve_rows": len(rows), "rotation_order_differences": differences,
                  "reported_restart_metadata": events}


def summarize(rows, label, tol):
    audit = Counter()
    times = np.full(N, LIMIT, dtype=np.float64)
    max_gap = None

    for i in range(N):
        valid = []
        for k in range(K):
            row = rows[label, k, i]
            audit["total_solves"] += 1
            found = row.get("found")
            ok = within(row, EXTERNAL, tol)

            if found is True:
                audit["false_solved"] += int(not ok)
                gap = number(row.get("duality_gap_fsum"))
                audit["fsum_gap_exceeded"] += int(not math.isfinite(gap) or gap > tol)
                if math.isfinite(gap):
                    max_gap = gap if max_gap is None else max(max_gap, gap)
                else:
                    audit["nonfinite_fsum"] += 1

            elif label == "core24" and found is False:
                extra = row.get("extras")
                if (isinstance(extra, dict) and extra.get("status") == "MaxIters"
                        and within(extra, INTERNAL, tol)):
                    audit["demoted_by_adapter"] += 1

            rt = number(row.get("runtime"))
            if (found is True and ok and not any(row.get(flag) for flag in FLAGS)
                    and math.isfinite(rt) and 0.0 <= rt <= LIMIT):
                valid.append(rt)

        if len(valid) == K:
            times[i] = median(valid)
            audit["solved"] += 1

    audit["raw_false_solved"] = audit["false_solved"] + audit["demoted_by_adapter"]
    return times, audit, max_gap


def shgeom10(t):
    return float(np.exp(np.mean(np.log(t + 10.0))) - 10.0)


def score(times, idx):
    sh = shgeom10(times)
    samples = np.exp(np.mean(np.log(times[idx] + 10.0), axis=1)) - 10.0
    require(sh > 0.0 and np.all(samples > 0.0),
            "Undefined log of shifted geometric mean")
    return sh, np.log(samples)


def make_cell(machine, block, setting, tol, comp, pair=None):
    cell = {"cell_id": f"{machine}/{setting}/{comp}", "machine": machine,
            "block": block, "setting": setting, "tol": tol, "comparator": comp,
            "status": "MISSING", "fmt6": dict.fromkeys(METRICS)}
    cell.update(dict.fromkeys(METRICS + ("ratio", "core24_solved_105", "comp_solved_105",
                                        "core24_false_solved", "comp_false_solved",
                                        "core24_fsum_exceeded", "comp_fsum_exceeded")))
    if pair is None:
        return cell

    (core, core_b, ca), (other, other_b, oa) = pair
    d = math.log(other) - math.log(core)
    p = float(np.percentile(other_b - core_b, 2.5))

    cell.update(status="PASS" if p > 0.0 else "FAIL", shgeom10_core24=core,
                shgeom10_comp=other, ratio=other / core, d_point=d, p2_5=p)
    cell["fmt6"] = {key: f"{cell[key]:.6f}" for key in METRICS}

    for prefix, audit in (("core24", ca), ("comp", oa)):
        cell[prefix + "_solved_105"] = audit["solved"]
        cell[prefix + "_false_solved"] = audit["false_solved"]
        cell[prefix + "_fsum_exceeded"] = audit["fsum_gap_exceeded"]
    return cell


def grade(args):
    s, seeds, problems, digest = load_inputs(args)

    # One shared paired-bootstrap matrix for all 30 cells.
    idx = np.random.default_rng(s).integers(0, N, size=(B, N))

    totals = {"core24": Counter()}
    for group in BLOCKS.values():
        totals.update({name: Counter() for name in group})
    maxima = {setting: None for setting, _ in SETTINGS.values()}
    cells, missing, logs = [], {}, {}

    for machine in MACHINES:
        for block, comps in BLOCKS.items():
            labels = ("core24",) + comps
            for short, (setting, tol) in SETTINGS.items():
                rel = f"{machine}/b{block}_{short}.jsonl"
                try:
                    rows, info = read_block(
                        args.raw_dir / rel, labels, setting, problems, digest
                    )
                except (OSError, ValueError) as exc:
                    if not args.allow_partial:
                        raise ValueError(f"{rel}: {exc}") from exc
                    missing[rel] = str(exc)
                    cells.extend(make_cell(machine, block, setting, tol, c) for c in comps)
                    continue

                logs[rel] = info
                results = {}

                # Count each physical solve once, including the Core 24 rows
                # shared by all three comparator cells in block 1.
                for label in labels:
                    times, audit, maximum = summarize(rows, label, tol)
                    totals[label].update(audit)
                    if label == "core24" and maximum is not None:
                        old = maxima[setting]
                        maxima[setting] = maximum if old is None else max(old, maximum)
                    results[label] = (*score(times, idx), audit)

                # Pair exclusively within this machine, setting and block.
                for comp in comps:
                    cells.append(make_cell(machine, block, setting, tol, comp,
                                           (results["core24"], results[comp])))

    cells.sort(key=lambda c: (c["machine"], c["setting"], c["comparator"]))
    graded = sum(c["status"] != "MISSING" for c in cells)
    passed = sum(c["status"] == "PASS" for c in cells)
    core = totals["core24"]
    complete = len(logs) == 18 and graded == 30 and core["total_solves"] == 5670

    require(complete or args.allow_partial, "Expected 18 complete logs and 30 cells")

    verdict = "INCOMPLETE"
    if complete:
        verdict = "SOTA_MET" if passed == 30 and core["false_solved"] == 0 else "NOT_MET"

    return {
        "script": "judge_codex.py",
        "prediction_id": PREDICTION,
        "seed_S": s,
        "seeds": seeds,
        "problems_sha256": digest,
        "complete": complete,
        "cells_graded": graded,
        "cells_passed": passed,
        **{"core24_" + key: core[key] for key in AUDITS},
        "core24_max_duality_gap_fsum_by_setting": maxima,
        "core24_nonfinite_fsum_found": core["nonfinite_fsum"],
        "comparator_audits": {
            name: {key: counts[key] for key in ("total_solves", "false_solved",
                                                "fsum_gap_exceeded")}
            for name, counts in totals.items() if name != "core24"
        },
        "official_verdict": verdict,
        "cells": cells,
        "excluded_files": missing,
        "logs": logs,
        "locked_protocol": PROTOCOL,
        "grading_numpy": np.__version__,
        "independent_agreement": "UNCHECKED",
        "resolve_authorized": False,
    }


def check_agreement(first, second):
    """Section 10. Called externally with two independent reports, never scripts."""
    def extract(report):
        require(report["complete"] and len(report["cells"]) == 30,
                "Incomplete comparison")
        result = {}
        for c in report["cells"]:
            key = (c["machine"], c["setting"], c["comparator"])
            require(key not in result and c["status"] in ("PASS", "FAIL"), "Bad cell")
            values = tuple(format(c[m], ".6f") for m in METRICS)
            require(values == tuple(c["fmt6"][m] for m in METRICS), "Invalid fmt6")
            result[key] = (values, c["status"])
        return result

    for field in ("seed_S", "problems_sha256", "core24_total_solves",
                  "core24_false_solved", "official_verdict"):
        require(first[field] == second[field],
                f"Investigate and record mismatch: {field}")
    a, b = extract(first), extract(second)
    diff = sorted(key for key in a.keys() | b.keys() if a.get(key) != b.get(key))
    require(not diff, f"Investigate and record mismatches before resolution: {diff}")
    return True


def print_table(report):
    print(f"{'machine':14} B {'setting':13} {'comp':9} {'core24':>12} {'comp':>12}"
          f" {'d':>11} {'p2.5':>11}  status")
    for c in report["cells"]:
        x, y, d, p = (c["fmt6"][key] or "-" for key in METRICS)
        print(f"{c['machine']:14} {c['block']} {c['setting']:13} {c['comparator']:9}"
              f" {x:>12} {y:>12} {d:>11} {p:>11}  {c['status']}")
    print(f"{report['official_verdict']}  graded={report['cells_graded']}/30"
          f"  passed={report['cells_passed']}/30"
          f"  core24={report['core24_total_solves']}/5670")
    print("  ".join(f"{key}={report['core24_' + key]}" for key in AUDITS[1:]))
    print("Max finite Core 24 fsum gap (found=True):",
          json.dumps(report["core24_max_duality_gap_fsum_by_setting"]))
    print("Section 10: independent agreement pending. Do not resolve.")
    for path, error in report["excluded_files"].items():
        print(f"Excluded {path}: {error}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "raw")
    parser.add_argument("--problems-json", type=Path, default=ROOT / "problems_set1.json")
    parser.add_argument("--seed-json", type=Path, default=ROOT / "SEED-v612.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    try:
        report = grade(args)
        if args.out is not None:
            inputs = [args.problems_json, args.seed_json, Path(__file__)]
            inputs.extend(args.raw_dir / rel
                          for rel in (*report["logs"], *report["excluded_files"]))
            require(all(args.out.resolve() != path.resolve() for path in inputs),
                    "Output would overwrite an input or the grader")
            data = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
            args.out.write_text(data + "\n", encoding="utf-8")
        print_table(report)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
