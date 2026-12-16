#!/usr/bin/env python3
"""Independent cross-check grader (Script B) for Core 24 QP v6.12 LOCK-v612.md.

Authored independently from Script A (judge_fable52.py). Uses stdlib math/statistics
for per-problem reduction, strict manifest SHA-256 verification, and shared paired
bootstrap idx = np.random.default_rng(S).integers(0, 105, size=(10000, 105)).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PENALTY_TIME = 1000.0
SHIFT = 10.0
NUM_PROBLEMS = 105
NUM_REPEATS = 3
BOOTSTRAP_B = 10000

MACHINES = ("azure_x86_64", "aws_arm64")
SETTINGS: Tuple[Tuple[str, str, float], ...] = (
    ("low", "low_accuracy", 1e-3),
    ("mid", "mid_accuracy", 1e-6),
    ("high", "high_accuracy", 1e-9),
)
BLOCKS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("b1", ("clarabel", "osqp", "piqp")),
    ("b2", ("proxqp",)),
    ("b3", ("highs",)),
)


def is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def solve_is_valid(rec: Dict[str, Any], tol: float) -> bool:
    if rec.get("found") is not True:
        return False
    if rec.get("skipped_after_timeout") or rec.get("hard_timeout") or rec.get("crash") or rec.get("sha_mismatch"):
        return False
    rt = rec.get("runtime")
    pr = rec.get("primal_residual")
    dr = rec.get("dual_residual")
    dg = rec.get("duality_gap")
    if not (is_finite_num(rt) and is_finite_num(pr) and is_finite_num(dr) and is_finite_num(dg)):
        return False
    return (
        0.0 <= float(rt) <= PENALTY_TIME
        and float(pr) <= tol
        and float(dr) <= tol
        and float(dg) <= tol
    )


def solve_is_false_solved(rec: Dict[str, Any], tol: float) -> bool:
    if rec.get("found") is not True:
        return False
    pr = rec.get("primal_residual")
    dr = rec.get("dual_residual")
    dg = rec.get("duality_gap")
    if not (is_finite_num(pr) and is_finite_num(dr) and is_finite_num(dg)):
        return True
    return not (float(pr) <= tol and float(dr) <= tol and float(dg) <= tol)


def solve_is_demoted_by_adapter(rec: Dict[str, Any], tol: float) -> bool:
    if rec.get("label") != "core24" or rec.get("found") is not False:
        return False
    ex = rec.get("extras")
    if not isinstance(ex, dict) or ex.get("status") != "MaxIters":
        return False
    pi = ex.get("primal_res_internal")
    di = ex.get("dual_res_internal")
    gi = ex.get("duality_gap_internal")
    if not (is_finite_num(pi) and is_finite_num(di) and is_finite_num(gi)):
        return False
    return float(pi) <= tol and float(di) <= tol and float(gi) <= tol


def solve_fsum_exceeded(rec: Dict[str, Any], tol: float) -> bool:
    if rec.get("found") is not True:
        return False
    gf = rec.get("duality_gap_fsum")
    if not is_finite_num(gf):
        return True
    return float(gf) > tol


def shgeom10_py(times: List[float]) -> float:
    return math.exp(math.fsum(math.log(t + SHIFT) for t in times) / len(times)) - SHIFT


def load_block_file(
    path: Path,
    expected_manifest_sha: str,
    expected_setting: str,
    expected_labels: Tuple[str, ...],
    manifest_problems: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[int, Dict[int, Dict[str, Any]]]], Dict[str, Any]]:
    header = None
    footer = None
    records: Dict[str, Dict[int, Dict[int, Dict[str, Any]]]] = {lab: {} for lab in expected_labels}
    solve_count = 0

    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            rtype = obj.get("type")
            if rtype == "header":
                header = obj
            elif rtype == "footer":
                footer = obj
            elif rtype == "solve":
                solve_count += 1
                lab = obj.get("label")
                if lab not in records:
                    raise ValueError(f"{path}:{lineno}: unexpected label {lab!r}")
                if obj.get("setting") != expected_setting:
                    raise ValueError(f"{path}:{lineno}: setting mismatch {obj.get('setting')!r} != {expected_setting!r}")
                i = int(obj["i"])
                k = int(obj["k"])
                if not (0 <= i < NUM_PROBLEMS and 0 <= k < NUM_REPEATS):
                    raise ValueError(f"{path}:{lineno}: out-of-range i={i}, k={k}")
                mp = manifest_problems[i]
                if obj.get("problem") != mp["name"] or obj.get("sha256") != mp["sha256"]:
                    raise ValueError(
                        f"{path}:{lineno}: manifest mismatch at i={i}: "
                        f"{obj.get('problem')}/{obj.get('sha256')} != {mp['name']}/{mp['sha256']}"
                    )
                by_k = records[lab].setdefault(i, {})
                if k in by_k:
                    raise ValueError(f"{path}:{lineno}: duplicate record ({lab}, i={i}, k={k})")
                by_k[k] = obj

    if header is None:
        raise ValueError(f"{path}: missing header")
    if footer is None:
        raise ValueError(f"{path}: missing footer (file incomplete)")
    if header.get("manifest_sha256") != expected_manifest_sha:
        raise ValueError(f"{path}: manifest_sha256 mismatch: {header.get('manifest_sha256')} != {expected_manifest_sha}")
    expected_solves = NUM_PROBLEMS * NUM_REPEATS * len(expected_labels)
    if solve_count != expected_solves or int(footer.get("solves", -1)) != expected_solves:
        raise ValueError(f"{path}: expected {expected_solves} solves, got {solve_count} (footer={footer.get('solves')})")
    for lab in expected_labels:
        if len(records[lab]) != NUM_PROBLEMS:
            raise ValueError(f"{path}: label {lab} has {len(records[lab])} problems, expected {NUM_PROBLEMS}")
        for i in range(NUM_PROBLEMS):
            if set(records[lab][i].keys()) != {0, 1, 2}:
                raise ValueError(f"{path}: label {lab} i={i} missing repeats: {sorted(records[lab][i].keys())}")

    return records, {"header": header, "footer": footer}


def reduce_solver_times(
    by_problem: Dict[int, Dict[int, Dict[str, Any]]],
    tol: float,
) -> Tuple[List[float], int, int, int, int, Optional[float]]:
    times: List[float] = []
    solved_105 = 0
    false_solved = 0
    demoted = 0
    fsum_exceeded = 0
    max_fsum: Optional[float] = None

    for i in range(NUM_PROBLEMS):
        reps = [by_problem[i][k] for k in (0, 1, 2)]
        all_ok = True
        rts: List[float] = []
        for r in reps:
            if solve_is_false_solved(r, tol):
                false_solved += 1
            if solve_is_demoted_by_adapter(r, tol):
                demoted += 1
            if solve_fsum_exceeded(r, tol):
                fsum_exceeded += 1
            if r.get("found") is True and is_finite_num(r.get("duality_gap_fsum")):
                gf = float(r["duality_gap_fsum"])
                if max_fsum is None or gf > max_fsum:
                    max_fsum = gf
            if solve_is_valid(r, tol):
                rts.append(float(r["runtime"]))
            else:
                all_ok = False
        if all_ok:
            solved_105 += 1
            times.append(float(statistics.median(rts)))
        else:
            times.append(PENALTY_TIME)

    return times, solved_105, false_solved, demoted, fsum_exceeded, max_fsum


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent cross-check grader (Script B) for LOCK-v612.md")
    ap.add_argument("--raw-dir", default=str(Path(__file__).resolve().parent / "raw"))
    ap.add_argument("--problems-json", default=str(Path(__file__).resolve().parent / "problems_set1.json"))
    ap.add_argument("--seed-json", default=str(Path(__file__).resolve().parent / "SEED-v612.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    problems_path = Path(args.problems_json)
    seed_path = Path(args.seed_json)

    problems_bytes = problems_path.read_bytes()
    problems_sha = hashlib.sha256(problems_bytes).hexdigest()
    manifest = json.loads(problems_bytes.decode("utf-8"))
    manifest_problems = manifest["problems"]
    if len(manifest_problems) != NUM_PROBLEMS:
        raise ValueError(f"Expected {NUM_PROBLEMS} problems in manifest, got {len(manifest_problems)}")

    seed_obj = json.loads(seed_path.read_text(encoding="utf-8"))
    seed_S = int(seed_obj["S"])

    # Shared bootstrap index matrix (LOCK-v612.md §9.3 & §12.1)
    rng = np.random.default_rng(seed_S)
    idx = rng.integers(0, NUM_PROBLEMS, size=(BOOTSTRAP_B, NUM_PROBLEMS))

    cells: List[Dict[str, Any]] = []
    missing_files: List[str] = []

    core24_total_solves = 0
    core24_false_solved_total = 0
    core24_demoted_total = 0
    core24_fsum_exceeded_total = 0
    core24_max_fsum_by_setting: Dict[str, Optional[float]] = {s_name: None for _, s_name, _ in SETTINGS}

    for machine in MACHINES:
        for block_id, comps in BLOCKS:
            expected_labels = tuple(sorted(("core24",) + comps))
            for s_short, s_name, tol in SETTINGS:
                fpath = raw_dir / machine / f"{block_id}_{s_short}.jsonl"
                if not fpath.exists():
                    if not args.allow_partial:
                        raise FileNotFoundError(f"Missing required official JSONL: {fpath}")
                    missing_files.append(str(fpath))
                    for comp in comps:
                        cells.append({
                            "cell_id": f"{machine}:{s_name}:{comp}",
                            "machine": machine,
                            "block": block_id,
                            "setting": s_name,
                            "tol": tol,
                            "comparator": comp,
                            "status": "MISSING",
                        })
                    continue

                records, _meta = load_block_file(fpath, problems_sha, s_name, expected_labels, manifest_problems)
                c24_times, c24_solved, c24_fs, c24_dem, c24_fsum_ex, c24_max_fsum = reduce_solver_times(
                    records["core24"], tol
                )
                core24_total_solves += NUM_PROBLEMS * NUM_REPEATS
                core24_false_solved_total += c24_fs
                core24_demoted_total += c24_dem
                core24_fsum_exceeded_total += c24_fsum_ex
                if c24_max_fsum is not None:
                    prev = core24_max_fsum_by_setting[s_name]
                    if prev is None or c24_max_fsum > prev:
                        core24_max_fsum_by_setting[s_name] = c24_max_fsum

                sh_c24 = shgeom10_py(c24_times)
                log_c24_arr = np.log(np.array(c24_times, dtype=np.float64) + SHIFT)
                sh_c24_boot = np.exp(np.mean(log_c24_arr[idx], axis=1)) - SHIFT

                for comp in comps:
                    comp_times, comp_solved, comp_fs, _comp_dem, comp_fsum_ex, _comp_max_fsum = reduce_solver_times(
                        records[comp], tol
                    )
                    sh_comp = shgeom10_py(comp_times)
                    d_point = math.log(sh_comp) - math.log(sh_c24)

                    log_comp_arr = np.log(np.array(comp_times, dtype=np.float64) + SHIFT)
                    sh_comp_boot = np.exp(np.mean(log_comp_arr[idx], axis=1)) - SHIFT
                    d_boot = np.log(sh_comp_boot) - np.log(sh_c24_boot)
                    p2_5 = float(np.percentile(d_boot, 2.5, method="linear"))
                    passed = p2_5 > 0.0

                    cells.append({
                        "cell_id": f"{machine}:{s_name}:{comp}",
                        "machine": machine,
                        "block": block_id,
                        "setting": s_name,
                        "tol": tol,
                        "comparator": comp,
                        "status": "PASS" if passed else "FAIL",
                        "shgeom10_core24": sh_c24,
                        "shgeom10_comp": sh_comp,
                        "ratio": sh_comp / sh_c24,
                        "d_point": d_point,
                        "p2_5": p2_5,
                        "fmt6": {
                            "shgeom10_core24": f"{sh_c24:.6f}",
                            "shgeom10_comp": f"{sh_comp:.6f}",
                            "d_point": f"{d_point:.6f}",
                            "p2_5": f"{p2_5:.6f}",
                        },
                        "core24_solved_105": c24_solved,
                        "comp_solved_105": comp_solved,
                        "core24_false_solved": c24_fs,
                        "comp_false_solved": comp_fs,
                        "core24_fsum_exceeded": c24_fsum_ex,
                        "comp_fsum_exceeded": comp_fsum_ex,
                    })

    cells.sort(key=lambda c: (c["machine"], c["setting"], c["comparator"]))
    graded = [c for c in cells if c["status"] != "MISSING"]
    passed_cnt = sum(1 for c in graded if c["status"] == "PASS")
    complete = len(graded) == 30 and len(missing_files) == 0 and core24_total_solves == 5670

    if not complete:
        verdict = "INCOMPLETE"
    elif passed_cnt == 30 and core24_false_solved_total == 0:
        verdict = "SOTA_MET"
    else:
        verdict = "NOT_MET"

    result = {
        "script": "judge_crosscheck.py",
        "seed_S": seed_S,
        "problems_sha256": problems_sha,
        "complete": complete,
        "missing_files": missing_files,
        "cells_graded": len(graded),
        "cells_passed": passed_cnt,
        "core24_total_solves": core24_total_solves,
        "core24_false_solved": core24_false_solved_total,
        "core24_demoted_by_adapter": core24_demoted_total,
        "core24_raw_false_solved": core24_false_solved_total + core24_demoted_total,
        "core24_fsum_gap_exceeded": core24_fsum_exceeded_total,
        "core24_max_duality_gap_fsum_by_setting": core24_max_fsum_by_setting,
        "official_verdict": verdict,
        "cells": cells,
    }

    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"=== Script B (judge_crosscheck.py) | verdict={verdict} | cells={passed_cnt}/{len(graded)} (complete={complete}) ===")
    print(
        f"Core24 solves={core24_total_solves} | false_solved={core24_false_solved_total} "
        f"| demoted={core24_demoted_total} | raw_fs={core24_false_solved_total + core24_demoted_total} "
        f"| fsum_exceeded={core24_fsum_exceeded_total}"
    )
    for c in cells:
        if c["status"] == "MISSING":
            print(f"  {c['cell_id']:40s}  MISSING")
        else:
            f6 = c["fmt6"]
            print(
                f"  {c['cell_id']:40s}  {c['status']:4s}  c24={f6['shgeom10_core24']}  "
                f"comp={f6['shgeom10_comp']}  x={c['ratio']:7.3f}  d={f6['d_point']}  p2.5={f6['p2_5']}  "
                f"ok={c['core24_solved_105']}/{c['comp_solved_105']}  fs={c['core24_false_solved']}/{c['comp_false_solved']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
