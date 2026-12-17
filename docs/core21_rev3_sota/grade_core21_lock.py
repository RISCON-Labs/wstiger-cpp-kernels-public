#!/usr/bin/env python3
"""
Independent bootstrap grader for Core 21 SOTA lock.
Aggregates >= 3 fresh-process JSON runs per architecture, computes column/bitwidth-level
paired geometric mean speedup ratios + 10,000-resample percentile 95% CIs (seed = S),
and evaluates PASS/FAIL strictly against lock/core21/LOCK.md.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import numpy as np


def bootstrap_geomean_ratio(ratios: list[float], seed: int, n_boot: int = 10000) -> dict:
    arr = np.asarray(ratios, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "geomean": None, "ci95_lo": None, "ci95_hi": None, "wins": 0, "pass_gt_1": False}
    logs = np.log(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = logs[idx].mean(axis=1)
    lo, hi = np.percentile(np.exp(boot_means), [2.5, 97.5])
    gm = float(np.exp(logs.mean()))
    return {
        "n": int(arr.size),
        "geomean": round(gm, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "wins": int(np.sum(arr > 1.0)),
        "pass_gt_1": bool(lo > 1.0),
    }


def agg_suite(runs: list[dict], suite_key: str, id_key: str, competitors: list[str], seed: int) -> dict:
    # Take median across >=3 independent fresh-process runs per (item, codec)
    by_id: dict[str, dict[str, list[float]]] = {}
    cr_info: dict[str, dict[str, float]] = {}
    for run in runs:
        for row in run.get(suite_key, []):
            item_id = str(row[id_key])
            slot = by_id.setdefault(item_id, {"c21": []})
            slot["c21"].append(float(row["c21"]))
            for comp in competitors:
                if comp in row:
                    slot.setdefault(comp, []).append(float(row[comp]))
            cr_info[item_id] = {k: v for k, v in row.items() if k.startswith("cr")}

    out = {"items": len(by_id), "n_processes": len(runs), "comparisons": {}}
    for comp in competitors:
        ratios = []
        for item_id in sorted(by_id.keys()):
            if comp in by_id[item_id] and len(by_id[item_id][comp]) == len(runs):
                c21_med = float(np.median(by_id[item_id]["c21"]))
                comp_med = float(np.median(by_id[item_id][comp]))
                ratios.append(c21_med / comp_med)
        out["comparisons"][comp] = bootstrap_geomean_ratio(ratios, seed=seed)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--runs", nargs="+", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    if len(args.runs) < 3:
        raise SystemExit(f"ERROR: LOCK.md requires >= 3 fresh-process runs, got {len(args.runs)}")
    runs = [json.loads(p.read_text()) for p in args.runs]

    report = {
        "arch": args.arch,
        "seed": args.seed,
        "n_processes": len(runs),
        "a2_unpack": agg_suite(runs, "a2_unpack", "bw", ["fls", "tp4", "sc", "fp4"], args.seed),
        "a2_for": agg_suite(runs, "a2_for", "bw", ["fls", "tp4", "sc"], args.seed),
        "a2_delta_seq": agg_suite(runs, "a2_delta_seq", "bw", ["fls", "tp4", "sc", "fp4"], args.seed),
        "real_for": agg_suite(runs, "real_for", "col", ["fls", "tp4", "sc"], args.seed),
        "real_delta_seq": agg_suite(runs, "real_delta_seq", "col", ["fls", "tp4", "sc", "fp4"], args.seed),
    }

    # Evaluate strict LOCK.md gates for this arch
    claim1_pass = all(
        report["a2_delta_seq"]["comparisons"][c]["pass_gt_1"] for c in ["fls", "tp4", "sc", "fp4"]
    )
    claim2_fls_pass = (
        report["a2_unpack"]["comparisons"]["fls"]["pass_gt_1"]
        and report["a2_for"]["comparisons"]["fls"]["pass_gt_1"]
        and report["real_for"]["comparisons"]["fls"]["pass_gt_1"]
    )
    claim2_fp4_pass = report["a2_unpack"]["comparisons"]["fp4"]["pass_gt_1"]

    report["verdict_this_arch"] = {
        "claim_I_delta_seq_all4_pass": claim1_pass,
        "claim_II_vs_fastlanes_all3_pass": claim2_fls_pass,
        "claim_II_vs_fastpfor_a2_unpack_pass": claim2_fp4_pass,
    }
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["verdict_this_arch"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
