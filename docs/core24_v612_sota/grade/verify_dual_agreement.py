#!/usr/bin/env python3
"""Verify exact 6-decimal-place agreement between Script A and Script B per LOCK-v612.md §10."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FIELDS = ("shgeom10_core24", "shgeom10_comp", "d_point", "p2_5")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("score_a")
    ap.add_argument("score_b")
    ap.add_argument("--require-complete", action="store_true")
    args = ap.parse_args()

    a = json.loads(Path(args.score_a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.score_b).read_text(encoding="utf-8"))

    errors = []
    for k in (
        "seed_S",
        "problems_sha256",
        "complete",
        "cells_graded",
        "cells_passed",
        "core24_total_solves",
        "core24_false_solved",
        "core24_demoted_by_adapter",
        "core24_raw_false_solved",
        "core24_fsum_gap_exceeded",
        "official_verdict",
    ):
        if a.get(k) != b.get(k):
            errors.append(f"top-level mismatch {k}: A={a.get(k)!r} vs B={b.get(k)!r}")

    if args.require_complete and not (a.get("complete") is True and b.get("complete") is True):
        errors.append("incomplete run while --require-complete was set")

    ca = {(c["machine"], c["setting"], c["comparator"]): c for c in a["cells"]}
    cb = {(c["machine"], c["setting"], c["comparator"]): c for c in b["cells"]}
    if set(ca.keys()) != set(cb.keys()):
        errors.append(f"cell sets differ: {set(ca.keys()) ^ set(cb.keys())}")

    max_abs_diff = {f: 0.0 for f in FIELDS}
    matched_cells = 0
    for key in sorted(ca.keys()):
        cid = "/".join(key)
        xa, xb = ca[key], cb[key]
        if xa.get("status") != xb.get("status"):
            errors.append(f"{cid}: status A={xa.get('status')} vs B={xb.get('status')}")
            continue
        if xa.get("status") == "MISSING":
            continue
        matched_cells += 1
        for f in FIELDS:
            s_a = xa["fmt6"][f]
            s_b = xb["fmt6"][f]
            if s_a != s_b:
                errors.append(f"{cid}.{f}: fmt6 mismatch A={s_a} vs B={s_b}")
            diff = abs(float(xa[f]) - float(xb[f]))
            if diff > max_abs_diff[f]:
                max_abs_diff[f] = diff
        for aux in ("core24_solved_105", "comp_solved_105", "core24_false_solved", "comp_false_solved"):
            if xa.get(aux) != xb.get(aux):
                errors.append(f"{cid}.{aux}: A={xa.get(aux)} vs B={xb.get(aux)}")

    if errors:
        print("DUAL_AGREEMENT: FAIL")
        for e in errors:
            print("  ERROR:", e)
        return 1

    print(
        f"DUAL_AGREEMENT: PASS ({matched_cells} graded cells, verdict={a['official_verdict']}, "
        f"complete={a['complete']}, core24_fs={a['core24_false_solved']})"
    )
    for f in FIELDS:
        print(f"  max_abs_diff[{f}] = {max_abs_diff[f]:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
