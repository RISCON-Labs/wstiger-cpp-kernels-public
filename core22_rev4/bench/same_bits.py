#!/usr/bin/env python3
"""Check that Rev 4 and Rev 3 return the same gradient bits and the same tape size.

  python3 -I same_bits.py TREE SUITE.json [SUITE.json ...]     # TREE from make_tree.py, already built
"""
import json
import subprocess
import sys


def run(tree, lib, args):
    out = subprocess.run([f"{tree}/build/bench/ws_bench_{lib}"] + [f"{k}={v}" for k, v in args.items()] + ["reps=1", "warmup=0"],
                         capture_output=True, text=True, check=True).stdout
    keys = ("mode", "problem_digest", "value", "grad_fnv", "tape_nodes", "tape_entries")
    return [tuple(json.loads(line)[k] for k in keys) for line in out.splitlines() if line.startswith("{")]


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    same = total = 0
    for f in sys.argv[2:]:
        with open(f, encoding="utf-8") as fh:
            suite = json.load(fh)
        for p in suite["accuracy"] + suite["timing"]:
            a, b = run(sys.argv[1], "wstiger_v3", p["args"]), run(sys.argv[1], "wstiger_v4", p["args"])
            assert a and len(a) == len(b)
            for x, y in zip(a, b):
                total += 1
                same += x == y
                if x != y:
                    print(f"differs: {p['id']} {x} {y}")
    print(f"same_bits: {same} of {total} gradients identical")
    return 0 if same == total else 1


if __name__ == "__main__":
    sys.exit(main())
