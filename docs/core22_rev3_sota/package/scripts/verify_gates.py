#!/usr/bin/env python3
"""wstiger-cpp-kernels Core 22 AAD: six-gate verifier.

  Gate 1  gradient accuracy vs complex-step / hand-written analytic adjoints; on the timing-size
          problems EVERY executable (ours, the archived engines, every competitor configuration
          and mode) is checked against directional complex-step, and a competitor configuration
          that fails is excluded from Gate 5 and named
  Gate 2  handle safety and negative controls (stale / no-tape / tamper must throw; CLI and
          comparator negative controls)
  Gate 3  0-ULP determinism (-O0 vs -O3 under -ffp-contract=off) + FMA divergence control
  Gate 4  peak tape memory bounds
  Gate 5  same-hardware speedup vs ALL compiled OSS competitors, paired bootstrap CI; every
          compiled competitor library family must have a valid configuration on every timing
          problem (an excluded family fails the gate, it is never silently dropped)
  Gate 6  zero-warning clean build + SHA-256 integrity of the frozen manifest

The engine under test is wstiger_v3 (Core 22 AAD, layout revision 3); wstiger_v1 and
wstiger_v2 (archived revisions 1 and 2) are reported and never gating.

Every gate is computed from executables built by scripts/build_bench.sh and
scripts/build_tests.sh with one compiler and one flag set. The pass criteria are the ones
written in GROUND_TRUTH_SPEC.md; this script only measures and compares.

  python3 -I scripts/verify_gates.py                      # DEV suite
  python3 -I scripts/verify_gates.py --suite FILE.json    # another suite (full / holdout)

Exit status: 0 only if all six gates pass, 1 if any gate fails, 2 on a usage or setup error.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from array import array

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABS_TOL = 1e-11
REL_TOL = 1e-10
OURS = "wstiger_v3"  # Core 22 AAD, layout revision 3 (the engine under test)
# archived engines (bench_sota/ref/qc_v1, bench_sota/ref/qc_v2): reported, never gating
INFORMATIONAL = {"wstiger_v1", "wstiger_v2"}
FAMILY = {  # executable label -> competitor library family
    "codipack_jlin": "CoDiPack", "codipack_jidx": "CoDiPack", "codipack_plin": "CoDiPack", "codipack_pidx": "CoDiPack",
    "xad": "XAD", "xad_fast": "XAD", "adept": "Adept", "stanmath": "Stan Math", "cppad": "CppAD", "enzyme": "Enzyme",
}
MANIFEST = "frozen_core22_v3_sha256.txt"
TIMING_MODES = ("rewind", "mono", "checkpoint", "replay", "replay_opt")


def external_families(libs):
    """Competitor library families among the given executable labels (ours and archived engines excluded)."""
    return sorted({FAMILY[l] for l in libs if l in FAMILY})


def sh(cmd, timeout=600, env=None, cwd=ROOT):
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=e, cwd=cwd)
    return p.returncode, p.stdout, p.stderr


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_doubles(path):
    a = array("d")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return a


def kv(args):
    return [f"{k}={v}" for k, v in args.items()]


def bench(exe, args, extra=None, timeout=300):
    """Run one benchmark executable; return (rc, [json records], stderr)."""
    rc, out, err = sh([exe] + kv(args) + (extra or []), timeout=timeout)
    recs = []
    if rc == 0:
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("{"):
                recs.append(json.loads(line))
    return rc, recs, err.strip()


def compare(g, ref):
    """Componentwise criterion of GROUND_TRUTH_SPEC.md: |g-r| <= 1e-11 OR |g-r| <= 1e-10*|r|.

    max_abs is the largest absolute error. max_rel is the largest relative error among the
    components whose absolute error exceeds 1e-11, i.e. those that rely on the relative
    clause (0 when every component already satisfies the absolute clause)."""
    if len(g) != len(ref):
        return {"ok": False, "max_abs": float("inf"), "max_rel": float("inf"), "bad": len(ref), "n": len(ref)}
    max_abs = max_rel = 0.0
    bad = 0
    for a, b in zip(g, ref):
        if not (math.isfinite(a) and math.isfinite(b)):
            bad += 1
            max_abs = float("inf")
            continue
        d = abs(a - b)
        max_abs = max(max_abs, d)
        if d > ABS_TOL and b != 0.0:
            max_rel = max(max_rel, d / abs(b))
        if not (d <= ABS_TOL or d <= REL_TOL * abs(b)):
            bad += 1
    return {"ok": bad == 0, "max_abs": max_abs, "max_rel": max_rel, "bad": bad, "n": len(ref)}


def bootstrap_ci(ratios, n_boot=10000, seed=20261206):
    """Percentile bootstrap CI of the geometric mean of paired per-round ratios."""
    logs = [math.log(r) for r in ratios]
    rng = random.Random(seed)
    n = len(logs)
    means = []
    for _ in range(n_boot):
        means.append(sum(logs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return math.exp(sum(logs) / n), math.exp(lo), math.exp(hi)


class Ctx:
    def __init__(self, a, suite):
        self.a = a
        self.suite = suite
        self.bdir = os.path.join(ROOT, a.build_dir)
        self.odir = os.path.join(ROOT, a.out_dir)
        os.makedirs(self.odir, exist_ok=True)
        self.exes = {}
        self.modes = {}    # lib -> modes it reports
        self.invalid = {}  # (lib, mode) -> reason, competitor configurations excluded from Gate 5

    def exe(self, lib, variant=""):
        d = self.bdir + variant
        return os.path.join(d, "ws_ref" if lib == "ref" else f"ws_bench_{lib}")

    def discover(self):
        for f in sorted(os.listdir(self.bdir)):
            if f.startswith("ws_bench_"):
                self.exes[f[len("ws_bench_"):]] = os.path.join(self.bdir, f)
        tiny = {"workload": 1, "steps": 2, "samples": 2}
        for lib, exe in self.exes.items():
            rc, recs, _ = bench(exe, tiny, ["reps=1", "warmup=0"])
            self.modes[lib] = [r["mode"] for r in recs] if rc == 0 else []

    def mode_arg(self, lib):
        keep = [m for m in self.modes.get(lib, []) if m not in self.skip_modes(lib)]
        return ["modes=" + ",".join(keep)] if keep and len(keep) != len(self.modes.get(lib, [])) else []

    def skip_modes(self, lib):
        return self.suite.get("skip_modes", {}).get(lib, [])


# --------------------------------------------------------------------------------------------- Gate 6
def source_stamp():
    h = hashlib.sha256()
    roots = ["bench_sota", "wstiger-cpp-kernels/core22_aad", "wstiger-cpp-kernels/tests/test_aad.cpp",
             "wstiger-cpp-kernels/tests/test_negative_controls.cpp", "wstiger-cpp-kernels/bench/bench_aad.cpp",
             "scripts/build_bench.sh", "scripts/build_tests.sh"]
    files = []
    for r in roots:
        p = os.path.join(ROOT, r)
        if os.path.isfile(p):
            files.append(p)
        else:
            for d, _, fs in os.walk(p):
                files += [os.path.join(d, f) for f in fs]
    for f in sorted(files):
        h.update(f.encode())
        h.update(sha256_file(f).encode())
    tb = os.path.join(ROOT, "third_party", "_tarballs")
    if os.path.isdir(tb):
        for f in sorted(os.listdir(tb)):
            h.update(f.encode())
    return h.hexdigest()


def gate6(c):
    det, ok = [], True
    stamp_path = os.path.join(ROOT, "build", ".gates_build_stamp")
    stamp = source_stamp()
    have = os.path.exists(stamp_path) and open(stamp_path).read().strip() == stamp
    builds = [
        ("bench -O3 contract=off", ["bash", "scripts/build_bench.sh"], {"WS_OUT": c.a.build_dir}),
        ("bench -O0 contract=off (ours)", ["bash", "scripts/build_bench.sh", OURS], {"WS_OPT": "-O0", "WS_OUT": c.a.build_dir + "_O0"}),
        ("bench -O3 contract=fast (ours)", ["bash", "scripts/build_bench.sh", OURS], {"WS_FPC": "fast", "WS_OUT": c.a.build_dir + "_fma"}),
        ("tests (-Wall -Wextra -Werror)", ["bash", "scripts/build_tests.sh"], {"WS_OUT": "build/tests"}),
    ]
    if have and not c.a.rebuild:
        det.append("build: sources unchanged since the last clean build (stamp match); reusing executables")
    else:
        for name, cmd, env in builds:
            rc, out, err = sh(cmd, env=env, timeout=900)
            tail = (out.strip().splitlines() or ["(no output)"])[-1]
            fails = [l for l in out.splitlines() if l.startswith(("FAILED", "unknown"))]
            skipped = [l for l in out.splitlines() if l.startswith("skipped")]
            det.append(f"build {name}: rc={rc} {tail}" + (f" | {'; '.join(skipped)}" if skipped else ""))
            # a competitor that is not installed is reported, not a build failure of this package
            if fails or (rc != 0 and not skipped):
                ok = False
                det += fails
        if ok:
            with open(stamp_path, "w") as f:
                f.write(stamp + "\n")
    # warnings: every build log must be free of compiler warnings
    warn = 0
    for d in (c.a.build_dir, c.a.build_dir + "_O0", c.a.build_dir + "_fma", "build/tests"):
        ld = os.path.join(ROOT, d, "logs")
        if not os.path.isdir(ld):
            ok = False
            det.append(f"missing build logs: {d}/logs")
            continue
        for f in os.listdir(ld):
            if f.endswith(".log") and "warning:" in open(os.path.join(ld, f), errors="replace").read():
                warn += 1
                det.append(f"compiler warning in {d}/logs/{f}")
    if warn:
        ok = False
    c.discover()
    fams = external_families(c.exes)
    det.append(f"executables: {', '.join(sorted(c.exes))}")
    det.append(f"external competitor libraries compiled: {len(fams)} ({', '.join(fams)})")
    if OURS not in c.exes or not os.path.exists(c.exe("ref")):
        ok = False
        det.append(f"missing ws_bench_{OURS} or ws_ref")
    if len(fams) < 3:
        ok = False
        det.append("fewer than 3 external competitor libraries are compiled")
    # SHA-256 integrity of the frozen manifest
    mpath = os.path.join(ROOT, MANIFEST)
    n_ok = n_bad = 0
    if not os.path.exists(mpath):
        if c.a.allow_unfrozen:
            det.append(f"{MANIFEST}: not present (development run, --allow-unfrozen)")
        else:
            ok = False
            det.append(f"{MANIFEST}: missing")
    else:
        for line in open(mpath):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            want, rel = line[:64], line[66:]
            fp = os.path.join(ROOT, rel)
            if os.path.isfile(fp) and sha256_file(fp) == want:
                n_ok += 1
            else:
                n_bad += 1
                det.append(f"manifest mismatch: {rel}")
        det.append(f"{MANIFEST}: {n_ok} files match, {n_bad} mismatch")
        if n_bad or n_ok == 0:
            ok = False
    return {"pass": ok, "details": det, "metrics": {"families": fams, "manifest_ok": n_ok, "manifest_bad": n_bad}}


# --------------------------------------------------------------------------------------------- Gate 1
def gate1(c):
    det, ok, rows = [], True, []
    worst_abs = worst_rel = 0.0
    digests_ok = True
    for prob in c.suite["accuracy"]:
        pre = os.path.join(c.odir, prob["id"])
        rc, recs, err = bench(c.exe("ref"), prob["args"], ["modes=cs,analytic", f"out={pre}"])
        if rc != 0:
            return {"pass": False, "details": [f"{prob['id']}: ws_ref failed rc={rc} {err}"], "metrics": {}}
        ref = {r["mode"]: r for r in recs}
        cs = read_doubles(ref["cs"]["grad_file"])
        digest = ref["cs"]["problem_digest"]
        an = read_doubles(ref["analytic"]["grad_file"]) if ref["analytic"].get("available") else None
        if an is not None:
            r = compare(an, cs)
            rows.append((prob["id"], "analytic-vs-cs", r))
            if not r["ok"]:
                ok = False
                det.append(f"{prob['id']}: hand-written adjoint disagrees with complex-step (max_abs {r['max_abs']:.2e})")
        for lib, exe in sorted(c.exes.items()):
            rc, recs, err = bench(exe, prob["args"], ["reps=1", "warmup=0", f"out={pre}"])
            if rc != 0:
                if lib == OURS:
                    ok = False
                    det.append(f"{prob['id']}: {lib} failed rc={rc} {err[:120]}")
                else:
                    for m in ("rewind", "mono", "checkpoint", "replay", "replay_opt"):
                        c.invalid[(lib, m)] = f"failed on {prob['id']} (rc={rc})"
                continue
            for r in recs:
                g = read_doubles(r["grad_file"])
                cmp_ = compare(g, cs)
                same = r["problem_digest"] == digest
                digests_ok = digests_ok and same
                if lib == OURS:
                    rows.append((prob["id"], f"{lib}/{r['mode']}-vs-cs", cmp_))
                    worst_abs = max(worst_abs, cmp_["max_abs"])
                    worst_rel = max(worst_rel, cmp_["max_rel"])
                    if not cmp_["ok"] or not same:
                        ok = False
                        det.append(f"{prob['id']}: {lib}/{r['mode']} max_abs {cmp_['max_abs']:.2e} max_rel {cmp_['max_rel']:.2e} "
                                   f"bad {cmp_['bad']}/{cmp_['n']} digest_same={same}")
                    if an is not None:
                        ra = compare(g, an)
                        if not ra["ok"]:
                            ok = False
                            det.append(f"{prob['id']}: {lib}/{r['mode']} disagrees with the analytic adjoint ({ra['max_abs']:.2e})")
                elif not cmp_["ok"] or not same:
                    c.invalid[(lib, r["mode"])] = f"gradient mismatch on {prob['id']} (max_abs {cmp_['max_abs']:.2e})"
    # timing-size problems: directional complex-step, for EVERY executable (ours, the archived
    # engines and every competitor configuration in every mode it runs in Gate 5). A competitor
    # configuration whose timing-size gradient fails is excluded from Gate 5 and named here.
    csdir_rows = {}
    for prob in c.suite["timing"]:
        pre = os.path.join(c.odir, prob["id"])
        dirs = c.suite.get("csdir_dirs", 8)
        rc, recs, err = bench(c.exe("ref"), prob["args"], ["modes=csdir", f"dirs={dirs}", f"out={pre}"], timeout=900)
        if rc != 0:
            return {"pass": False, "details": det + [f"{prob['id']}: ws_ref csdir failed rc={rc} {err}"], "metrics": {}}
        dval = read_doubles(pre + ".ref.csdir.vals")
        dmat = read_doubles(pre + ".ref.csdir.dirs")
        digest = recs[0]["problem_digest"] if recs else None
        for lib, exe in sorted(c.exes.items()):
            rc, recs, err = bench(exe, prob["args"], ["reps=1", "warmup=0", f"out={pre}"] + c.mode_arg(lib), timeout=900)
            if rc != 0:
                if lib == OURS:
                    ok = False
                    det.append(f"{prob['id']}: {OURS} failed rc={rc}")
                else:
                    for m in TIMING_MODES:
                        c.invalid.setdefault((lib, m), f"failed on timing problem {prob['id']} (rc={rc})")
                    csdir_rows[(prob["id"], lib, "*")] = {"ok": False, "worst": float("inf"), "rc": rc}
                continue
            for r in recs:
                g = read_doubles(r["grad_file"])
                n = len(g)
                worst = 0.0
                first_bad = None
                good = len(g) * len(dval) == len(dmat) and n > 0
                for d in range(len(dval)):
                    if not good:
                        worst = float("inf")
                        break
                    row = dmat[d * n:(d + 1) * n]
                    dot = math.fsum(gi * di for gi, di in zip(g, row))
                    scale = math.fsum(abs(gi * di) for gi, di in zip(g, row))
                    err_d = abs(dot - dval[d])
                    tol = ABS_TOL + REL_TOL * scale
                    if not math.isfinite(err_d):
                        err_d = float("inf")
                    worst = max(worst, err_d / tol)
                    if err_d > tol and first_bad is None:
                        first_bad = f"direction {d}: |g.d - cs| = {err_d:.2e} > {tol:.2e}"
                same = digest is None or r["problem_digest"] == digest
                digests_ok = digests_ok and same
                passed = worst <= 1.0 and same
                csdir_rows[(prob["id"], lib, r["mode"])] = {"ok": passed, "worst": worst}
                if lib == OURS:
                    rows.append((prob["id"], f"{lib}/{r['mode']}-vs-csdir",
                                 {"ok": passed, "max_abs": worst, "max_rel": 0.0, "bad": 0, "n": len(dval)}))
                    if not passed:
                        ok = False
                        det.append(f"{prob['id']}: {OURS}/{r['mode']} {first_bad or 'problem digest differs'}")
                elif not passed:
                    c.invalid.setdefault((lib, r["mode"]), f"timing-size gradient fails csdir on {prob['id']} "
                                                          f"({first_bad or 'problem digest differs'})")
    n_comp = sum(1 for k in csdir_rows if k[1] != OURS)
    n_comp_ok = sum(1 for k, v in csdir_rows.items() if k[1] != OURS and v["ok"])
    det.append(f"timing-size directional complex-step ({c.suite.get('csdir_dirs', 8)} directions): {n_comp_ok}/{n_comp} "
               f"competitor and archived-engine (problem, configuration, mode) gradients within tolerance")
    if not digests_ok:
        det.append("problem digests differ between executables (instances are not identical)")
    n_rows = len(rows)
    n_pass = sum(1 for r in rows if r[2]["ok"])
    det.insert(0, f"{n_pass}/{n_rows} comparisons within tolerance (|g-r| <= {ABS_TOL:g} or <= {REL_TOL:g}*|r|); "
                  f"{OURS} worst max_abs {worst_abs:.2e}, worst max_rel {worst_rel:.2e} over {len(c.suite['accuracy'])} accuracy problems")
    if c.invalid:
        det.append("competitor configurations excluded from Gate 5: " + "; ".join(f"{k[0]}/{k[1]}: {v}" for k, v in sorted(c.invalid.items())))
    return {"pass": ok and n_rows > 0, "details": det,
            "metrics": {"comparisons": n_rows, "passed": n_pass, "worst_max_abs": worst_abs, "worst_max_rel": worst_rel,
                        "timing_csdir": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(csdir_rows.items())},
                        "excluded_from_gate5": {f"{k[0]}/{k[1]}": v for k, v in sorted(c.invalid.items())}}}


# --------------------------------------------------------------------------------------------- Gate 2
def gate2(c):
    det, ok = [], True
    tdir = os.path.join(ROOT, "build", "tests")

    def expect(name, cmd, want_rc, must_contain=None, timeout=300):
        nonlocal ok
        rc, out, err = sh(cmd, timeout=timeout)
        good = rc == want_rc and (must_contain is None or must_contain in out + err)
        det.append(f"{'ok  ' if good else 'FAIL'} {name}: rc={rc} (want {want_rc})")
        if not good:
            ok = False
        return out

    expect("test_aad (stale / foreign / no-tape / tamper / limits / non-finite / identity model)",
           [os.path.join(tdir, "test_aad")], 0, "core22 aad: all tests passed")
    expect("test_negative_controls (existing suite, unmodified source)",
           [os.path.join(tdir, "test_negative_controls")], 0, "ALL 5/5 negative-control suites")
    expect("bench_aad multi-thread smoke (1 vs N threads consistency)",
           [os.path.join(tdir, "bench_aad"), "2000", "64"], 0, "(ok)")
    expect("test_aad rejects an unknown argument", [os.path.join(tdir, "test_aad"), "--bogus"], 2)
    exe = c.exes[OURS]
    base = ["workload=1", "steps=4", "samples=2", "reps=1", "warmup=0"]
    expect("bench rejects an unknown key", [exe] + base + ["bogus=1"], 2)
    expect("bench rejects a duplicate key", [exe] + base + ["steps=5"], 2)
    expect("bench rejects a malformed integer", [exe, "workload=1", "steps=4x", "samples=2"], 2)
    expect("bench rejects an out-of-range workload", [exe, "workload=9", "samples=2"], 2)
    expect("bench rejects an unknown mode", [exe] + base + ["modes=nope"], 2)
    expect("bench rejects a bare word", [exe] + base + ["fast"], 2)
    expect("ws_ref rejects an unknown mode", [c.exe("ref")] + base[:3] + ["modes=nope"], 2)
    # comparator negative controls: the accuracy check must reject a wrong gradient
    prob = c.suite["accuracy"][0]
    pre = os.path.join(c.odir, "nc_" + prob["id"])
    bench(c.exe("ref"), prob["args"], ["modes=cs", f"out={pre}"])
    cs = read_doubles(pre + ".ref.cs.grad")
    bumped = array("d", cs)
    k = max(range(len(bumped)), key=lambda i: abs(bumped[i]))
    bumped[k] *= 1.0 + 1e-8
    wrong_seed = dict(prob["args"])
    wrong_seed["seed"] = int(wrong_seed.get("seed", 1)) + 1
    bench(c.exe("ref"), wrong_seed, ["modes=cs", f"out={pre}_other"])
    other = read_doubles(pre + "_other.ref.cs.grad")
    c1 = not compare(bumped, cs)["ok"]
    c2 = not compare(other, cs)["ok"]
    c3 = compare(cs, cs)["ok"]
    for name, good in (("comparator rejects a 1e-8 relative perturbation", c1),
                       ("comparator rejects the gradient of a different seed", c2),
                       ("comparator accepts an identical gradient", c3)):
        det.append(f"{'ok  ' if good else 'FAIL'} {name}")
        ok = ok and good
    return {"pass": ok, "details": det, "metrics": {"checks": len(det)}}


# --------------------------------------------------------------------------------------------- Gate 3
def gate3(c):
    det, ok = [], True
    o3, o0, fma = c.exes[OURS], c.exe(OURS, "_O0"), c.exe(OURS, "_fma")
    probs = c.suite["accuracy"] + c.suite["timing"]
    n_cmp = n_fma_diff = 0
    fma_max_rel = 0.0
    for prob in probs:
        pre = os.path.join(c.odir, "det_" + prob["id"])
        res = {}
        for tag, exe in (("O3", o3), ("O0", o0), ("O3b", o3), ("fma", fma)):
            rc, recs, err = bench(exe, prob["args"], ["reps=1", "warmup=0", f"out={pre}_{tag}"], timeout=900)
            if rc != 0:
                return {"pass": False, "details": det + [f"{prob['id']}: {tag} build failed to run (rc={rc}) {err[:100]}"], "metrics": {}}
            res[tag] = {r["mode"]: r for r in recs}
        for mode in res["O3"]:
            a, b, a2, f = res["O3"][mode], res["O0"][mode], res["O3b"][mode], res["fma"][mode]
            n_cmp += 1
            same = (a["grad_fnv"] == b["grad_fnv"] and float(a["value"]).hex() == float(b["value"]).hex())
            rerun = a["grad_fnv"] == a2["grad_fnv"]
            if not same or not rerun:
                ok = False
                det.append(f"{prob['id']}/{mode}: O0-vs-O3 bit-identical={same} run-to-run={rerun}")
            if f["grad_fnv"] != a["grad_fnv"]:
                n_fma_diff += 1
                g0 = read_doubles(a["grad_file"])
                g1 = read_doubles(f["grad_file"])
                norm = max(abs(x) for x in g0)
                if norm > 0.0:
                    fma_max_rel = max(fma_max_rel, max(abs(x - y) for x, y in zip(g0, g1)) / norm)
    tdir = os.path.join(ROOT, "build", "tests")
    d3 = sh([os.path.join(tdir, "test_aad"), "--digest"])[1].strip()
    d0 = sh([os.path.join(tdir, "test_aad_O0"), "--digest"])[1].strip()
    if not d3 or d3 != d0:
        ok = False
        det.append(f"test_aad --digest differs: O3 '{d3}' vs O0 '{d0}'")
    det.insert(0, f"{n_cmp} (problem, mode) gradients bit-identical between -O0 and -O3 under -ffp-contract=off and across two runs: "
                  f"{'yes' if ok else 'NO'}; test_aad --digest O0 == O3: {d3 == d0 and bool(d3)}")
    # FMA divergence control: contraction must be shown to change bits (so the check is sensitive)
    # and the change must stay at rounding level.
    fma_ok = n_fma_diff >= 1 and fma_max_rel <= 1e-9
    det.append(f"FMA divergence control (-ffp-contract=fast): {n_fma_diff}/{n_cmp} gradients change bits, "
               f"max |dg| / max|g| = {fma_max_rel:.2e} (need >= 1 changed and <= 1e-9): {'ok' if fma_ok else 'FAIL'}")
    return {"pass": ok and fma_ok, "details": det,
            "metrics": {"compared": n_cmp, "fma_changed": n_fma_diff, "fma_max_rel": fma_max_rel}}


# --------------------------------------------------------------------------------------------- Gate 4
def gate4(c):
    det, ok, rows = [], True, []
    for prob in c.suite["timing"]:
        args = dict(prob["args"])
        rc, recs, _ = bench(c.exes[OURS], args, ["reps=1", "warmup=0", "phases=1", "modes=rewind,mono"], timeout=900)
        if rc != 0:
            return {"pass": False, "details": [f"{prob['id']}: {OURS} failed"], "metrics": {}}
        rw = next(r for r in recs if r["mode"] == "rewind")
        mono = next(r for r in recs if r["mode"] == "mono")
        small = dict(args)
        small["samples"] = 2
        rc, recs2, _ = bench(c.exes[OURS], small, ["reps=1", "warmup=0", "phases=1", "modes=rewind"], timeout=900)
        rw2 = recs2[0]
        # (a) structural bound: 12 bytes per dependency, 12 bytes per node (end offset + adjoint),
        #     identity segments within 4 KiB
        for r in (rw, mono):
            bound = 12 * r["tape_entries"] + 12 * r["tape_nodes"] + 4096
            good = 0 < r["tape_bytes"] <= bound
            ok = ok and good
            if not good:
                det.append(f"{prob['id']}/{r['mode']}: {r['tape_bytes']} bytes exceeds structural bound {bound}")
        # (b) pathwise memory does not grow with the number of samples
        grow = rw["tape_bytes"] / max(1, rw2["tape_bytes"])
        good_b = grow <= 1.25
        ok = ok and good_b
        # (c) against CoDiPack's Jacobian tape payload for the same recording, when it is built
        ratio = None
        if "codipack_jlin" in c.exes:
            rc, rc_recs, _ = bench(c.exes["codipack_jlin"], args, ["reps=1", "warmup=0", "phases=1", "modes=rewind"], timeout=900)
            if rc == 0 and rc_recs and rc_recs[0]["tape_bytes"] > 0:
                ratio = rw["tape_bytes"] / rc_recs[0]["tape_bytes"]
                if ratio > 1.15:
                    ok = False
                    det.append(f"{prob['id']}: peak {rw['tape_bytes']} bytes is {ratio:.3f}x CoDiPack's payload (> 1.15)")
        rows.append({"id": prob["id"], "rewind_bytes": rw["tape_bytes"], "mono_bytes": mono["tape_bytes"],
                     "rewind_nodes": rw["tape_nodes"], "rewind_entries": rw["tape_entries"],
                     "growth_vs_2_samples": grow, "ratio_vs_codipack_jlin": ratio})
        det.append(f"{prob['id']}: rewind peak {rw['tape_bytes']} B ({rw['tape_nodes']} nodes, {rw['tape_entries']} deps), "
                   f"mono {mono['tape_bytes']} B, x{grow:.3f} vs 2 samples{'' if good_b else ' (FAIL > 1.25)'}"
                   + (f", x{ratio:.3f} of CoDiPack jlin payload" if ratio else ""))
    return {"pass": ok, "details": det, "metrics": {"rows": rows}}


# --------------------------------------------------------------------------------------------- Gate 5
def gate5(c):
    det, ok = [], True
    rounds, reps, warm = c.suite.get("rounds", 5), c.suite.get("reps", 3), c.suite.get("warmup", 1)
    libs = sorted(c.exes)
    compiled_fams = external_families(libs)  # every family compiled in Gate 6 (same executable set)
    missing_fams = {}
    table = {}
    for prob in c.suite["timing"]:
        best = {}  # (lib, mode) -> [per-round best time]
        primal = []
        for rnd in range(rounds):
            order = libs[rnd % len(libs):] + libs[:rnd % len(libs)]  # rotate the start to spread drift
            for lib in order:
                extra = [f"reps={reps}", f"warmup={warm}"] + c.mode_arg(lib)
                rc, recs, err = bench(c.exes[lib], prob["args"], extra, timeout=900)
                if rc != 0:
                    if lib == OURS:
                        return {"pass": False, "details": [f"{prob['id']}: {OURS} failed rc={rc} {err[:100]}"], "metrics": {}}
                    c.invalid[(lib, "*")] = f"failed on {prob['id']} (rc={rc})"
                    continue
                for r in recs:
                    best.setdefault((lib, r["mode"]), []).append(min(r["times_ns"]))
            rc, recs, _ = bench(c.exe("ref"), prob["args"], [f"reps={reps}", f"warmup={warm}", "modes=primal"], timeout=900)
            if rc == 0 and recs:
                primal.append(min(recs[0]["times_ns"]))

        def best_mode(lib):
            cands = [(statistics.median(v), k[1], v) for k, v in best.items()
                     if k[0] == lib and len(v) == rounds
                     and (lib, k[1]) not in c.invalid and (lib, "*") not in c.invalid]
            return min(cands) if cands else None

        ours = best_mode(OURS)
        if ours is None:
            return {"pass": False, "details": [f"{prob['id']}: no valid {OURS} timing"], "metrics": {}}
        t_primal = statistics.median(primal) if primal else float("nan")
        prow = {"ours_ms": ours[0] / 1e6, "ours_mode": ours[1], "primal_ms": t_primal / 1e6,
                "ours_over_primal": ours[0] / t_primal if primal else None, "competitors": {}}
        det.append(f"{prob['id']}: {OURS}/{ours[1]} {ours[0] / 1e6:.3f} ms (plain double evaluation {t_primal / 1e6:.3f} ms, "
                   f"gradient/primal {ours[0] / t_primal:.2f}x)")
        for lib in libs:
            if lib == OURS:
                continue
            bm = best_mode(lib)
            if bm is None:
                why = c.invalid.get((lib, "*")) or "; ".join(sorted({v for k, v in c.invalid.items() if k[0] == lib})) \
                    or "no mode completed every round"
                prow["competitors"][lib] = {"valid": False, "reason": why, "gating": lib not in INFORMATIONAL}
                det.append(f"    {lib:<14} no valid configuration ({why})")
                continue
            ratios = [x / y for x, y in zip(bm[2], ours[2])]
            gm, lo, hi = bootstrap_ci(ratios)
            gating = lib not in INFORMATIONAL
            won = lo > 1.0
            prow["competitors"][lib] = {"valid": True, "mode": bm[1], "ms": bm[0] / 1e6, "speedup": gm, "ci_lo": lo,
                                        "ci_hi": hi, "gating": gating, "pass": won}
            det.append(f"    {lib:<14} {bm[1]:<10} {bm[0] / 1e6:8.3f} ms  speedup {gm:5.2f}x  CI95 [{lo:.2f}, {hi:.2f}]"
                       f"{'' if gating else '  (informational)'}{'' if won or not gating else '  FAIL'}")
            if gating and not won:
                ok = False
        # Every compiled external library family must take part on every timing problem: a family
        # all of whose configurations are excluded (failed run, gradient mismatch in Gate 1, no
        # mode completing every round) fails the gate instead of silently leaving the comparison.
        for fam in compiled_fams:
            valid = [l for l in libs if FAMILY.get(l) == fam and prow["competitors"].get(l, {}).get("valid")]
            if not valid:
                ok = False
                missing_fams.setdefault(fam, []).append(prob["id"])
                det.append(f"    FAIL family {fam}: no valid configuration on {prob['id']}")
        prow["families_valid"] = sorted({FAMILY[l] for l in libs if l in FAMILY and prow["competitors"].get(l, {}).get("valid")})
        table[prob["id"]] = prow
    det.insert(0, f"paired bootstrap over {rounds} rounds (per-round best of {reps} repeats, {warm} warm-up), "
                  f"competitor = best valid mode per library; pass needs CI95 lower bound > 1.0 for every "
                  f"competitor on every timing problem AND a valid configuration of every compiled library family "
                  f"on every timing problem; libraries: {', '.join(compiled_fams)}")
    if len(compiled_fams) < 3:
        ok = False
        det.append("fewer than 3 external competitor libraries are compiled")
    if missing_fams:
        det.append("families without a valid configuration: " + "; ".join(f"{f}: {', '.join(p)}" for f, p in sorted(missing_fams.items())))
    return {"pass": ok, "details": det, "metrics": {"table": table, "rounds": rounds, "reps": reps,
                                                    "families_compiled": compiled_fams,
                                                    "families_missing": missing_fams}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default=os.path.join("bench_sota", "suites", "dev.json"))
    ap.add_argument("--build-dir", default=os.path.join("build", "bench"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--json", default=None, help="where to write the full JSON report")
    ap.add_argument("--rebuild", action="store_true", help="rebuild even if the source stamp matches")
    ap.add_argument("--allow-unfrozen", action="store_true",
                    help="development only: do not fail Gate 6 when the frozen manifest does not exist yet")
    ap.add_argument("--gates", default="6,1,2,3,4,5", help="comma list of gates to run (default: all)")
    a = ap.parse_args()
    try:
        suite = json.load(open(os.path.join(ROOT, a.suite) if not os.path.isabs(a.suite) else a.suite))
        for key in ("name", "accuracy", "timing"):
            if key not in suite:
                raise ValueError(f"suite is missing '{key}'")
        if not suite["accuracy"] or not suite["timing"]:
            raise ValueError("suite needs at least one accuracy and one timing problem")
    except Exception as e:  # noqa: BLE001
        print(f"setup error: cannot load suite: {e}", file=sys.stderr)
        return 2
    if a.out_dir is None:
        a.out_dir = os.path.join("build", "gates_" + suite["name"])
    c = Ctx(a, suite)
    want = [g.strip() for g in a.gates.split(",") if g.strip()]
    names = {"1": ("Gradient accuracy", gate1), "2": ("Handle safety & negative controls", gate2),
             "3": ("0-ULP determinism + FMA divergence control", gate3), "4": ("Peak tape memory bound", gate4),
             "5": ("Same-hardware speedup vs all competitors", gate5), "6": ("Clean build + SHA-256 integrity", gate6)}
    report = {"suite": suite["name"], "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "host": {"platform": platform.platform(), "machine": platform.machine(),
                       "cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"])[1].strip() if sys.platform == "darwin" else platform.processor(),
                       "compiler": (sh([os.environ.get("WS_CXX", "clang++"), "--version"])[1].splitlines() or ["?"])[0]},
              "gates": {}}
    t_all = time.time()
    t_measure = 0.0
    all_ok = True
    for g in want:
        if g not in names:
            print(f"setup error: unknown gate '{g}'", file=sys.stderr)
            return 2
        if g != "6" and not c.exes:
            c.discover()
            if OURS not in c.exes:
                print("setup error: executables are not built (run Gate 6 first)", file=sys.stderr)
                return 2
        t0 = time.time()
        try:
            res = names[g][1](c)
        except Exception as e:  # noqa: BLE001  (a crashed gate is a failed gate)
            res = {"pass": False, "details": [f"gate crashed: {type(e).__name__}: {e}"], "metrics": {}}
        res["seconds"] = round(time.time() - t0, 2)
        if g != "6":
            t_measure += res["seconds"]
        report["gates"][g] = {"name": names[g][0], **res}
        all_ok = all_ok and res["pass"]
        print(f"[Gate {g}] {names[g][0]}: {'PASS' if res['pass'] else 'FAIL'} ({res['seconds']} s)")
        for line in res["details"]:
            print("    " + line)
    report["all_pass"] = all_ok and sorted(want) == ["1", "2", "3", "4", "5", "6"]
    report["seconds_total"] = round(time.time() - t_all, 2)
    report["seconds_measurement"] = round(t_measure, 2)
    jpath = a.json or os.path.join(a.out_dir, f"gates_{suite['name']}.json")
    jpath = jpath if os.path.isabs(jpath) else os.path.join(ROOT, jpath)
    os.makedirs(os.path.dirname(jpath), exist_ok=True)
    with open(jpath, "w") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    n_pass = sum(1 for g in report["gates"].values() if g["pass"])
    print(f"SUMMARY suite={suite['name']} gates_passed={n_pass}/{len(want)} all_six_pass={report['all_pass']} "
          f"measurement_seconds={report['seconds_measurement']} report={os.path.relpath(jpath, ROOT)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
