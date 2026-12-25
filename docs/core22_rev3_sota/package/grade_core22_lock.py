#!/usr/bin/env python3
"""wstiger-cpp-kernels Core 22 AAD (layout revision 3) pre-lock grader.

  python3 -I grade_core22_lock.py --self-test
      Verifies the frozen SHA-256 manifest and LOCK.md (manifest SHA-256 and file count), and
      runs negative controls of this grader: tampered manifests must be detected and every
      incomplete or ineligible holdout request must be refused. It never executes a holdout.

  python3 -I grade_core22_lock.py --execute-holdout --holdout-spec SPEC.json \\
          --i-am-not-anthropic-auditor --confirm-24h-lock
      For the non-Anthropic auditor only, once, at least 24 hours after the lock time in
      LOCK.md (GROUND_TRUTH_SPEC.md section 6). Verifies every manifest entry, the SHA-256 of
      the manifest file itself and its file count against LOCK.md, then runs
      scripts/verify_gates.py on the supplied unseen suite with a clean rebuild and writes
      holdout/HOLDOUT_RESULT.json.

  python3 -I grade_core22_lock.py --execute-holdout --holdout-spec SPEC.json \\
          --i-am-not-anthropic-auditor --directive-18-waive-24h
      RISCON common directive 18 (S-20261206-3123): the 24-hour wait may be waived by explicit
      opt-in. Only the age condition (and --confirm-24h-lock) is waived; every other refusal
      still applies, and the result records the waiver and the lock age. Default: OFF.

Exit status: 0 success (self-test passed / holdout met all six gates), 1 failure (self-test
failed / a holdout gate failed), 2 usage error, 3 holdout request refused.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(ROOT, "frozen_core22_v3_sha256.txt")
LOCK = os.path.join(ROOT, "LOCK.md")
RESULT = os.path.join(ROOT, "holdout", "HOLDOUT_RESULT.json")
KNOWN_SUITES = ["dev.json", "dev_ext.json", "full.json"]
MIN_TIMING = 8
MIN_ACCURACY = 8
MIN_ROUNDS = 9
MIN_REPS = 3
LOCK_HOURS = 24
ANTHROPIC_WORDS = ("anthropic", "claude", "fable", "mythos", "opus", "sonnet", "haiku")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(manifest_path=MANIFEST, root=ROOT):
    """Return (ok, n_match, problems). Format: '<sha256>  <relative path>' per line."""
    if not os.path.isfile(manifest_path):
        return False, 0, ["manifest missing: " + os.path.relpath(manifest_path, root)]
    n, bad = 0, []
    for line in open(manifest_path):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not m:
            bad.append("malformed manifest line: " + line[:60])
            continue
        want, rel = m.groups()
        fp = os.path.join(root, rel)
        if not os.path.isfile(fp):
            bad.append("missing: " + rel)
        elif sha256_file(fp) != want:
            bad.append("mismatch: " + rel)
        else:
            n += 1
    if n == 0 and not bad:
        bad.append("manifest lists no files")
    return not bad, n, bad


def parse_lock(path=LOCK):
    """Return dict with locked_at (aware datetime), holdout_executed (bool), sota (str), manifest_sha."""
    if not os.path.isfile(path):
        return None
    text = open(path, encoding="utf-8").read()

    def field(name):
        m = re.search(r"^\s*[-*]?\s*`?" + re.escape(name) + r"`?\s*[:=]\s*`?([^`\n]+?)`?\s*$", text, re.M)
        return m.group(1).strip() if m else None

    out = {"locked_at": None, "holdout_executed": field("holdout_executed"), "sota": field("SOTA"),
           "manifest_sha": field("manifest_sha256"), "manifest_count": field("manifest_count")}
    raw = field("locked_at_utc")
    if raw:
        try:
            out["locked_at"] = dt.datetime.strptime(raw, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
        except ValueError:
            out["locked_at"] = None
    return out


def manifest_lines(path=MANIFEST):
    """Number of non-empty lines of the manifest (0 if it does not exist)."""
    if not os.path.isfile(path):
        return 0
    return sum(1 for line in open(path) if line.strip())


def lock_manifest_refusals(lock, manifest_path=MANIFEST):
    """The manifest named by the grader must be the one recorded in LOCK.md: same SHA-256 of the
    manifest file itself and the same number of entries, every entry verifying."""
    why = []
    if lock is None:
        return ["LOCK.md is missing"]
    ok, n, bad = verify_manifest(manifest_path)
    if not ok:
        why.append("the frozen manifest does not verify: " + "; ".join(bad[:3]))
    want_sha = str(lock.get("manifest_sha") or "").strip().lower()
    got_sha = sha256_file(manifest_path) if os.path.isfile(manifest_path) else ""
    if not re.fullmatch(r"[0-9a-f]{64}", want_sha):
        why.append("LOCK.md has no manifest_sha256")
    elif want_sha != got_sha:
        why.append(f"SHA-256 of {os.path.basename(manifest_path)} ({got_sha[:12]}...) differs from LOCK.md ({want_sha[:12]}...)")
    raw = str(lock.get("manifest_count") or "").strip()
    if not raw.isdigit():
        why.append("LOCK.md has no manifest_count")
    else:
        want_n = int(raw)
        lines = manifest_lines(manifest_path)
        if want_n != lines or want_n != n:
            why.append(f"manifest entry count mismatch: LOCK.md says {want_n}, manifest has {lines} lines, {n} verified")
    return why


def problem_key(args):
    return json.dumps({k: args[k] for k in sorted(args)}, sort_keys=True)


def known_problems():
    keys, seeds = set(), set()
    for name in KNOWN_SUITES:
        p = os.path.join(ROOT, "bench_sota", "suites", name)
        if not os.path.isfile(p):
            continue
        s = json.load(open(p))
        for sect in ("accuracy", "timing"):
            for prob in s.get(sect, []):
                keys.add(problem_key(prob["args"]))
                if "seed" in prob["args"]:
                    seeds.add(int(prob["args"]["seed"]))
    return keys, seeds


def looks_anthropic(text):
    t = (text or "").lower()
    return any(w in t for w in ANTHROPIC_WORDS)


def check_spec(spec):
    """Eligibility of a holdout suite (GROUND_TRUTH_SPEC.md section 6.3). Returns refusal reasons."""
    why = []
    aud = spec.get("auditor") or {}
    org, who = str(aud.get("organization", "")), str(aud.get("model_or_person", ""))
    if not org.strip() or "<" in org or not who.strip() or "<" in who:
        why.append("the suite has no filled-in auditor block (organization, model_or_person)")
    elif looks_anthropic(org) or looks_anthropic(who):
        why.append("the auditor block names an Anthropic model or organization")
    timing, accuracy = spec.get("timing") or [], spec.get("accuracy") or []
    if len(timing) < MIN_TIMING:
        why.append(f"fewer than {MIN_TIMING} timing problems")
    if len(accuracy) < MIN_ACCURACY:
        why.append(f"fewer than {MIN_ACCURACY} accuracy problems")
    kinds = {}
    for prob in timing:
        a = prob.get("args", {})
        kinds.setdefault(int(a.get("workload", 0)), set()).add(int(a.get("kind", 0)))
    for w in (1, 2, 3, 4):
        if len(kinds.get(w, ())) < 2:
            why.append(f"timing problems must cover at least two kinds of workload {w}")
    if int(spec.get("rounds", 0)) < MIN_ROUNDS or int(spec.get("reps", 0)) < MIN_REPS:
        why.append(f"rounds must be >= {MIN_ROUNDS} and reps >= {MIN_REPS}")
    keys, seeds = known_problems()
    seen = reused_seed = 0
    for prob in timing + accuracy:
        a = prob.get("args", {})
        if problem_key(a) in keys:
            seen += 1
        if "seed" not in a or int(a["seed"]) in seeds:
            reused_seed += 1
    if seen:
        why.append(f"{seen} problem(s) are identical to DEV / DEV-EXT / FULL problems (not unseen)")
    if reused_seed:
        why.append(f"{reused_seed} problem(s) have no seed or reuse a DEV / DEV-EXT / FULL seed")
    return why


def holdout_refusals(ns, now, env, lock, result_exists):
    """Every reason for which --execute-holdout must be refused (empty list = eligible)."""
    why = []
    waive = bool(getattr(ns, "directive_18_waive_24h", False))
    if not ns.i_am_not_anthropic_auditor:
        why.append("--i-am-not-anthropic-auditor was not given")
    if not ns.confirm_24h_lock and not waive:
        why.append("--confirm-24h-lock was not given (or --directive-18-waive-24h)")
    session = sorted(k for k in env if k.upper().startswith(("CLAUDE", "ANTHROPIC")))
    if session:
        why.append("running inside an Anthropic agent session (environment: " + ", ".join(session[:3]) + ")")
    if lock is None or lock.get("locked_at") is None:
        why.append("LOCK.md is missing or has no locked_at_utc")
    else:
        age = now - lock["locked_at"]
        if age < dt.timedelta(0):
            why.append("LOCK.md locked_at_utc lies in the future")
        elif age < dt.timedelta(hours=LOCK_HOURS) and not waive:
            why.append(f"only {age.total_seconds() / 3600.0:.1f} h since the lock; {LOCK_HOURS} h are required "
                       f"(directive 18 waiver not given)")
        if str(lock.get("holdout_executed", "")).lower() != "false":
            why.append("LOCK.md does not say holdout_executed: false")
    if result_exists:
        why.append("a holdout result already exists (holdout/HOLDOUT_RESULT.json); the holdout is graded once")
    if not ns.holdout_spec:
        why.append("--holdout-spec was not given")
    else:
        try:
            spec = json.load(open(ns.holdout_spec))
            why += check_spec(spec)
        except Exception as e:  # noqa: BLE001
            why.append(f"cannot read the holdout spec: {e}")
    return why


def synthetic_spec():
    """A structurally eligible suite used ONLY to exercise the refusal logic. Never executed."""
    def p(i, **a):
        return {"id": i, "args": a}
    timing = [
        p("S-T1", workload=1, kind=0, steps=100, samples=100, seed=990001), p("S-T2", workload=1, kind=3, steps=90, samples=100, seed=990002),
        p("S-T3", workload=2, kind=1, dim=5, steps=10, samples=50, seed=990003), p("S-T4", workload=2, kind=2, dim=7, steps=9, samples=50, seed=990004),
        p("S-T5", workload=3, kind=0, dim=5, steps=50, obs_every=5, samples=2, seed=990005), p("S-T6", workload=3, kind=2, dim=9, steps=50, obs_every=5, samples=2, seed=990006),
        p("S-T7", workload=4, kind=0, dim=10, hidden=6, classes=3, samples=20, seed=990007), p("S-T8", workload=4, kind=2, dim=100, samples=4, seed=990008),
    ]
    accuracy = [p(f"S-A{i}", workload=1 + i % 4, kind=0, steps=5, dim=4, hidden=3, classes=3, obs_every=1, samples=3, seed=991000 + i)
                for i in range(8)]
    return {"name": "holdout", "auditor": {"organization": "Example Audit Lab", "model_or_person": "independent grader"},
            "accuracy": accuracy, "timing": timing, "rounds": 9, "reps": 3, "warmup": 1, "skip_modes": {}}


class NS:  # minimal stand-in for argparse.Namespace in the self-test
    def __init__(self, spec=None, not_anthropic=True, confirm=True, waive=False):
        self.holdout_spec, self.i_am_not_anthropic_auditor, self.confirm_24h_lock = spec, not_anthropic, confirm
        self.directive_18_waive_24h = waive


def self_test():
    ok_all = True
    lines = []

    def check(name, good):
        nonlocal ok_all
        ok_all = ok_all and bool(good)
        lines.append(f"{'ok  ' if good else 'FAIL'} {name}")

    # 1. the frozen manifest
    ok, n, bad = verify_manifest()
    check(f"frozen manifest: {n} files match" + ("" if ok else f"; {len(bad)} problem(s): {bad[:3]}"), ok)
    # 2. LOCK.md
    lock = parse_lock()
    check("LOCK.md present with locked_at_utc", lock is not None and lock["locked_at"] is not None)
    check("LOCK.md says holdout_executed: false", lock is not None and str(lock["holdout_executed"]).lower() == "false")
    check("LOCK.md says SOTA = not_met", lock is not None and str(lock["sota"]).lower() == "not_met")
    check("LOCK.md manifest_sha256 equals the manifest on disk",
          lock is not None and os.path.isfile(MANIFEST) and lock["manifest_sha"] == sha256_file(MANIFEST))
    check(f"LOCK.md manifest_count equals the manifest's {manifest_lines()} entries",
          lock is not None and str(lock.get("manifest_count") or "").strip() == str(manifest_lines()))
    lm = lock_manifest_refusals(lock)
    check("execute-holdout manifest checks (entries, file SHA-256, count vs LOCK.md) pass on disk"
          + ("" if not lm else f": {lm[:2]}"), not lm)
    check("no holdout result exists (holdout not executed)", not os.path.exists(RESULT))
    # 3. manifest negative controls (on scratch copies; the real manifest is never touched)
    scratch = os.path.join(ROOT, "build", "grade_selftest")
    os.makedirs(scratch, exist_ok=True)
    if os.path.isfile(MANIFEST):
        text = open(MANIFEST).read().splitlines()
        first = text[0]
        flipped = ("0" if first[0] != "0" else "1") + first[1:]
        open(os.path.join(scratch, "tampered_hash.txt"), "w").write("\n".join([flipped] + text[1:]) + "\n")
        open(os.path.join(scratch, "missing_file.txt"), "w").write("\n".join(text + ["0" * 64 + "  no/such/file.hpp"]) + "\n")
        open(os.path.join(scratch, "malformed.txt"), "w").write("not a manifest line\n")
        check("negative control: a flipped hash digit is detected", not verify_manifest(os.path.join(scratch, "tampered_hash.txt"))[0])
        check("negative control: a listed but missing file is detected", not verify_manifest(os.path.join(scratch, "missing_file.txt"))[0])
        check("negative control: a malformed manifest is rejected", not verify_manifest(os.path.join(scratch, "malformed.txt"))[0])
        # a one-byte change of a frozen file's copy must change its digest
        rel = first[66:]
        blob = open(os.path.join(ROOT, rel), "rb").read()
        cp = os.path.join(scratch, "one_byte_copy.bin")
        open(cp, "wb").write(blob[:-1] + bytes([blob[-1] ^ 1]) if blob else b"x")
        check("negative control: a one-byte change alters the SHA-256", sha256_file(cp) != first[:64])
    else:
        check("manifest negative controls (manifest missing)", False)
    check("negative control: a missing manifest is rejected", not verify_manifest(os.path.join(scratch, "does_not_exist.txt"))[0])
    # 3b. the execute-holdout path checks the manifest file itself against LOCK.md (static audit defect fix)
    if lock is not None and os.path.isfile(MANIFEST):
        good = dict(lock)
        bad_sha = dict(lock, manifest_sha=("0" if str(lock.get("manifest_sha", "x"))[:1] != "0" else "1") + str(lock.get("manifest_sha", ""))[1:])
        no_sha = dict(lock, manifest_sha=None)
        bad_cnt = dict(lock, manifest_count=str(manifest_lines() + 1))
        no_cnt = dict(lock, manifest_count=None)
        check("negative control: LOCK.md manifest_sha256 differing from the manifest file is refused", len(lock_manifest_refusals(bad_sha)) > 0)
        check("negative control: LOCK.md without manifest_sha256 is refused", len(lock_manifest_refusals(no_sha)) > 0)
        check("negative control: LOCK.md manifest_count differing from the manifest is refused", len(lock_manifest_refusals(bad_cnt)) > 0)
        check("negative control: LOCK.md without manifest_count is refused", len(lock_manifest_refusals(no_cnt)) > 0)
        # a manifest with one extra (valid) entry: every line verifies, but count and file SHA-256 differ
        extra = os.path.join(scratch, "extra_entry.txt")
        mlines = open(MANIFEST).read().splitlines()
        open(extra, "w").write("\n".join(mlines + [mlines[0]]) + "\n")
        check("negative control: an appended (verifying) manifest entry is refused by the count / SHA-256 check",
              verify_manifest(extra)[0] and len(lock_manifest_refusals(good, extra)) > 0)
        # a manifest with one entry removed
        fewer = os.path.join(scratch, "fewer_entries.txt")
        open(fewer, "w").write("\n".join(mlines[1:]) + "\n")
        check("negative control: a manifest with an entry removed is refused by the count / SHA-256 check",
              verify_manifest(fewer)[0] and len(lock_manifest_refusals(good, fewer)) > 0)
    else:
        check("manifest-vs-LOCK negative controls (LOCK.md or manifest missing)", False)
    # 4. refusal logic of --execute-holdout (nothing is executed)
    spec_ok = os.path.join(scratch, "synthetic_eligible_spec.json")
    json.dump(synthetic_spec(), open(spec_ok, "w"))
    spec_anthropic = os.path.join(scratch, "synthetic_anthropic_spec.json")
    s2 = synthetic_spec()
    s2["auditor"] = {"organization": "Anthropic", "model_or_person": "Claude"}
    json.dump(s2, open(spec_anthropic, "w"))
    spec_small = os.path.join(scratch, "synthetic_small_spec.json")
    s3 = synthetic_spec()
    s3["timing"] = s3["timing"][:3]
    s3["rounds"] = 3
    json.dump(s3, open(spec_small, "w"))
    now = dt.datetime.now(dt.timezone.utc)
    old_lock = {"locked_at": now - dt.timedelta(hours=48), "holdout_executed": "false"}
    new_lock = {"locked_at": now - dt.timedelta(hours=1), "holdout_executed": "false"}
    done_lock = {"locked_at": now - dt.timedelta(hours=48), "holdout_executed": "true"}
    clean = {"PATH": "/usr/bin"}
    dev = os.path.join(ROOT, "bench_sota", "suites", "dev.json")
    tmpl = os.path.join(ROOT, "bench_sota", "suites", "holdout_template.json")
    cases = [
        ("no auditor flag", NS(spec_ok, not_anthropic=False), old_lock, clean, False),
        ("no 24h confirmation flag", NS(spec_ok, confirm=False), old_lock, clean, False),
        ("no holdout spec", NS(None), old_lock, clean, False),
        ("spec is the DEV suite (seen problems, no auditor)", NS(dev), old_lock, clean, False),
        ("spec is the unfilled template", NS(tmpl), old_lock, clean, False),
        ("auditor block names Anthropic", NS(spec_anthropic), old_lock, clean, False),
        ("too few problems / rounds", NS(spec_small), old_lock, clean, False),
        ("lock is younger than 24 h", NS(spec_ok), new_lock, clean, False),
        ("LOCK.md missing", NS(spec_ok), None, clean, False),
        ("LOCK.md says the holdout was executed", NS(spec_ok), done_lock, clean, False),
        ("inside an Anthropic agent session", NS(spec_ok), old_lock, {"CLAUDECODE": "1"}, False),
        ("a holdout result already exists", NS(spec_ok), old_lock, clean, True),
        ("unreadable spec file", NS(os.path.join(scratch, "nope.json")), old_lock, clean, False),
    ]
    future_lock = {"locked_at": now + dt.timedelta(hours=1), "holdout_executed": "false"}
    cases += [
        # directive 18 waiver: opt-in only, and it waives nothing but the age condition
        ("lock younger than 24 h, waiver NOT given (default)", NS(spec_ok, waive=False), new_lock, clean, False),
        ("waiver given but not --i-am-not-anthropic-auditor", NS(spec_ok, not_anthropic=False, confirm=False, waive=True), new_lock, clean, False),
        ("waiver given inside an Anthropic agent session", NS(spec_ok, confirm=False, waive=True), new_lock, {"CLAUDECODE": "1"}, False),
        ("waiver given but the auditor block names Anthropic", NS(spec_anthropic, confirm=False, waive=True), new_lock, clean, False),
        ("waiver given but LOCK.md says the holdout was executed", NS(spec_ok, confirm=False, waive=True),
         {"locked_at": now - dt.timedelta(hours=1), "holdout_executed": "true"}, clean, False),
        ("waiver given but a holdout result already exists", NS(spec_ok, confirm=False, waive=True), new_lock, clean, True),
        ("waiver given but the spec reuses DEV problems", NS(dev, confirm=False, waive=True), new_lock, clean, False),
        ("waiver given but LOCK.md is missing", NS(spec_ok, confirm=False, waive=True), None, clean, False),
        ("waiver given but locked_at_utc lies in the future", NS(spec_ok, confirm=False, waive=True), future_lock, clean, False),
    ]
    for name, ns, lk, env, exists in cases:
        check(f"refuses --execute-holdout: {name}", len(holdout_refusals(ns, now, env, lk, exists)) > 0)
    # positive controls of the predicate only: eligible requests are not refused (and are NOT run here)
    check("positive control: an eligible request passes the predicate (not executed)",
          holdout_refusals(NS(spec_ok), now, clean, old_lock, False) == [])
    check("positive control: directive 18 waiver admits a 1-hour-old lock without --confirm-24h-lock (not executed)",
          holdout_refusals(NS(spec_ok, confirm=False, waive=True), now, clean, new_lock, False) == [])
    # the real request in THIS environment must be refused right now, with or without the waiver
    real = holdout_refusals(NS(spec_ok), now, dict(os.environ), lock, os.path.exists(RESULT))
    check(f"this session, now: --execute-holdout would be refused ({len(real)} reason(s))", len(real) > 0)
    real_w = holdout_refusals(NS(spec_ok, waive=True), now, dict(os.environ), lock, os.path.exists(RESULT))
    check(f"this session, now, with the directive 18 waiver: still refused ({len(real_w)} reason(s))", len(real_w) > 0)
    for ln in lines:
        print(ln)
    print(f"SELF-TEST {'PASS' if ok_all else 'FAIL'}: {sum(1 for l in lines if l.startswith('ok'))}/{len(lines)} checks; "
          f"holdout_executed=false; SOTA=not_met")
    return 0 if ok_all else 1


def execute_holdout(ns):
    now = dt.datetime.now(dt.timezone.utc)
    lock = parse_lock()
    why = holdout_refusals(ns, now, dict(os.environ), lock, os.path.exists(RESULT))
    _, n, _ = verify_manifest()
    # every entry, the manifest file's own SHA-256 and its entry count must match LOCK.md
    why += lock_manifest_refusals(lock)
    if why:
        print("HOLDOUT REFUSED:")
        for w in why:
            print("  - " + w)
        return 3
    spec_path = os.path.abspath(ns.holdout_spec)
    os.makedirs(os.path.dirname(RESULT), exist_ok=True)
    gates_json = os.path.join(ROOT, "holdout", "gates_holdout.json")
    cmd = [sys.executable, "-I", os.path.join(ROOT, "scripts", "verify_gates.py"), "--suite", spec_path, "--rebuild",
           "--json", gates_json]
    print("running:", " ".join(cmd))
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    gates = json.load(open(gates_json)) if os.path.isfile(gates_json) else {}
    all_pass = rc == 0 and bool(gates.get("all_pass"))
    waived = bool(getattr(ns, "directive_18_waive_24h", False))
    result = {
        "graded_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "locked_at_utc": lock["locked_at"].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lock_age_hours": round((now - lock["locked_at"]).total_seconds() / 3600.0, 3),
        "directive_18_waiver": waived,
        "manifest_sha256": sha256_file(MANIFEST), "manifest_files": n,
        "holdout_spec_sha256": sha256_file(spec_path),
        "auditor": json.load(open(spec_path)).get("auditor"),
        "verify_gates_exit": rc, "host": gates.get("host"),
        "gates": {k: {"name": v.get("name"), "pass": v.get("pass")} for k, v in gates.get("gates", {}).items()},
        "holdout_executed": True, "verdict": "SOTA = achieved" if all_pass else "SOTA = not_achieved",
    }
    with open(RESULT, "w") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    print(result["verdict"], "->", os.path.relpath(RESULT, ROOT))
    return 0 if all_pass else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--execute-holdout", action="store_true")
    ap.add_argument("--holdout-spec", default=None)
    ap.add_argument("--i-am-not-anthropic-auditor", action="store_true")
    ap.add_argument("--confirm-24h-lock", action="store_true")
    ap.add_argument("--directive-18-waive-24h", action="store_true",
                    help="RISCON common directive 18 opt-in: waive ONLY the 24-hour wait (default OFF); "
                         "every other refusal still applies and the waiver is recorded in the result")
    ns = ap.parse_args()
    if ns.self_test == ns.execute_holdout:
        ap.print_usage(sys.stderr)
        print("error: give exactly one of --self-test or --execute-holdout", file=sys.stderr)
        return 2
    return self_test() if ns.self_test else execute_holdout(ns)


if __name__ == "__main__":
    sys.exit(main())
