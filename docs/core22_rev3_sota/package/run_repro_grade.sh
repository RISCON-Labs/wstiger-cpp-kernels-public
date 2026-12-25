#!/usr/bin/env bash
# wstiger-cpp-kernels Core 22 AAD (layout revision 3) pre-lock package: fast local reproduction
# self-test (< 20 s).
#   1. every file of frozen_core22_v3_sha256.txt matches its SHA-256
#   2. grade_core22_lock.py --self-test (manifest + manifest SHA-256/count in LOCK.md + refusal
#      negative controls, including the directive-18 waiver being opt-in only)
#   3. the engine's test_aad builds with -Wall -Wextra -Werror at -O3 and -O0, passes, and its
#      gradient digest is bit-identical at both optimization levels
#   4. Gate 1 (gradient accuracy vs complex-step / analytic) on the DEV accuracy problems
#   5. an unqualified --execute-holdout request is refused (exit status 3)
# It never runs a holdout and never runs the timing gates. The complete six-gate check is
#   python3 -I scripts/verify_gates.py
# Exit status 0 only if every step passed.
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
T0=$(date +%s)
FAIL=0
step() {  # step "<name>" <command...>
  local name="$1"; shift
  if "$@" >"build/repro/last_step.log" 2>&1; then echo "ok   $name"; else echo "FAIL $name"; tail -5 build/repro/last_step.log | sed 's/^/     /'; FAIL=1; fi
}
mkdir -p build/repro
if command -v sha256sum >/dev/null 2>&1; then SHACHECK="sha256sum -c --quiet"; else SHACHECK="shasum -a 256 -c --quiet"; fi

step "frozen manifest verifies ($(grep -c . frozen_core22_v3_sha256.txt 2>/dev/null || echo 0) files)" $SHACHECK frozen_core22_v3_sha256.txt
step "grade_core22_lock.py --self-test" python3 -I grade_core22_lock.py --self-test

( WS_OUT=build/repro/bench bash scripts/build_bench.sh wstiger_v3 ref >build/repro/build_bench.log 2>&1; echo $? >build/repro/build_bench.rc ) &
( WS_OUT=build/repro/tests bash scripts/build_tests.sh test_aad test_aad_O0 >build/repro/build_tests.log 2>&1; echo $? >build/repro/build_tests.rc ) &
wait
step "clean build of ws_bench_wstiger_v3 and ws_ref (-Wall -Wextra -Werror)" test "$(cat build/repro/build_bench.rc)" = 0
step "clean build of test_aad at -O3 and -O0 (-Wall -Wextra -Werror)" test "$(cat build/repro/build_tests.rc)" = 0
step "test_aad (identity model, stale/foreign/no-tape/tamper, limits, non-finite, carry sweep, threads, rev-3 hot path)" build/repro/tests/test_aad
D3="$(build/repro/tests/test_aad --digest 2>/dev/null)"; D0="$(build/repro/tests/test_aad_O0 --digest 2>/dev/null)"
step "gradient digest identical at -O0 and -O3 (${D3:-none})" test -n "$D3" -a "$D3" = "$D0"
step "Gate 1 gradient accuracy on the DEV accuracy problems" python3 -I scripts/verify_gates.py \
  --build-dir build/repro/bench --out-dir build/repro/gates --gates 1 --json build/repro/gates/gate1.json
python3 -I grade_core22_lock.py --execute-holdout >build/repro/refusal.log 2>&1; RC=$?
step "unqualified --execute-holdout is refused (exit status $RC, want 3)" test "$RC" = 3

T1=$(date +%s)
if [ $FAIL -eq 0 ]; then echo "REPRO SELF-TEST: PASS ($((T1 - T0)) s) holdout_executed=false SOTA=not_met"; else echo "REPRO SELF-TEST: FAIL ($((T1 - T0)) s)"; fi
exit $FAIL
