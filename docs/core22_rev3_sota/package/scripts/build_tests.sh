#!/usr/bin/env bash
# wstiger-cpp-kernels Core 22: build the engine's own tests and benchmark with warnings as errors.
#   scripts/build_tests.sh [target ...]
# Targets: test_aad (O3), test_aad_O0, test_negative_controls (O3, test hooks), bench_aad (O3)
# Environment: WS_CXX (default clang++), WS_OUT (default build/tests)
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
CXX="${WS_CXX:-clang++}"
OUTDIR="${WS_OUT:-build/tests}"
R=wstiger-cpp-kernels
W="-std=c++20 -ffp-contract=off -Wall -Wextra -Werror -Wno-unknown-pragmas"
mkdir -p "$OUTDIR/logs"
TARGETS="${*:-test_aad test_aad_O0 test_negative_controls bench_aad}"
fail=0
pids=""
for t in $TARGETS; do
  (
    log="$OUTDIR/logs/$t.log"; rc=0
    case "$t" in
      test_aad)    "$CXX" $W -O3 -I$R/core22_aad/include $R/tests/test_aad.cpp -o "$OUTDIR/test_aad" >"$log" 2>&1 || rc=$? ;;
      test_aad_O0) "$CXX" $W -O0 -I$R/core22_aad/include $R/tests/test_aad.cpp -o "$OUTDIR/test_aad_O0" >"$log" 2>&1 || rc=$? ;;
      test_negative_controls)
        "$CXX" $W -O3 -DQC_MC_INTERNAL_TEST_HOOKS -I$R/core21_columnar/include -I$R/core22_aad/include -I$R/core24_sparse/include \
          $R/tests/test_negative_controls.cpp -o "$OUTDIR/test_negative_controls" >"$log" 2>&1 || rc=$? ;;
      bench_aad)   "$CXX" $W -O3 -I$R/core22_aad/include $R/bench/bench_aad.cpp -o "$OUTDIR/bench_aad" >"$log" 2>&1 || rc=$? ;;
      *) echo "unknown target $t" >"$log"; rc=2 ;;
    esac
    if [ $rc -eq 0 ] && grep -q "warning:" "$log"; then rc=1; fi
    echo "$rc" >"$OUTDIR/logs/$t.rc"
    [ $rc -eq 0 ] && echo "built $t" || echo "FAILED $t (see $log)"
  ) &
  pids="$pids $!"
done
wait
for t in $TARGETS; do [ "$(cat "$OUTDIR/logs/$t.rc" 2>/dev/null || echo 1)" = "0" ] || fail=1; done
echo "build_tests: out=$OUTDIR status=$([ $fail -eq 0 ] && echo OK || echo INCOMPLETE)"
exit $fail
