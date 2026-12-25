#!/usr/bin/env bash
# wstiger-cpp-kernels bench_sota: build every benchmark executable with ONE compiler and ONE flag
# set (the fairness rule of GROUND_TRUTH_SPEC.md). Third-party headers are system includes;
# third-party translation units (Adept sources, XAD Tape.cpp) get the same optimization and
# floating-point flags with their own warnings silenced. Nothing upstream is modified.
#
#   scripts/build_bench.sh [target ...]        default: all targets
# Environment:
#   WS_CXX   compiler            (default clang++)
#   WS_OPT   optimization level  (default -O3)
#   WS_FPC   -ffp-contract mode  (default off)
#   WS_OUT   output directory    (default build/bench)
#   WS_JOBS  parallel compiles   (default 4)
# Exit status 0 only if every requested target was built.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
CXX="${WS_CXX:-clang++}"
OPT="${WS_OPT:--O3}"
FPC="${WS_FPC:-off}"
OUTDIR="${WS_OUT:-build/bench}"
JOBS="${WS_JOBS:-4}"
B=bench_sota
TP=third_party
BASE="-std=c++20 $OPT -ffp-contract=$FPC -DNDEBUG"
FLAGSTR="$CXX $BASE"
OWN="$BASE -Wall -Wextra -Werror -I$B/include"
mkdir -p "$OUTDIR" "$OUTDIR/logs"

ALL="wstiger_v3 wstiger_v2 wstiger_v1 codipack_jlin codipack_jidx codipack_plin codipack_pidx xad xad_fast adept stanmath cppad ref"
TARGETS="${*:-$ALL}"

build_one() {
  local t="$1" log="$OUTDIR/logs/$1.log" exe="$OUTDIR/ws_bench_$1" rc=0
  case "$t" in
    wstiger_v3)
      "$CXX" $OWN "-DWS_BUILD_FLAGS=\"$FLAGSTR\"" -Iwstiger-cpp-kernels/core22_aad/include \
        $B/src/lib_wstiger.cpp -o "$exe" >"$log" 2>&1 || rc=$? ;;
    wstiger_v2)
      "$CXX" $OWN "-DWS_BUILD_FLAGS=\"$FLAGSTR\"" -I$B/ref/qc_v2 '-DWS_LIB_NAME="wstiger_v2"' \
        $B/src/lib_wstiger.cpp -o "$exe" >"$log" 2>&1 || rc=$? ;;
    wstiger_v1)
      "$CXX" $OWN "-DWS_BUILD_FLAGS=\"$FLAGSTR\"" -I$B/ref/qc_v1 '-DWS_LIB_NAME="wstiger_v1"' \
        $B/src/lib_wstiger.cpp -o "$exe" >"$log" 2>&1 || rc=$? ;;
    codipack_jlin|codipack_jidx|codipack_plin|codipack_pidx)
      local k=0
      case "$t" in codipack_jidx) k=1 ;; codipack_plin) k=2 ;; codipack_pidx) k=3 ;; esac
      [ -f $TP/codipack/include/codi.hpp ] || { echo "skipped $t (third_party/codipack missing)"; return 3; }
      "$CXX" $OWN "-DWS_BUILD_FLAGS=\"$FLAGSTR\"" -isystem $TP/codipack/include -DWS_CODI_TAPE=$k \
        $B/src/lib_codipack.cpp -o "$exe" >"$log" 2>&1 || rc=$? ;;
    xad|xad_fast)
      local cfg=build/xad_cfg_default
      [ "$t" = xad_fast ] && cfg=build/xad_cfg_fast
      [ -f $cfg/src/XAD/Config.hpp ] || { echo "skipped $t ($cfg missing: run scripts/setup_third_party.sh)"; return 3; }
      "$CXX" $OWN "-DWS_BUILD_FLAGS=\"$FLAGSTR\"" -isystem $TP/xad/src -isystem $cfg/src "-DWS_LIB_NAME=\"$t\"" \
        $B/src/lib_xad.cpp -w $TP/xad/src/Tape.cpp -o "$exe" >"$log" 2>&1 || rc=$? ;;
    adept)
      [ -f $TP/adept2/include/adept.h ] || { echo "skipped $t (third_party/adept2 missing)"; return 3; }
      local A=$TP/adept2/adept
      "$CXX" $OWN "-DWS_BUILD_FLAGS=\"$FLAGSTR\"" -isystem $TP/adept2/include $B/src/lib_adept.cpp -w \
        $A/Stack.cpp $A/StackStorageOrig.cpp $A/Storage.cpp $A/settings.cpp $A/jacobian.cpp $A/index.cpp $A/Array.cpp \
        -o "$exe" >"$log" 2>&1 || rc=$? ;;
    stanmath)
      local S=$TP/stanmath
      local TBBLIB
      TBBLIB="$(ls $S/lib/tbb/libtbb.dylib $S/lib/tbb/libtbb.so.2 2>/dev/null | head -1)"
      [ -n "$TBBLIB" ] || { echo "skipped $t (bundled TBB not built: run scripts/setup_third_party.sh)"; return 3; }
      local EIG BOOST TBBINC SUN
      EIG="$(ls -d $S/lib/eigen_* | head -1)"; BOOST="$(ls -d $S/lib/boost_* | head -1)"
      TBBINC="$(ls -d $S/lib/tbb_*/include | head -1)"; SUN="$(ls -d $S/lib/sundials_*/include | head -1)"
      "$CXX" $OWN "-DWS_BUILD_FLAGS=\"$FLAGSTR\"" -D_REENTRANT -isystem $S -isystem "$EIG" -isystem "$BOOST" \
        -isystem "$TBBINC" -isystem "$SUN" $B/src/lib_stan.cpp -L$S/lib/tbb -ltbb "-Wl,-rpath,$ROOT/$S/lib/tbb" \
        -o "$exe" >"$log" 2>&1 || rc=$? ;;
    cppad)
      [ -f $TP/cppad/include/cppad/configure.hpp ] || { echo "skipped $t (CppAD not configured: run scripts/setup_third_party.sh)"; return 3; }
      "$CXX" $OWN "-DWS_BUILD_FLAGS=\"$FLAGSTR\"" -isystem $TP/cppad/include $B/src/lib_cppad.cpp -o "$exe" >"$log" 2>&1 || rc=$? ;;
    ref)
      "$CXX" $OWN "-DWS_BUILD_FLAGS=\"$FLAGSTR\"" $B/src/ws_ref.cpp -o "$OUTDIR/ws_ref" >"$log" 2>&1 || rc=$? ;;
    *) echo "unknown target $t"; return 2 ;;
  esac
  if [ $rc -ne 0 ]; then echo "FAILED $t (see $log)"; return 1; fi
  if grep -q "warning:" "$log"; then echo "FAILED $t (compiler warnings in $log)"; return 1; fi
  echo "built $t"
  return 0
}

fail=0
pids=""
running=0
for t in $TARGETS; do
  ( build_one "$t"; echo "$?" >"$OUTDIR/logs/$t.rc" ) &
  pids="$pids $!"
  running=$((running + 1))
  if [ "$running" -ge "$JOBS" ]; then wait; running=0; fi
done
wait
for t in $TARGETS; do
  rc="$(cat "$OUTDIR/logs/$t.rc" 2>/dev/null || echo 1)"
  [ "$rc" = "0" ] || fail=1
done
echo "build_bench: flags='$FLAGSTR' out=$OUTDIR status=$([ $fail -eq 0 ] && echo OK || echo INCOMPLETE)"
exit $fail
