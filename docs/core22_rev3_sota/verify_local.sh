#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Offline check of the Core 22 Rev 3 package. No timing is measured and nothing is downloaded.
# Environment: WS_CXX (default clang++). Needs bash, python3 and a C++20 compiler.
set -u
cd "$(dirname "$0")/package" || exit 1
export WS_CXX="${WS_CXX:-clang++}"
OUT=build/verify_local
mkdir -p "$OUT"
fail=0
sha() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
result() { if [ "$1" -eq 0 ]; then echo "ok    $2"; else echo "FAIL  $2"; fail=1; fi; }

# 1. The manifest file is the sealed one, and every file it lists matches or is one of the five tarballs.
want=57f1185effe6617d462c690512eaa17ab35bb1784485462617a1d44bc84547b7
[ "$(sha frozen_core22_v3_sha256.txt)" = "$want" ]; result $? "sealed manifest SHA-256"
match=0; absent=0; bad=0
while read -r digest path; do
  path="${path#\*}"
  if [ -f "$path" ]; then
    if [ "$(sha "$path")" = "$digest" ]; then match=$((match + 1)); else bad=$((bad + 1)); echo "      differs: $path"; fi
  else
    case "$path" in third_party/_tarballs/*) absent=$((absent + 1)) ;; *) bad=$((bad + 1)); echo "      missing: $path" ;; esac
  fi
done < frozen_core22_v3_sha256.txt
[ "$bad" -eq 0 ] && [ $((match + absent)) -eq 72 ]; result $? "$match files match, $absent tarballs not included, $bad wrong"

# 2. The tables in README.md follow from the archived gate files.
python3 -I ../summarize_grade.py --check; result $? "README tables match the archived results"

# 3. The engine builds without warnings, its tests pass, and -O0 and -O3 give the same gradient bits.
WS_OUT="$OUT/tests" bash scripts/build_tests.sh test_aad test_aad_O0 test_negative_controls; result $? "clean build of the tests"
"$OUT/tests/test_aad"; result $? "test_aad at -O3"
"$OUT/tests/test_aad_O0"; result $? "test_aad at -O0"
"$OUT/tests/test_negative_controls"; result $? "negative controls"
d3="$("$OUT/tests/test_aad" --digest)"; d0="$("$OUT/tests/test_aad_O0" --digest)"
[ -n "$d3" ] && [ "$d3" = "$d0" ]; result $? "same digest at -O0 and -O3: $d3"

# 4. Gradients agree with the complex-step and hand-written references on 14 problems.
WS_OUT="$OUT/bench" bash scripts/build_bench.sh wstiger_v3 ref; result $? "clean build of the harness"
python3 -I scripts/verify_gates.py --build-dir "$OUT/bench" --out-dir "$OUT/gates" --gates 1 --json "$OUT/gates/gate1.json" > "$OUT/gate1.log" 2>&1
rc=$?; tail -1 "$OUT/gate1.log"; result $rc "gradient accuracy"

[ "$fail" -eq 0 ] && echo "verify_local: PASS" || echo "verify_local: FAIL"
exit "$fail"
