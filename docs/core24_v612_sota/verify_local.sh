#!/usr/bin/env bash
# Offline verification of the published Core 24 QP v6.12 verifier, CBMC harness, and dual-script 30-cell scorecard.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "=== 1. Compile independent C11 KKT verifier (-std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off) ==="
cc -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off -shared -fPIC \
  "$HERE/verifier/src/qp_kkt_verify.c" -o "$TMP/libqp_kkt_verify.so"
echo "C11_VERIFIER_BUILD_OK"

echo "=== 2. Verify independent dual-script 6-decimal agreement on all 30 official cells ==="
python3 "$HERE/grade/verify_dual_agreement.py" --require-complete \
  "$HERE/grade/score_a_final.json" "$HERE/grade/score_b_final.json"

echo "=== 3. Optional CBMC bounded model-checking (6 proofs) ==="
if command -v cbmc >/dev/null 2>&1; then
  for fn in \
    proof_kkt_abi_and_csc_guards \
    proof_kkt_nonfinite_rejection \
    proof_kkt_primal_dual_soundness \
    proof_kkt_gap_and_sign_soundness \
    proof_kkt_near_equality_exact_support \
    proof_kkt_near_equality_symbolic_soundness; do
    cbmc "$HERE/verifier/cbmc/harness_qp_kkt_verify.c" "$HERE/verifier/src/qp_kkt_verify.c" \
      --function "$fn" --bounds-check --pointer-check --signed-overflow-check --floatbv --unwind 10 >/dev/null
    echo "  CBMC PASS: $fn"
  done
else
  echo "  cbmc not installed; skipped optional CBMC check."
fi
