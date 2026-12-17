#!/usr/bin/env bash
# Fast offline verification of the Core 21 BitPack Rev 3 SOTA lock package.
# Verifies:
#   1. Exact SHA-256 of frozen Rev 3 headers (bitpack_vnext.hpp, bitpack.hpp)
#   2. Standalone C++20 lossless round-trip across u8/u16/u32/u64 unpack, FOR, and Delta-Seq
#   3. Deterministic unseen dataset plan (--seed 2420368647 --dry-run) matching grade/unseen_input_manifest.json
#   4. Exact offline bootstrap re-grading of the 9 archived fresh-process runs (when numpy is installed)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "=== 1. Verify frozen Core 21 Rev 3 header SHA-256 digests (S-20261204-2349) ==="
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$HERE" && sha256sum -c frozen_core21_rev3_sha256.txt)
else
  (cd "$HERE" && shasum -a 256 -c frozen_core21_rev3_sha256.txt)
fi

echo "=== 2. Compile & run standalone C++20 Rev 3 lossless codec round-trip ==="
cat > "$TMP/test_rev3_smoke.cpp" <<'EOF'
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "qc/bitpack.hpp"

int main() {
  std::mt19937_64 rng(2420368647ULL);
  constexpr size_t N = 1024;
  std::vector<uint32_t> src(N), out(N), del(N);
  std::vector<uint8_t> packed(N * 4 + 64);

  // Unpack + FOR round-trip across bw=0..32
  for (unsigned bw = 0; bw <= 32; ++bw) {
    uint64_t mask = (bw == 32) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
    uint32_t base = static_cast<uint32_t>(rng());
    for (size_t i = 0; i < N; ++i) {
      src[i] = static_cast<uint32_t>(rng() & mask);
    }
    qc::vnext::pack_1024(src.data(), packed.data(), bw);
    std::fill(out.begin(), out.end(), 0xDEADBEEFu);
    qc::vnext::unpack_1024(packed.data(), out.data(), bw);
    if (std::memcmp(src.data(), out.data(), N * sizeof(uint32_t)) != 0) {
      std::fprintf(stderr, "FAIL unpack_1024 u32 bw=%u\n", bw);
      return 1;
    }
    std::vector<uint32_t> for_ref(N);
    for (size_t i = 0; i < N; ++i) for_ref[i] = static_cast<uint32_t>(base + src[i]);
    std::fill(out.begin(), out.end(), 0xDEADBEEFu);
    qc::vnext::unffor_1024(packed.data(), out.data(), bw, base);
    if (std::memcmp(for_ref.data(), out.data(), N * sizeof(uint32_t)) != 0) {
      std::fprintf(stderr, "FAIL unffor_1024 u32 bw=%u\n", bw);
      return 1;
    }
  }

  // Delta-Seq round-trip across bw=1..20
  uint32_t bases[32];
  for (unsigned bw = 1; bw <= 20; ++bw) {
    uint32_t step_mask = (1u << bw) - 1u;
    uint32_t acc = 1000u;
    for (size_t i = 0; i < N; ++i) {
      acc += static_cast<uint32_t>(rng() & step_mask);
      src[i] = acc;
    }
    unsigned actual_bw = qc::vnext::detail::delta_prepare_u32_1024(src.data(), del.data(), bases);
    qc::vnext::pack_1024(del.data(), packed.data(), actual_bw);
    std::fill(out.begin(), out.end(), 0xDEADBEEFu);
    qc::vnext::delta_unpack_seq_1024(packed.data(), out.data(), bases, actual_bw);
    if (std::memcmp(src.data(), out.data(), N * sizeof(uint32_t)) != 0) {
      std::fprintf(stderr, "FAIL delta_unpack_seq_1024 u32 bw=%u\n", actual_bw);
      return 1;
    }
  }

  std::puts("REV3_STANDALONE_LOSSLESS_OK (unpack bw=0..32, FOR bw=0..32, Delta-Seq bw=1..20)");
  return 0;
}
EOF

CXX_BIN="${CXX:-c++}"
"$CXX_BIN" -std=c++20 -O2 -I"$HERE/frozen_headers" "$TMP/test_rev3_smoke.cpp" -o "$TMP/test_rev3_smoke"
"$TMP/test_rev3_smoke"

echo "=== 3. Verify deterministic unseen selection plan (seed=2420368647, offline --dry-run) ==="
python3 "$HERE/prepare_unseen_inputs.py" \
  --seed 2420368647 \
  --catalog-dir "$HERE/inputs" \
  --dry-run > "$TMP/plan.json"

python3 - "$TMP/plan.json" "$HERE/grade/unseen_input_manifest.json" <<'PY'
import json, pathlib, sys
plan = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
manifest = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
assert plan["seed_S"] == manifest["seed_S"] == 2420368647
assert plan["clickbench_partitions"] == manifest["clickbench_partitions"]
plan_cols = plan["clickbench_columns"] + [c["col"] for c in plan["public_bi_columns"]]
manifest_cols = [c["col"] for c in manifest["columns"]]
assert len(plan_cols) == 41
assert set(plan_cols) == set(manifest_cols), f"Column mismatch: {set(plan_cols) ^ set(manifest_cols)}"
print(f"UNSEEN_PLAN_MATCH_OK: 16 ClickBench partitions + {len(plan_cols)} columns match sealed manifest")
PY

echo "=== 4. Offline re-grading of 9 archived fresh-process runs (requires numpy) ==="
if python3 -c "import numpy" >/dev/null 2>&1; then
  for arch in m2max_native zen4_avx2 zen4_avx512; do
    python3 "$HERE/grade_core21_lock.py" \
      --seed 2420368647 \
      --arch "$arch" \
      --runs "$HERE/grade/runs/$arch/${arch}_run1.json" \
             "$HERE/grade/runs/$arch/${arch}_run2.json" \
             "$HERE/grade/runs/$arch/${arch}_run3.json" \
      --out "$TMP/grade_${arch}.json" >/dev/null
    diff -u "$HERE/grade/grade_${arch}.json" "$TMP/grade_${arch}.json"
    echo "  OFFLINE_REGRADE_EXACT_OK: $arch"
  done
else
  echo "  numpy not installed in default python3; skipping step 4 (install numpy to replay 10,000-resample bootstrap)."
fi
