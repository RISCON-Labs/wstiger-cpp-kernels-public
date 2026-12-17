#!/usr/bin/env bash
# Single-command reproducible build, SHA-256 verification, unseen input prep,
# >=3 fresh-process runs, and 10,000-bootstrap grading for Core 21 Rev 3 SOTA lock.
#
# External reproduction (no local Sillok files required):
#   bash run_repro_grade.sh --seed 2420368647 --arch <host_native|m2max_native|zen4_avx512|zen4_avx2> --work-dir /tmp/core21-grade
#
# Optional internal receipt mode (when a local Sillok commitments.jsonl exists):
#   bash run_repro_grade.sh --receipt S-20261204-2349 --arch m2max_native --work-dir /tmp/core21-grade
set -euo pipefail

SEED=""
RECEIPT=""
ARCH="host_native"
WORK_DIR=""
N_RUNS=3

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) SEED="$2"; shift 2 ;;
    --receipt) RECEIPT="$2"; shift 2 ;;
    --arch) ARCH="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --runs) N_RUNS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 (--seed 2420368647 | --receipt S-20261204-2349) --arch <host_native|m2max_native|zen4_avx512|zen4_avx2> --work-dir <dir> [--runs 3]" >&2
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$SEED" && -z "$RECEIPT" ]]; then
  SEED="2420368647"
fi

[[ -n "$WORK_DIR" ]] || {
  echo "Usage: $0 [--seed 2420368647] --arch <host_native|m2max_native|zen4_avx512|zen4_avx2> --work-dir <dir>" >&2
  exit 2
}

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CATALOG_DIR="$SCRIPT_DIR/inputs"
if [[ ! -d "$CATALOG_DIR" && -d "$SCRIPT_DIR/../../inputs" ]]; then
  CATALOG_DIR="$(cd "$SCRIPT_DIR/../../inputs" && pwd)"
fi

echo "=== 1. Verify frozen Core 21 Rev 3 headers SHA-256 ==="
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$SCRIPT_DIR" && sha256sum -c frozen_core21_rev3_sha256.txt)
else
  (cd "$SCRIPT_DIR" && shasum -a 256 -c frozen_core21_rev3_sha256.txt)
fi

if [[ -z "$SEED" && -n "$RECEIPT" ]]; then
  echo "=== 2. Derive deterministic seed S from local Sillok receipt $RECEIPT ==="
  SEED="$(python3 - "$RECEIPT" <<'PY'
import json, pathlib, sys
receipt = sys.argv[1]
p = pathlib.Path.home() / "riscon/seal/replica/commitments.jsonl"
for line in p.read_text(encoding="utf-8").splitlines():
    o = json.loads(line)
    if o.get("id") == receipt:
        print(int(o["lineSha256"][:8], 16))
        raise SystemExit(0)
raise SystemExit(f"Receipt {receipt} not found in {p}")
PY
)"
fi
echo "Using SEED=$SEED"

mkdir -p "$WORK_DIR/ext" "$WORK_DIR/runs"

echo "=== 3. Checkout pinned external competitor commits ==="
clone_pin() {
  local name="$1" url="$2" commit="$3"
  if [[ ! -d "$WORK_DIR/ext/$name/.git" ]]; then
    git clone "$url" "$WORK_DIR/ext/$name"
  fi
  git -C "$WORK_DIR/ext/$name" checkout --force "$commit"
}
clone_pin FastLanes https://github.com/cwida/FastLanes.git 916286313e0c0a43ee6f990a098b1727b36e1a76
clone_pin TurboPFor https://github.com/powturbo/TurboPFor-Integer-Compression.git 1f646d9
clone_pin FastPFor  https://github.com/fast-pack/FastPFor.git f6afa88
clone_pin simdcomp  https://github.com/lemire/simdcomp.git d530177

echo "=== 4. Build competitors + bench_core21_lock with IDENTICAL arch flags ($ARCH) ==="
UNAME_S="$(uname -s)"
UNAME_M="$(uname -m)"
case "$ARCH" in
  m2max_native) CXX="${CXX:-clang++}"; FLAGS="-O3 -mcpu=native"; TP4_MAKE="" ;;
  zen4_avx512)  CXX="${CXX:-g++}";     FLAGS="-O3 -march=native"; TP4_MAKE="AVX2=1" ;;
  zen4_avx2)    CXX="${CXX:-g++}";     FLAGS="-O3 -march=x86-64-v3"; TP4_MAKE="AVX2=1" ;;
  host_native)
    if [[ "$UNAME_S" == "Darwin" ]]; then
      CXX="${CXX:-clang++}"; FLAGS="-O3 -mcpu=native"; TP4_MAKE=""
    elif [[ "$UNAME_M" == "aarch64" || "$UNAME_M" == "arm64" ]]; then
      CXX="${CXX:-g++}"; FLAGS="-O3 -mcpu=native"; TP4_MAKE=""
    else
      CXX="${CXX:-g++}"; FLAGS="-O3 -march=native"; TP4_MAKE="AVX2=1"
    fi
    ;;
  *) echo "Unsupported --arch: $ARCH" >&2; exit 2 ;;
esac

make -C "$WORK_DIR/ext/TurboPFor" clean >/dev/null 2>&1 || true
make -C "$WORK_DIR/ext/TurboPFor" -j4 $TP4_MAKE libic.a
cmake -S "$WORK_DIR/ext/FastPFor" -B "$WORK_DIR/ext/FastPFor/build" -DCMAKE_BUILD_TYPE=Release -DWITH_TEST=OFF -DCMAKE_CXX_FLAGS="$FLAGS"
cmake --build "$WORK_DIR/ext/FastPFor/build" -j4
cmake -S "$WORK_DIR/ext/simdcomp" -B "$WORK_DIR/ext/simdcomp/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$FLAGS"
cmake --build "$WORK_DIR/ext/simdcomp/build" -j4

"$CXX" -std=c++20 $FLAGS -I"$WORK_DIR/ext/FastPFor/headers" -c "$SCRIPT_DIR/wrap_fastpfor.cpp" -o "$WORK_DIR/wrap_fastpfor.o"
"$CXX" -std=c++20 $FLAGS \
  -I"$SCRIPT_DIR/frozen_headers" \
  -I"$WORK_DIR/ext/FastLanes/src/include" \
  -I"$WORK_DIR/ext/TurboPFor/include" \
  -I"$WORK_DIR/ext/simdcomp/include" \
  "$SCRIPT_DIR/bench_core21_lock.cpp" \
  "$WORK_DIR/wrap_fastpfor.o" \
  "$WORK_DIR/ext/FastLanes/src/primitives/fls_generated/fallback/scalar_aav_uf1/fallback_scalar_aav_1024_uf1_pack_src.cpp" \
  "$WORK_DIR/ext/FastLanes/src/primitives/fls_generated/fallback/scalar_aav_uf1/fallback_scalar_aav_1024_uf1_unpack_src.cpp" \
  "$WORK_DIR/ext/FastLanes/src/primitives/fls_generated/fallback/scalar_aav_uf1/fallback_scalar_aav_1024_uf1_unffor_src.cpp" \
  "$WORK_DIR/ext/FastLanes/src/primitives/fls_generated/fallback/scalar_aav_uf1/fallback_scalar_aav_1024_uf1_rsum_src.cpp" \
  "$WORK_DIR/ext/FastLanes/src/primitives/fls_generated/fallback/scalar_aav_uf1/fallback_scalar_aav_1024_uf1_unrsum_src.cpp" \
  "$WORK_DIR/ext/FastLanes/src/primitives/fls_generated/fallback/scalar_aav_uf1/fallback_scalar_aav_1024_uf1_transpose_src.cpp" \
  "$WORK_DIR/ext/FastLanes/src/primitives/fls_generated/fallback/scalar_aav_uf1/fallback_scalar_aav_1024_uf1_untranspose_src.cpp" \
  "$WORK_DIR/ext/TurboPFor/libic.a" \
  "$WORK_DIR/ext/simdcomp/build/libsimdcomp.a" \
  "$WORK_DIR/ext/FastPFor/build/libFastPFOR.a" \
  -o "$WORK_DIR/bench_core21_lock"

echo "=== 5. Prepare deterministic unseen inputs (seed=$SEED) ==="
python3 "$SCRIPT_DIR/prepare_unseen_inputs.py" \
  --seed "$SEED" \
  --catalog-dir "$CATALOG_DIR" \
  --out-dir "$WORK_DIR/unseen_inputs"

echo "=== 6. Execute $N_RUNS fresh-process independent runs ==="
RUN_FILES=()
for ((r=1; r<=N_RUNS; ++r)); do
  OUT_J="$WORK_DIR/runs/${ARCH}_run${r}.json"
  echo "[run $r/$N_RUNS] -> $OUT_J"
  if command -v taskset >/dev/null 2>&1; then
    taskset -c 0 "$WORK_DIR/bench_core21_lock" --seed "$((SEED + r))" --col-list "$WORK_DIR/unseen_inputs/col_list.tsv" --trials 7 --out-json "$OUT_J"
  else
    "$WORK_DIR/bench_core21_lock" --seed "$((SEED + r))" --col-list "$WORK_DIR/unseen_inputs/col_list.tsv" --trials 7 --out-json "$OUT_J"
  fi
  RUN_FILES+=("$OUT_J")
done

echo "=== 7. Compute 10,000-resample bootstrap 95% CIs and evaluate verdict ==="
python3 "$SCRIPT_DIR/grade_core21_lock.py" \
  --seed "$SEED" \
  --arch "$ARCH" \
  --runs "${RUN_FILES[@]}" \
  --out "$WORK_DIR/grade_${ARCH}.json"

echo "DONE: $WORK_DIR/grade_${ARCH}.json"
