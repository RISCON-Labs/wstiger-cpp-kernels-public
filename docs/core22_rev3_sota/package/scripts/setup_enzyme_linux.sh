#!/usr/bin/env bash
# wstiger-cpp-kernels bench_sota: build the Enzyme clang plugin on a Linux x86_64 / ARM64 grading
# VM (Ubuntu 22.04 / 24.04) and build the Enzyme harness against it.
#
# STATUS: written for the independent grader. It has NOT been executed by the authoring session
# (the development host is macOS without an LLVM development install), so no Enzyme result
# exists in this package. Run it on the grading VM, then add the printed executable to the
# benchmark directory; verify_gates.py picks up ws_bench_enzyme automatically.
#
#   LLVM_VER=17 scripts/setup_enzyme_linux.sh
# Pins: EnzymeAD/Enzyme tag v0.0.312 (commit 3e2a5fb885228974dc14326d94bcd17b8cd76991 as reported
# by the GitHub API on 2026-12-06). The script stops if the checked-out commit differs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLVM_VER="${LLVM_VER:-17}"
ENZYME_TAG="${ENZYME_TAG:-v0.0.312}"
ENZYME_COMMIT="${ENZYME_COMMIT:-3e2a5fb885228974dc14326d94bcd17b8cd76991}"
WORK="${ENZYME_WORK:-$ROOT/build/enzyme}"

[ "$(uname)" = Linux ] || { echo "this script is for Linux grading VMs"; exit 1; }
if ! command -v "clang++-$LLVM_VER" >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y "clang-$LLVM_VER" "llvm-$LLVM_VER-dev" "libclang-$LLVM_VER-dev" "lld-$LLVM_VER" cmake ninja-build git
fi
mkdir -p "$WORK"
if [ ! -d "$WORK/Enzyme/.git" ]; then
  git clone --depth 1 --branch "$ENZYME_TAG" https://github.com/EnzymeAD/Enzyme.git "$WORK/Enzyme"
fi
got="$(git -C "$WORK/Enzyme" rev-parse HEAD)"
[ "$got" = "$ENZYME_COMMIT" ] || { echo "Enzyme commit mismatch: got $got want $ENZYME_COMMIT"; exit 1; }
cmake -G Ninja -S "$WORK/Enzyme/enzyme" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_DIR="/usr/lib/llvm-$LLVM_VER/lib/cmake/llvm" -DClang_DIR="/usr/lib/llvm-$LLVM_VER/lib/cmake/clang"
cmake --build "$WORK/build" --target ClangEnzyme-"$LLVM_VER"
PLUGIN="$(find "$WORK/build" -name "ClangEnzyme-$LLVM_VER.so" | head -1)"
[ -n "$PLUGIN" ] || { echo "ClangEnzyme plugin was not built"; exit 1; }
echo "Enzyme plugin: $PLUGIN"

# Build the harness: every executable with the same compiler and flags, Enzyme included.
WS_CXX="clang++-$LLVM_VER" bash "$ROOT/scripts/setup_third_party.sh"
cmake -S "$ROOT/bench_sota" -B "$ROOT/build/bench_cmake" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="clang++-$LLVM_VER" -DENABLE_ENZYME=ON -DENZYME_PLUGIN="$PLUGIN" -DENZYME_VERSION="$ENZYME_TAG"
cmake --build "$ROOT/build/bench_cmake" -j "$(nproc)"
echo "built: $ROOT/build/bench_cmake/ws_bench_enzyme"
echo "next:  python3 -I scripts/verify_gates.py --build-dir build/bench_cmake --suite <suite.json>   (see GROUND_TRUTH_SPEC.md 6)"
