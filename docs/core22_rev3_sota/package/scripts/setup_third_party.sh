#!/usr/bin/env bash
# wstiger-cpp-kernels bench_sota: fetch, verify and prepare the pinned competitor libraries.
# Every tarball is checked against the SHA-256 recorded in third_party/PROVENANCE.md before it
# is unpacked; a mismatch aborts. Nothing upstream is patched.
#   scripts/setup_third_party.sh            fetch (if missing), verify, unpack, configure
#   WS_OFFLINE=1 scripts/setup_third_party.sh   never download; fail if a tarball is missing
# Works on macOS and Linux (needs curl, tar, cmake, make, a C++20 compiler).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TP="$ROOT/third_party"
TB="$TP/_tarballs"
CXX="${WS_CXX:-clang++}"
mkdir -p "$TB"

# name | directory | tarball | url | sha256
PINS='CoDiPack|codipack|CoDiPack-v3.1.3.tar.gz|https://github.com/SciCompKL/CoDiPack/archive/refs/tags/v3.1.3.tar.gz|a972ca0a97875f2d43d55086b1eb80b4e5655157ffc4937929b14ba1f9c085b5
CppAD|cppad|CppAD-20260000.0.tar.gz|https://github.com/coin-or/CppAD/archive/refs/tags/20260000.0.tar.gz|41ec617bb1e4163da381aaa5083a152e033631e9b5e135ccdc3466aaa1dc9001
Adept-2|adept2|Adept-2-v2.1.3.tar.gz|https://github.com/rjhogan/Adept-2/archive/refs/tags/v2.1.3.tar.gz|7a982e537db456df90a32d81b95d40cb69448fb41f78ca0f678f51e35d68118b
Stan Math|stanmath|stan-math-v5.4.0.tar.gz|https://github.com/stan-dev/math/archive/refs/tags/v5.4.0.tar.gz|f06cfc9a211efdd7341bda0a9b341eca1616826a00f5f3d8b11899de4b622797
XAD|xad|xad-v2.3.0.tar.gz|https://github.com/auto-differentiation/xad/archive/refs/tags/v2.3.0.tar.gz|142d877d57899ccc81ce973f073a509b30206b1e0be301521efffa244363b1ab'

sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

echo "$PINS" | while IFS='|' read -r name dir tarball url want; do
  f="$TB/$tarball"
  if [ ! -f "$f" ]; then
    [ "${WS_OFFLINE:-0}" = "1" ] && { echo "missing $tarball (WS_OFFLINE=1)"; exit 1; }
    echo "fetching $name: $url"
    curl -sSL --fail -o "$f" "$url"
  fi
  got="$(sha256_of "$f")"
  [ "$got" = "$want" ] || { echo "SHA-256 MISMATCH for $tarball: got $got want $want"; exit 1; }
  echo "verified $tarball"
  if [ ! -d "$TP/$dir" ]; then
    mkdir -p "$TP/$dir"
    if [ "$dir" = stanmath ]; then
      tar -xzf "$f" -C "$TP/$dir" --strip-components=1 --exclude='*/test/*' --exclude='*/doxygen/*' \
        --exclude='*/lib/benchmark*' --exclude='*/lib/cpplint*' --exclude='*/lib/opencl*'
    else
      tar -xzf "$f" -C "$TP/$dir" --strip-components=1
    fi
    echo "unpacked $name -> third_party/$dir"
  fi
done

# CppAD: its own CMake configure step writes include/cppad/configure.hpp. CppAD's CMake needs
# pkg-config; where none is installed the stand-in scripts/shims/pkg-config answers "no optional
# packages" (it never prints flags), which is the configuration recorded in PROVENANCE.md.
if [ ! -f "$TP/cppad/include/cppad/configure.hpp" ]; then
  PKG=()
  command -v pkg-config >/dev/null 2>&1 || PKG=(-DPKG_CONFIG_EXECUTABLE="$ROOT/scripts/shims/pkg-config")
  cmake -S "$TP/cppad" -B "$ROOT/build/cppad_cfg" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CXX" "${PKG[@]}" \
    -Dcppad_cxx_flags="-std=c++20 -O3 -ffp-contract=off" -Dcppad_prefix="$ROOT/build/cppad_install" >"$ROOT/build/cppad_cfg.log" 2>&1
  echo "configured CppAD (configure.hpp written by upstream CMake)"
fi

# XAD: upstream CMake configure only (generates Config.hpp / Version.hpp); its Tape.cpp is then
# compiled by the harness with the common flags. Two option sets.
[ -f "$ROOT/build/xad_cfg_default/src/XAD/Config.hpp" ] || cmake -S "$TP/xad" -B "$ROOT/build/xad_cfg_default" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CXX" -DXAD_ENABLE_TESTS=OFF >"$ROOT/build/xad_cfg_default.log" 2>&1
[ -f "$ROOT/build/xad_cfg_fast/src/XAD/Config.hpp" ] || cmake -S "$TP/xad" -B "$ROOT/build/xad_cfg_fast" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CXX" -DXAD_ENABLE_TESTS=OFF -DXAD_USE_STRONG_INLINE=ON \
  -DXAD_NO_THREADLOCAL=ON >"$ROOT/build/xad_cfg_fast.log" 2>&1
echo "configured XAD (default and fast option sets)"

# Stan Math: build its bundled TBB with Stan's own makefile (one job; about 15 s on an M2 Max).
# MATH=./ keeps every make variable relative so a checkout path with spaces works.
if ! ls "$TP/stanmath/lib/tbb/"libtbb.* >/dev/null 2>&1; then
  if [ "$(uname)" = Darwin ]; then tbb=./lib/tbb/libtbb.dylib; else tbb=./lib/tbb/libtbb.so.2; fi
  ( cd "$TP/stanmath" && make -f make/standalone MATH=./ CXX="$CXX" "$tbb" ) >"$ROOT/build/stan_tbb.log" 2>&1
  echo "built Stan Math's bundled TBB"
fi
echo "setup_third_party: OK"
