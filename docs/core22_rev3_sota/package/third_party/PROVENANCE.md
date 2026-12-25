# wstiger-cpp-kernels bench_sota — third-party provenance

Fetched 2026-12-06 (UTC+9 evening) from the official GitHub tag archives. Tags and commit SHAs
are the values returned by the GitHub API on that day. Tarball SHA-256 digests were computed
locally with `shasum -a 256` right after download and are re-verified by
`scripts/setup_third_party.sh` before anything is unpacked. **No upstream file is modified.**

| Library | Tag | Commit (GitHub API) | Tarball (in `third_party/_tarballs/`) | SHA-256 of tarball | License (from the tarball) |
|---|---|---|---|---|---|
| CoDiPack (`SciCompKL/CoDiPack`) | `v3.1.3` | `c25d5c19d8207a1a732cfff0f79ac04cbeef01d8` | `CoDiPack-v3.1.3.tar.gz` | `a972ca0a97875f2d43d55086b1eb80b4e5655157ffc4937929b14ba1f9c085b5` | GPL-3.0 (`LICENSE`) |
| CppAD (`coin-or/CppAD`) | `20260000.0` | `5d51b2aa6d6874c8d561da298a90b3721550d45d` | `CppAD-20260000.0.tar.gz` | `41ec617bb1e4163da381aaa5083a152e033631e9b5e135ccdc3466aaa1dc9001` | EPL-2.0 OR GPL-2.0-or-later |
| Adept 2 (`rjhogan/Adept-2`) | `v2.1.3` | `b44ae4974e8983666dc2ec34cf067c527eb58d03` | `Adept-2-v2.1.3.tar.gz` | `7a982e537db456df90a32d81b95d40cb69448fb41f78ca0f678f51e35d68118b` | Apache-2.0 (`COPYING`) |
| Stan Math (`stan-dev/math`) | `v5.4.0` | `5252d51d47c1d5e78005fc043ad996fad6dd8da8` | `stan-math-v5.4.0.tar.gz` | `f06cfc9a211efdd7341bda0a9b341eca1616826a00f5f3d8b11899de4b622797` | BSD-3-Clause (`LICENSE.md`) |
| XAD (`auto-differentiation/xad`) | `v2.3.0` | `a23d60bfb2b61993f507dd25a5c870ad3fbfb20c` | `xad-v2.3.0.tar.gz` | `142d877d57899ccc81ce973f073a509b30206b1e0be301521efffa244363b1ab` | AGPL-3.0 (`LICENSE.md`) |

Download URL pattern: `https://github.com/<owner>/<repo>/archive/refs/tags/<tag>.tar.gz`.

The unpacked trees (`codipack/`, `cppad/`, `adept2/`, `stanmath/`, `xad/`) are build inputs and
are **not** listed in `frozen_core22_v3_sha256.txt`; the five tarballs are. A grader reproduces
the trees from the tarballs with `scripts/setup_third_party.sh` (`WS_OFFLINE=1` to forbid
network access). These libraries are used here only as local benchmark baselines; this package
does not redistribute them as part of wstiger-cpp-kernels.

## How each library is built (Apple clang 21.0.0, arm64-apple-darwin27.2.0)

Common flags for every benchmark executable, ours included:
`clang++ -std=c++20 -O3 -ffp-contract=off -DNDEBUG`. Third-party headers are `-isystem`
includes; third-party translation units are compiled with the same flags plus `-w`.

- **CoDiPack** — header-only (`third_party/codipack/include`). All configuration macros at
  upstream defaults (`CODI_CheckJacobianIsZero=true`, `CODI_SkipZeroAdjointEvaluation=true`,
  `CODI_RemoveDuplicateJacobianArguments=0`, `CODI_ForcedInlines=0`). Four tape types:
  `codi::RealReverse` (jlin), `RealReverseIndex` (jidx), `RealReversePrimal` (plin),
  `RealReversePrimalIndex` (pidx).
- **CppAD** — header-only after CppAD's own CMake configure step writes
  `include/cppad/configure.hpp`. CppAD's CMake requires `pkg-config`, which is not installed on
  the development host; `scripts/shims/pkg-config` is a stand-in that reports a version and
  answers "module not found" to every query, so CppAD configures with no optional packages
  (`cppad_has_eigen/adolc/ipopt/colpack/sacado/fadbad = 0`, `CPPAD_TAPE_ADDR_TYPE unsigned int`,
  `CPPAD_MAX_NUM_THREADS 48`). All values in `configure.hpp` come from upstream's probes.
  On a host with `pkg-config` the stand-in is not used.
- **Adept 2** — the git tag ships no generated `config.h` (autotools is not installed on the
  development host). The harness compiles the unmodified upstream sources `adept/Stack.cpp`,
  `StackStorageOrig.cpp`, `Storage.cpp`, `settings.cpp`, `jacobian.cpp`, `index.cpp`,
  `Array.cpp` without `HAVE_CONFIG_H` (no BLAS/LAPACK), which is what Adept's own
  `adept_source.h` single-header mode does.
- **Stan Math** — headers plus its bundled Eigen 5.0.1, Boost 1.87.0, TBB 2020.3 and
  SUNDIALS 6.1.1 headers. Stan Math requires linking TBB; the bundled TBB is built by Stan's own
  makefile (`make -f make/standalone MATH=./ CXX=clang++ ./lib/tbb/libtbb.dylib`, 13.7 s, one
  job). Compiled with Stan's required `-D_REENTRANT`.
- **XAD** — XAD's own CMake *configure* step generates `Config.hpp` / `Version.hpp` /
  `Export.hpp`; the harness then compiles upstream `src/Tape.cpp` with the common flags.
  (XAD's CMake *build* hard-codes `-mmacosx-version-min=10.9 -Werror`, which the current
  macOS SDK rejects; only its configure step is used.) Two option sets:
  `xad` = upstream defaults; `xad_fast` = `XAD_USE_STRONG_INLINE=ON`, `XAD_NO_THREADLOCAL=ON`.

## Enzyme (`EnzymeAD/Enzyme`) — not compiled here

Checked on the development host: no `opt`, no `llvm-config`, no Homebrew `llvm`, no Enzyme
plugin; `cmake -S bench_sota -DENABLE_ENZYME=ON` stops at `find_package(Enzyme)`. Therefore
**this package contains no Enzyme measurement of any kind.** Provided instead:
`bench_sota/src/lib_enzyme.cpp` (harness source, uncompiled), the `ENABLE_ENZYME` CMake option,
and `scripts/setup_enzyme_linux.sh`, which pins tag `v0.0.312`
(commit `3e2a5fb885228974dc14326d94bcd17b8cd76991` per the GitHub API on 2026-12-06) and verifies
the checked-out commit before building.

## Archived engine reference

`bench_sota/ref/qc_v1/qc/aad.hpp` is a byte-identical copy of the Core 22 header before this
work (`SHA-256 7bf4606f55670f42947ec6af4f1407fdf0d22dd1bb6fc9558f3876d5b6ddbed2`, equal to
`_public_staging/riscon-cpp-kernels/core22_aad/include/qc/aad.hpp` at copy time). It is built as
`wstiger_v1` so the old and new engines are timed by the same harness.
