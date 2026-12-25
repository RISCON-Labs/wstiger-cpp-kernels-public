# wstiger-cpp-kernels

[![wstiger-cpp-kernels CI](https://github.com/RISCON-Labs/wstiger-cpp-kernels-public/actions/workflows/ci.yml/badge.svg)](https://github.com/RISCON-Labs/wstiger-cpp-kernels-public/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Three quantitative finance numerical and data kernels in header-only C++20, with zero external dependencies and a dedicated negative-control suite. Developed as **wstiger-cpp-kernels** (formerly `riscon-cpp-kernels`) for the WSTiger financial research group at [RISCON Labs](https://risconlabs.com/overview), where one human audits advanced AI systems. Any kernel used in that audit must produce bit-reproducible answers across machines and reject invalid input instead of returning a silent number.

| Core | Scope | Apple M2 Max (portable Release) |
|---|---|---|
| **21. Columnar scan and bit-packing** | 128-int FOR blocks, zone maps, fused SIMD filter and sum | 219.31 Grows/s (billion rows/s) selective tick filter (vs 12.67 plain SIMD, 2.47 scalar); 4.85x compression |
| **22. Adjoint algorithmic differentiation** | Flat SoA tape, statement compression, per-path rewind, thread-local tapes | 505 Asian option Greeks (252 steps, 1,000 paths) in 39.5 ms on 1 thread (2.7x price) |
| **24. Sparse LDLT and ADMM QP** | Natural/RCM/MinDegree/AMD ordering, quasi-definite KKT, residual-monitored refinement | 100,201 x 100,201 portfolio KKT factored in 256.52 ms (5.11M nnz(L) vs 1.26B natural) |
| **24. Interior-point QP solver** | Sparse proximal interior-point method with a C interface, a Python wrapper, and a separate C11 solution checker | See [`core24_qp/`](core24_qp/README.md) |

**How it is checked.** The public headers total about 8,700 lines. The tests total about 11,200 lines, including 9,917 lines of negative controls covering bit flips, wrapped sizes, non-finite inputs, injected allocation failures, and stale handles. Hosted CI builds and runs on Ubuntu 24.04 (GCC and Clang) and macOS arm64 (AppleClang) under Release, ASan/UBSan, and ThreadSanitizer, and verifies that each public header compiles standalone. The Monte Carlo and sparse-solver headers refuse to compile with `-ffast-math` or `-ffinite-math-only`.

```bash
git clone https://github.com/RISCON-Labs/wstiger-cpp-kernels-public.git && cd wstiger-cpp-kernels-public
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel 4 && ctest --test-dir build --output-on-failure
```

**What it does not claim.** Microbenchmark timings come from one machine; re-run them on your hardware. Exact rounding and fail-closed validation cost throughput compared to the archived v0 baseline: Core 22 runs 3.2x to 4.9x slower, and the Core 21 12-thread tick scan dropped from 163.03 to 75.98 Grows/s. In Core 24, the largest ADMM fixture now runs in 254.2 s versus 88 s in v0, though the two runs use different matrices and are not directly comparable. Core 23 (lock-free ring buffer) is not included. Full logs live in [`docs/`](docs/).

## Provenance

These are independent, zero-dependency C++20 header-only kernels from [RISCON Labs](https://github.com/RISCON-Labs). The algorithms come from published papers, public documentation, and textbook definitions in the cited references. For Cores 21 and 22, the authors did not consult third-party source repositories (an author attestation, not an independently verifiable property of the code). Every kernel ships with numerical accuracy tests, fail-closed negative controls, and self-checking benchmarks.

In December 2026, before releasing the Core 24 QP solver, we compared the Core 24 code with the sources of SuiteSparse, QDLDL, OSQP, and PIQP. Some sparse factorization routines in the unreleased solver, and the elimination-tree and numeric factorization loops in `core24_sparse/include/qc/ldl.hpp`, were too close to the LGPL-licensed LDL and CSparse packages in SuiteSparse. We replaced them with different algorithms. Commits before this change still contain the old loops.

## Offline Local Verification

Building and verifying a local checkout require zero external libraries, zero network access, and zero API keys. You need a C++20 compiler with `<numbers>`, `<barrier>`, `<span>`, concepts, and platform threads (tested in CI on `ubuntu-24.04` GCC/Clang and `macos-15` AppleClang, plus local Apple Clang 21.0.0 on macOS arm64) and CMake `>= 3.20`.

```bash
git clone https://github.com/RISCON-Labs/wstiger-cpp-kernels-public.git
cd wstiger-cpp-kernels-public
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel 4 && ctest --test-dir build --output-on-failure
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DQC_SANITIZE=ON && cmake --build build-san --parallel 4 && \
  UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ASAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san --output-on-failure
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DQC_TSAN=ON && \
  cmake --build build-tsan --target test_aad test_negative_controls --parallel 4 && \
  TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1 ./build-tsan/test_aad && \
  TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1 ./build-tsan/test_negative_controls
```

Build options and Linux sanitizer notes:
- **Host tuning:** Pass `-DQC_NATIVE=ON` to enable `-march=native` / `-mcpu=native` for local benchmarking. Default `OFF` keeps builds portable across CPUs and CI runners.
- **CMake `add_subdirectory()`:** Link against `riscon_cpp_kernels::core21`, `riscon_cpp_kernels::core22`, and `riscon_cpp_kernels::core24`.
- **Linux high ASLR entropy:** If TSan or ASan shadow mapping fails on a Linux host, run sanitizers in a disposable VM (a container shares host `vm.mmap_rnd_bits`). If you lower `vm.mmap_rnd_bits=28` on a host, restore the original value via `EXIT`/`INT`/`TERM` traps.

## Negative Controls and Refutation Suite

`tests/test_negative_controls.cpp` and `tests/test_alloc_controls.cpp` check explicit failure modes and boundary violations so defects cannot pass silently. The full per-fixture catalog is documented in [`docs/negative-controls.md`](docs/negative-controls.md).

| Control | Headers | Fault classes tested | Verified behavior |
|---|---|---|---|
| **NC-01** | `qc/bitpack.hpp`, `qc/column.hpp` | 1-bit flips, widths `> 32`, `SIZE_MAX` wraps, `bad_alloc` copy, tampered `from_raw()` headers | Exact bit-flip localization; compile-time `B <= 32`; `length_error` / `out_of_range` without mutating caller state |
| **NC-02** | `qc/column.hpp` | Inverted/empty/tail bounds, decoded-empty gaps, `uint64_t` sum overflow, invalid block slices | Exact zeroed bitmaps and `ScanStats`; `overflow_error` on sum wrap; `out_of_range` on bad block ranges |
| **NC-03 / NC-03b** | `qc/aad.hpp`, `qc/mc_asian.hpp` | Stale/foreign handles, nested `UseTape` lifetime, capacity limits, `Setup` checks, extreme/subnormal exact rounding, TSan | `logic_error` / `invalid_argument` / `overflow_error` with RAII tape rollback; certified moneyness and adaptive rate recovery |
| **NC-04** | `qc/sparse.hpp`, `qc/ldl.hpp`, `qc/qp_admm.hpp` | 64-bit index wraps, malformed CSC, `bad_alloc` factor, numeric breakdown, 3-way PSD checks, objective overflow, infeasible QP | Strong exception safety preserves prior factors; `Indefinite` / `Inconclusive` PSD split; `numerical_failure` and `objective_failure` flags |

## Implemented Cores and Current-Revision Benchmarks

Current-revision portable Release measurements (`-DCMAKE_BUILD_TYPE=Release -DQC_WERROR=ON -DQC_NATIVE=OFF`, Apple Clang 21.0.0, `libc++`, Apple M2 Max, `2026-11-27`) are archived in [`docs/bench21_current_m2max.txt`](docs/bench21_current_m2max.txt), [`docs/bench22_current_m2max.txt`](docs/bench22_current_m2max.txt), and [`docs/bench24_current_m2max.txt`](docs/bench24_current_m2max.txt). Every measured header, benchmark driver, and `CMakeLists.txt` SHA-256 stamp is verified 1-to-1 in `.github/workflows/ci.yml`. Earlier raw v0 logs (`docs/bench*_m2max.txt`) remain archived as historical reference only. The Core 24 timings were measured before `ldl.hpp` was replaced on 2026-12-24 (see [Provenance](#provenance)). The current file returns bit-identical results in our tests, and its timings have not been remeasured.

| Core | Headers | Verification suite | Apple M2 Max (portable Release, SHA-256 stamped) |
|---|---|---|---|
| **Core 21** | `qc/bitpack.hpp`, `qc/column.hpp` | Widths `0..32` x 200 trials; fused scan/sum; 6 distributions x 9 sizes (`tests/test_columnar.cpp`) | 219.31 Grows/s tick filter (0.258%, 4.85x compression); 233.29 Grows/s count+sum; 75.98 Grows/s 12T (8.315%); 38.03 Grows/s 12-bit 50% 12T ([notes](docs/core21-notes.md)) |
| **Core 22** | `qc/aad.hpp`, `qc/mc_asian.hpp` | Analytic derivatives (`1e-13`), Black-Scholes vs FD, MC AAD vs CRN FD, statement vs naive tape (`<= 1e-11`), 1 vs 4T parity (`< 1e-12`) | `1000 252`: 505 Greeks in 39.5 ms 1T (2.7x price), 10.2 ms 12T (2.8x). `100000 252`: 3,395.7 ms 1T (2.2x), 830.5 ms 12T (2.9x) ([notes](docs/core22-notes.md)) |
| **Core 24** | `qc/sparse.hpp`, `qc/ordering.hpp`, `qc/ldl.hpp`, `qc/qp_admm.hpp` | Exact symbolic fill vs dense elimination, residuals `< 1e-12` SPD / `< 1e-11` KKT, inertia, 300-asset portfolio KKT (`tests/test_sparse.cpp`) | 1.03 ms factor on 4,041 KKT (vs 1,182 ms dense); 310.1 ms analyze + 256.52 ms factor on 100,201 KKT (5.11M nnz(L)); ADMM QP 0.48 s / 9.7 s / 254.2 s ([notes](docs/core24-notes.md)) |

## Running the Benchmarks Locally

Portable Release build (matches `docs/bench*_current_m2max.txt`):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DQC_WERROR=ON -DQC_NATIVE=OFF && cmake --build build --parallel 4
./build/bench_columnar             # 2^26 rows by default
./build/bench_aad 1000 252         # 1,000 paths, 252 steps
./build/bench_aad 100000 252       # 100,000 paths, 252 steps
./build/bench_sparse               # full sweep (~9.2 min on M2 Max); pass --quick for a fast smoke run
```

Optional host-tuned build (`-DQC_NATIVE=ON`):

```bash
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DQC_NATIVE=ON && cmake --build build-native --parallel 4
./build-native/bench_columnar
./build-native/bench_aad
./build-native/bench_sparse --quick
```

## Core 21 BitPack Rev 3 SOTA Lock Package

While `core21_columnar/` keeps the SHA-256-stamped baseline referenced by `docs/bench21_current_m2max.txt`, [`docs/core21_rev3_sota/`](docs/core21_rev3_sota/README.md) (release tag `core21-rev3-repro-v1`) mirrors the exact byte-identical sealed **Core 21 BitPack Rev 3** headers (`bitpack_vnext.hpp` `f2b49fa0...`, `bitpack.hpp` `e4e863ce...`, MIT OR Apache-2.0), pre-locked specification, unseen ClickBench + Public BI catalogs, standalone harness (`--seed 2420368647` without local Sillok files), and archived raw run JSONs:

- **Sealed cross-architecture results (`S-20261204-2349`, `S-20261205-2549`, `S-20261205-2551`):** Across `m2max_native` (ARM64 NEON), `zen4_avx512` (EPYC 9V74), and `zen4_avx2` (`x86-64-v3`), 3 fresh processes x 7 trials, 10,000-resample paired bootstrap (`S = 2420368647`), Claim (I) `A2` 16M streaming `Delta-Seq` (`bw=1..20`) passes `ci95_lo > 1.00` against all 4 pinned comparators (`FastLanes@91628631` 2.31x–3.95x, `TurboPFor@1f646d9` 1.39x–1.99x, `simdcomp@d530177` 1.55x–1.65x, `FastPFor@f6afa88` 2.94x–3.75x); Claim (II) passes `ci95_lo > 1.00` vs `FastLanes` on `A2 Unpack`, `A2 FOR`, and 41 unseen real FOR columns (1.48x–2.16x) and vs `FastPFor` on `A2 Unpack` (1.09x–1.11x).
- **Explicit trade-offs and exclusions:** Delta-Seq compression ratio is `3.31x` vs `3.69x–3.81x` (`+0.69 bit/val` for 32-base/1024 metadata); Unpack/FOR vs `TurboPFor` and `simdcomp` are at parity in several cells (`real_for` vs `tp4` `0.990x–0.999x` on Zen 4); the 2 post-lock monotonic real columns were constant (`0.908x–0.932x` vs `tp4`/`sc` on Zen 4); L1-resident workloads (`A1`) and fused scans (`C`) are excluded. Run `./docs/core21_rev3_sota/verify_local.sh` for fast offline checks.

### Core 21 BitPack Rev 4

[`core21_rev4/`](core21_rev4/README.md) stores the 32 lane starts of a Delta vector in 48 bytes instead of 128. The compression ratio over widths 1 to 20 rises from 3.31 to 3.61, and decoding is 3 to 4% slower at the median width on an AMD EPYC 7R13. It has not been graded in a sealed run.

## Core 22 AAD Rev 3 Comparison and Rev 4

`core22_aad/` keeps the revision that the timings in this README were measured on. Two newer revisions of `qc/aad.hpp` are used the same way.

- **[Rev 3](docs/core22_rev3_sota/README.md)** was timed against CoDiPack, XAD, CppAD, Adept 2, and Stan Math in a sealed run on problems chosen afterwards. On an Apple M2 Max it was faster in all 72 comparisons, by 1.08x to 9.23x. The first attempt, with Rev 2, had failed in 4 of 72. On an x86-64 server with GCC, Rev 3 missed the criterion in 31 of 126 comparisons.
- **[Rev 4](core22_rev4/README.md)** removes that weakness: 126 of 126 on the same type of server and the same problems. Since version 4.2 the same holds on an Intel Xeon 8488C. It returns the same gradient bits as Rev 3, except in two rare cases that Rev 3 got wrong and version 4.4 corrects. It has not been graded in a sealed run.

## Core 24 QP v6.12 Scorecard and Independent KKT Verifier

[`core24_qp/`](core24_qp/README.md) contains the solver source, version 6.15.1. The benchmark below was run on version 6.12, which is not published because some of its routines were too close to LGPL-licensed code (see [Provenance](#provenance)). [`docs/core24_v612_sota/`](docs/core24_v612_sota/README.md) holds the grading package, and GitHub Release `core24-v612-audit-v1` attaches the sealed 18 raw JSONL solver logs and `set1_597145426_problems.tar.gz` (68.9 MB) for offline re-grading and C11 KKT auditing:

- **30/30-cell sealed single-shot scorecard (`S-20261216-5373 HIT`):** Post-seal unseen `osqp_benchmarks` Set 1 (`S = 597145426`, 105 QPs) across two single-threaded CPU architectures (Linux x86-64 EPYC 9V74 and Linux ARM64 Graviton2; T4G GPU idle) x 3 accuracies (`1e-3`, `1e-6`, `1e-9`) x 5 pinned PyPI comparators (`PIQP 0.8.1` 1.52x to 1.88x, `Clarabel 0.11.1` 4.01x to 13.68x, `ProxQP 0.8.4` 168.9x to 253.2x, `HiGHS 1.16.1` 369.5x to 23,111x, `OSQP 1.1.3` 66.1x to 457.1x). Core 24 solved `5,670/5,670` cases with `false_solved = 0`, `raw_false_solved = 0`, and `315/315` cross-architecture 0-ULP bit-identity.
- **Independent verification artifacts:** Zero-dependency C11 Sterbenz-Neumaier double-double KKT verifier (`qp_kkt_verify.h/.c`), Python reference KKT verifier (`qp_io_and_verify.py`), 6-proof CBMC bounded model-checking harness (`harness_qp_kkt_verify.c`), pre-locked spec (`LOCK-v612.md`), and two independent grading scripts agreeing to 6 decimal places across all 30 cells (`./docs/core24_v612_sota/verify_local.sh`).
- **Scope boundary:** Results apply strictly to post-seal `osqp_benchmarks` Set 1 (CPU-only) and do not claim superiority over PIQP on `Maros-Meszaros 138` at `1e-9`.

## Known Limits

- **Supported compilers:** GCC, Clang (non-MSVC frontend), and AppleClang are supported. MSVC and `clang-cl` are not targeted. Core 21 uses GCC/Clang `vector_size` extensions (NEON on `arm64`, SSE2 baseline on `x86_64`).
- **Strict IEEE-754 flags required:** Cores 22 and 24 require `-ffp-contract=off` and no fast/unsafe-math flags. `qc/mc_asian.hpp`, `qc/ldl.hpp`, and `qc/qp_admm.hpp` emit `#error` if `__FAST_MATH__` or `__FINITE_MATH_ONLY__` is defined (`qc/mc_asian.hpp` also rejects x87 extended precision via `FLT_EVAL_METHOD`). Partial flags such as `-funsafe-math-optimizations`, `-fassociative-math`, and `-fno-signed-zeros` do not set `__FAST_MATH__`; consumers must keep them off and pass `-ffp-contract=off` when including headers without CMake.
- **Core 22 exact-rounding scope:** `try_direct_unit_diff` certifies binary64 payoff rounding inside supported bounds and fails closed with `std::overflow_error` when an interval crosses a binary64 midpoint. `certify_moneyness_sign` certifies exercise sign for `|delta_i| <= 1.0` and fails closed when `Inconclusive`. Outside those domains (`m > 2^37` or `|delta_i| > 1.0`), standard binary64 evaluation runs without interval certification. On extreme scales, overflowing worker sweeps replay with a `2^-512` seed shift and fail closed if any Greek remains non-finite. Full details live in [`docs/core22-notes.md`](docs/core22-notes.md).
- **Core 24 ADMM limits (`core24_sparse/`):** `solve_qp` requires `P` to be diagonal-PSD or numerically positive definite (singular non-diagonal PSD Hessians return `psd_inconclusive`; model factor risk with auxiliary variables `t = F^T x`). It provides no infeasibility certificates (`converged = true` checks residual tolerances only) and omits Ruiz equilibration and solution polishing, so ill-conditioned QPs need thousands of iterations (see [`docs/core24-notes.md`](docs/core24-notes.md)).
- **Core 23 omitted:** Core 23 (lock-free ring buffer) is planned and intentionally absent until verified.

## License

Dual-licensed under either of [MIT License](LICENSE-MIT) or [Apache License, Version 2.0](LICENSE-APACHE) at your option (`Copyright (c) 2026 RISCON Co., Ltd. and wstiger-cpp-kernels Contributors`).

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository shall be dual-licensed as above, without any additional terms or conditions.
