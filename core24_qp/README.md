# Core 24 QP v6.15

A sparse proximal interior-point solver for convex quadratic programs, written in C++20 with no external dependencies.

```
minimize    1/2 x'Px + q'x
subject to  l <= Ax <= u
```

It uses its own sparse LDL' factorization, a Mehrotra predictor-corrector with extra centrality corrections, and iterative refinement with double-double residuals. It returns separate statuses for primal infeasible, dual infeasible, and nonconvex problems. The method belongs to the same family as [PIQP](https://github.com/PREDICT-EPFL/piqp).

## Build and test

```bash
cmake -S core24_qp -B build-qp && cmake --build build-qp --parallel 4 && ctest --test-dir build-qp --output-on-failure
```

This directory is a standalone project. Do not mix its headers with `core24_sparse/`, which has older files under the same names. Fast-math flags are rejected at compile time.

## Use

- **C or C++:** include [`src/core24_qp_capi.h`](src/core24_qp_capi.h) and link `libcore24_qp`. `core24_solve_qp_csc` takes the form above. `core24_solve_qp_qpsolvers` takes `Gx <= h, Ax = b, lb <= x <= ub`.
- **Python:** [`src/core24_qp.py`](src/core24_qp.py) is a `ctypes` wrapper. It needs `numpy`, `scipy`, and `qpsolvers`, and finds the library through `CORE24_QP_LIB=/path/to/libcore24_qp.so`.

Default tolerances are absolute and equal to `1e-6` for the primal residual, dual residual, and duality gap. Set them in `Core24Settings`.

## Checking a solution

[`src/qp_kkt_verify.c`](src/qp_kkt_verify.c) is a separate C11 checker. It recomputes the residuals, dual signs, and duality gap from the original problem and shares no code with the solver. The tests pass every accepted solution through it. A CBMC harness for the checker is in [`cbmc/`](cbmc/).

## Finishing at tight tolerances

At a tolerance of `1e-9`, a problem whose objective is around `1e7` cannot be judged by ordinary double precision: one unit in the last place of the objective is already `1.9e-9`. A point that solves the problem can still fail the absolute duality-gap test.

v6.15 adds a stage for this case, [`src/core24_finish.cpp`](src/core24_finish.cpp). It starts from the point the solver returned and moves single coordinates by a few units in the last place. It tracks both residuals and the gap in double-double arithmetic, and it reports a point as valid only if all three are inside the tolerances.

- The stage runs only when the solver's own answer is not accepted, so every problem v6.14 already solved gets the same answer, bit for bit.
- The Python wrapper returns a finished point only if the public `qpsolvers` formulas also accept it on your machine. Those formulas round, so the stage may try up to 256 valid points until one passes both checks. If none does, the wrapper reports the problem as not solved and sets `extras["exact_valid"]`.
- Pass `finish=False` to turn the stage off.

Results on all 138 Maros-Meszaros problems are in [`docs/core24_v615`](../docs/core24_v615/README.md).

## Same bits in every 6.15.x release

v6.15.1 is faster than v6.15.0 and returns the same answers, bit for bit. [`tests/test_core24_golden.cpp`](tests/test_core24_golden.cpp) holds that promise: it solves 1,276 generated cases and compares hashes of the answers with those of v6.15.0. CI runs it with GCC and Clang on Linux x86-64 and with Clang on macOS arm64.

This relies on `-ffp-contract=off`, which the CMake file sets. Answers can still differ between platforms in the last bits when a hard problem reaches the fallback linear solver, because it calls `std::hypot` and math libraries round that differently.

## Which version was benchmarked

The [30-comparison benchmark](../docs/core24_v612_sota/README.md) was run on v6.12. **v6.14 and v6.15 have not been graded in a sealed run.**

On the 105 benchmark problems at all three tolerances, v6.14 returns the same solutions as v6.12, bit for bit. We checked this on macOS arm64 and Linux x86-64. v6.15 keeps the answers of the v6.14 solver. We have not measured the speed of either under the benchmark protocol.

v6.12 itself is not published. Some of its sparse factorization routines were too close to the LGPL-licensed LDL and CSparse packages in SuiteSparse. v6.14 replaces them with different algorithms so that this directory can be released under MIT or Apache-2.0.

[`SHA256SUMS`](SHA256SUMS) lists the hashes of the 14 source files, and CI checks them.

## Limits

- PIQP is faster on many small problems. In the v6.12 benchmark it was faster on 35 to 46 of the 105 problems, depending on machine and tolerance. On the Maros-Meszaros problems it is [faster on most](../docs/core24_v615/README.md#speed-of-v6151).
- Convex problems only. Slightly indefinite `P` is tolerated up to a relative `1e-5` (`psd_rel_tol`), which absorbs the rounding in published test files.
- Single-threaded, `int32` indices, no warm start.
- Built with GCC and Clang on Linux x86-64 and with Clang on macOS arm64. MSVC is not supported.
- The benchmark was designed, run, and graded by RISCON Labs with AI models. Nobody outside RISCON Labs has reproduced it yet.

Licensed under [MIT](../LICENSE-MIT) or [Apache-2.0](../LICENSE-APACHE), at your option.
