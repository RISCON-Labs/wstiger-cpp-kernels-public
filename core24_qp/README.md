# Core 24 QP v6.14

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

## Which version was benchmarked

The [30-comparison benchmark](../docs/core24_v612_sota/README.md) was run on v6.12. **v6.14 has not been graded.**

On the 105 benchmark problems at all three tolerances, v6.14 returns the same solutions as v6.12, bit for bit. We checked this on macOS arm64 and Linux x86-64. We have not measured its speed under the benchmark protocol.

v6.12 itself is not published. Some of its sparse factorization routines were too close to the LGPL-licensed LDL and CSparse packages in SuiteSparse. v6.14 replaces them with different algorithms so that this directory can be released under MIT or Apache-2.0.

[`SHA256SUMS`](SHA256SUMS) lists the hashes of the 12 source files, and CI checks them.

## Limits

- PIQP is faster on many small problems. In the v6.12 benchmark it was faster on 35 to 46 of the 105 problems, depending on machine and tolerance.
- Convex problems only. Slightly indefinite `P` is tolerated up to a relative `1e-5` (`psd_rel_tol`), which absorbs the rounding in published test files.
- Single-threaded, `int32` indices, no warm start.
- Built with GCC and Clang on Linux x86-64 and with Clang on macOS arm64. MSVC is not supported.
- The benchmark was designed, run, and graded by RISCON Labs with AI models. Nobody outside RISCON Labs has reproduced it yet.

Licensed under [MIT](../LICENSE-MIT) or [Apache-2.0](../LICENSE-APACHE), at your option.
