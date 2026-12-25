# Core 22 AAD Rev 3 comparison

Reverse-mode gradient engine `qc::aad::AD`, layout revision 3, timed against five open-source C++ libraries on problems chosen after the code was sealed. On an Apple M2 Max with Apple Clang it was faster in all 72 comparisons. On an x86-64 server with GCC it was not: 31 of 126 comparisons missed the criterion there. [Rev 4](../../core22_rev4/README.md) fixes the cause.

## Sealed run, Apple M2 Max

Each cell is the time of the library divided by the time of Rev 3, with the lower end of the 95% bootstrap interval in brackets. A pair counts as won only if that lower end is above 1.0. All libraries ran on one thread with the same compiler and flags (Apple Clang 21, `-std=c++20 -O3 -ffp-contract=off -DNDEBUG`), 15 rounds, best of 5 repeats per round. Each library is scored by its fastest valid recording mode.

| Problem | Rev 3, ms | `xad_fast` | `codipack_jlin` | `xad` | `adept` | `codipack_jidx` | `codipack_plin` | `stanmath` | `codipack_pidx` | `cppad` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H2-T-W1-k0` | 1.544 | 1.13 [1.07] | 1.18 [1.11] | 1.61 [1.51] | 1.79 [1.66] | 1.54 [1.46] | 2.34 [2.19] | 2.15 [2.06] | 3.01 [2.72] | 4.13 [3.87] |
| `H2-T-W1-k3` | 1.830 | 1.08 [1.05] | 1.22 [1.17] | 1.50 [1.47] | 1.72 [1.68] | 1.57 [1.53] | 2.39 [2.19] | 2.25 [2.11] | 3.10 [2.82] | 4.94 [4.54] |
| `H2-T-W2-k0` | 2.388 | 1.38 [1.30] | 1.32 [1.22] | 1.66 [1.60] | 2.05 [1.89] | 1.99 [1.83] | 1.57 [1.46] | 2.49 [2.30] | 2.86 [2.64] | 4.13 [3.84] |
| `H2-T-W2-k1` | 2.667 | 1.58 [1.52] | 1.47 [1.35] | 1.80 [1.76] | 2.23 [2.07] | 2.07 [1.94] | 1.79 [1.65] | 2.22 [2.06] | 3.00 [2.76] | 3.76 [3.45] |
| `H2-T-W3-k0` | 0.697 | 1.73 [1.71] | 1.70 [1.67] | 2.35 [2.32] | 2.29 [2.25] | 2.33 [2.28] | 1.85 [1.81] | 2.10 [2.06] | 3.35 [3.29] | 4.62 [4.50] |
| `H2-T-W3-k1` | 0.594 | 1.09 [1.07] | 1.79 [1.75] | 1.84 [1.80] | 2.03 [1.99] | 2.24 [2.20] | 2.00 [1.97] | 3.71 [3.66] | 3.07 [2.99] | 8.18 [8.06] |
| `H2-T-W4-k0` | 0.251 | 1.45 [1.42] | 2.03 [1.94] | 2.01 [1.92] | 2.37 [2.32] | 2.56 [2.47] | 2.57 [2.49] | 3.66 [3.55] | 4.60 [4.45] | 9.23 [8.66] |
| `H2-T-W4-k2` | 0.134 | 1.12 [1.09] | 1.47 [1.40] | 1.49 [1.46] | 2.03 [1.96] | 2.00 [1.90] | 2.88 [2.79] | 3.09 [3.03] | 6.53 [6.29] | 5.69 [5.55] |

72 of 72 pairs meet the criterion. Range 1.08 to 9.23. Lowest interval bound 1.0502 (`H2-T-W1-k3` against `xad_fast`).

The four problem families are path-dependent Asian options (`W1`), correlated baskets (`W2`), ODE systems integrated with RK4 (`W3`), and dense objectives such as a small neural network (`W4`). A Gemini model chose the problem sizes and seeds after the package was sealed, and ran the grading once. The other five gates also passed: gradient accuracy against complex-step and hand-written derivatives, rejection of invalid handles, identical bits at `-O0` and `-O3`, tape memory, and a build without warnings.

## Runs of the sealed engines, including the misses

| Run | Engine | Pairs that meet the criterion | Pairs that do not |
|---|---|---:|---|
| Attempt 1, unseen problems | Rev 2 | 68 of 72 | `H1-T-W3-k2` against `xad_fast` 0.93 [0.91], `H1-T-W1-k1` against `xad_fast` 0.96 [0.91], `H1-T-W4-k2` against `xad_fast` 0.97 [0.96], `H1-T-W1-k1` against `codipack_jlin` 1.01 [0.92] |
| Development problems, 4 | Rev 3 | 36 of 36 | none |
| All 14 problem kinds, first run | Rev 3 | 125 of 126 | `X-W3-k2` against `xad_fast` 1.01 [0.94] |
| All 14 problem kinds, run at lock time | Rev 3 | 124 of 126 | `X-W4-k2` against `xad_fast` 1.04 [0.90], `X-W4-k0` against `xad_fast` 1.30 [0.95] |
| Attempt 2, unseen problems | Rev 3 | 72 of 72 | none |

Attempt 1 failed. Its problems were not used again: Rev 3 was sealed as a new package and graded on new problems. The rows on all 14 problem kinds show that a few margins are close to 1.0 when the machine is busy. Drafts of Rev 3 before the seal passed on 11 to 13 of the 14 kinds. [`package/LOCK.md`](package/LOCK.md) lists those runs.

## x86-64 with GCC

Rev 3 was written and tuned on the M2 Max. We ran it on x86-64 for the first time on 2026-12-25: AMD EPYC 7R13, GCC 13.3, nothing else running, development problems only. This run was not sealed. Bold cells do not meet the criterion.

| Problem | Rev 3, ms | `xad_fast` | `codipack_jlin` | `xad` | `adept` | `codipack_jidx` | `codipack_plin` | `stanmath` | `codipack_pidx` | `cppad` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `X-W1-k0` | 2.168 | 1.08 [1.06] | 1.31 [1.26] | 1.15 [1.13] | 1.28 [1.26] | 1.67 [1.66] | 1.85 [1.81] | 2.71 [2.68] | 3.09 [3.05] | 3.87 [3.59] |
| `X-W1-k1` | 2.164 | 1.08 [1.06] | 1.30 [1.24] | 1.14 [1.13] | 1.29 [1.28] | 1.71 [1.67] | 1.89 [1.87] | 2.73 [2.71] | 3.11 [3.09] | 3.58 [3.57] |
| `X-W1-k2` | 0.724 | 1.60 [1.58] | 1.71 [1.69] | 1.66 [1.64] | 1.89 [1.87] | 2.68 [2.64] | 2.51 [2.49] | 3.54 [3.50] | 4.74 [4.70] | 4.23 [4.20] |
| `X-W1-k3` | 1.088 | 1.07 [1.04] | 1.29 [1.24] | 1.14 [1.13] | 1.30 [1.29] | 1.76 [1.74] | 1.98 [1.97] | 2.75 [2.73] | 3.53 [3.51] | 3.63 [3.62] |
| `X-W2-k0` | 4.367 | **0.59 [0.58]** | **0.61 [0.61]** | **0.65 [0.64]** | **0.68 [0.67]** | **0.91 [0.90]** | **0.98 [0.96]** | 1.36 [1.35] | 1.59 [1.57] | 1.46 [1.44] |
| `X-W2-k1` | 2.580 | **0.65 [0.65]** | **0.71 [0.70]** | **0.72 [0.72]** | **0.73 [0.72]** | 1.01 [1.01] | 1.12 [1.11] | 1.18 [1.17] | 1.80 [1.80] | 1.50 [1.49] |
| `X-W2-k2` | 4.432 | **0.53 [0.52]** | **0.59 [0.57]** | **0.58 [0.57]** | **0.61 [0.61]** | **0.82 [0.81]** | **0.90 [0.90]** | 1.09 [1.09] | 1.39 [1.39] | 1.31 [1.30] |
| `X-W2-k3` | 3.481 | **0.59 [0.58]** | **0.58 [0.58]** | **0.66 [0.65]** | **0.67 [0.66]** | **0.87 [0.87]** | **0.95 [0.93]** | 1.37 [1.36] | 1.67 [1.64] | 1.51 [1.48] |
| `X-W3-k0` | 1.147 | 1.40 [1.39] | 1.64 [1.63] | 1.56 [1.55] | 1.71 [1.70] | 2.23 [2.22] | 2.14 [2.10] | 2.10 [2.09] | 3.33 [3.32] | 4.57 [4.55] |
| `X-W3-k1` | 2.616 | **0.65 [0.65]** | 1.12 [1.11] | **0.81 [0.80]** | **0.92 [0.92]** | 1.39 [1.37] | 1.37 [1.34] | 2.73 [2.71] | 1.87 [1.86] | 4.28 [4.25] |
| `X-W3-k2` | 2.398 | **0.69 [0.65]** | **0.88 [0.83]** | **0.79 [0.74]** | **0.91 [0.86]** | 1.16 [1.09] | 1.18 [1.12] | 2.12 [2.01] | 1.86 [1.75] | 3.70 [3.50] |
| `X-W4-k0` | 1.249 | **0.95 [0.94]** | 1.09 [1.08] | **0.99 [0.98]** | 1.39 [1.36] | 1.91 [1.90] | 1.35 [1.33] | 5.89 [5.85] | 2.55 [2.53] | 4.91 [4.84] |
| `X-W4-k1` | 0.412 | 1.29 [1.27] | 1.40 [1.38] | 1.34 [1.32] | 1.66 [1.63] | 2.70 [2.66] | 2.20 [2.14] | 8.53 [8.39] | 4.55 [4.47] | 6.74 [6.44] |
| `X-W4-k2` | 0.488 | 1.12 [1.11] | 1.39 [1.38] | 1.15 [1.14] | 1.32 [1.31] | 2.11 [2.09] | 2.56 [2.54] | 2.74 [2.72] | 4.49 [4.43] | 3.65 [3.62] |

95 of 126 pairs have an interval above 1.0. Range 0.53 to 8.53.

The gradients were correct, `-O0` and `-O3` gave the same bits, and the handle checks passed. Only the speed fell short, mostly on baskets. GCC kept copies of the expression objects that Clang removes. One control could not work on this machine: the check that fused multiply-add changes the result needs FMA instructions, and the baseline x86-64 build has none.

## Check it yourself

```bash
WS_CXX=clang++ bash docs/core22_rev3_sota/verify_local.sh
```

This verifies the sealed file list, recomputes the tables above from [`grade/`](grade), builds the engine, runs its tests, and checks gradient accuracy. It needs Bash, Python 3, and a C++20 compiler. It downloads nothing and measures no speed.

To repeat the timing, download the five libraries and run all six gates:

```bash
cd docs/core22_rev3_sota/package
bash scripts/setup_third_party.sh       # downloads the five pinned archives and checks their SHA-256
python3 -I scripts/verify_gates.py      # development problems
```

Two results from different operating systems can differ in the last bits, because `exp`, `log`, and `erfc` come from the system math library.

## Contents

| Path | Content |
|---|---|
| [`package/`](package) | The sealed files: engine, harness, problems, scripts, and [`GROUND_TRUTH_SPEC.md`](package/GROUND_TRUTH_SPEC.md) with the rules. 67 of 72 are here. The other five are the library archives. |
| [`grade/`](grade) | Raw results of the runs above, the unseen problem file, and the failed first attempt. |
| [`summarize_grade.py`](summarize_grade.py) | Recomputes the tables on this page. |

## Libraries compared

| Library | Version | License |
|---|---|---|
| CoDiPack | 3.1.3 | GPL-3.0 |
| XAD | 2.3.0 | AGPL-3.0, or commercial |
| CppAD | 20260000.0 | EPL-2.0 or GPL-2.0-or-later |
| Adept 2 | 2.1.3 | Apache-2.0 |
| Stan Math | 5.4.0 | BSD-3-Clause |

None of their code is included here, and we did not modify it. Check their terms before you download them. `xad_fast` is XAD with strong inlining on and thread-local tapes off.

## Limits

- The sealed result covers one machine, one compiler, one thread, and the four problem families above.
- Enzyme and XAD's code generator were not measured.
- The harness, the problem families, and the rules are ours. No outside group has repeated the run.
