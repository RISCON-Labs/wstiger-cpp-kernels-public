# Core 24 QP v6.15 on the Maros-Meszaros problems

All 138 Maros-Meszaros problems at four absolute tolerances, solved on the same machine with v6.14 and v6.15.

| Tolerance (primal, dual, and gap) | v6.14 solved | v6.15 solved | Wrong claims |
|---|---:|---:|---:|
| 1.0 (qpbenchmark default) | 138 | 138 | 0 |
| 1e-3 | 137 | 137 | 0 |
| 1e-6 | 133 | **134** | 0 |
| 1e-9 | 106 | **122** | 0 |

v6.15 solves 17 more cases and loses none. The other 514 solved cases have the same solution, bit for bit.

Per-problem numbers are in [`mm138_results.csv`](mm138_results.csv).

## Compared with PIQP 0.8.2

Problems solved, same server, same day, same checker. Each PIQP number is the better of its two builds for this CPU (AVX2 and baseline).

| Tolerance | v6.15 | PIQP | v6.15, relative gap | PIQP, relative gap |
|---|---:|---:|---:|---:|
| 1.0 (each solver's own defaults) | 138 | 133 | 138 | 138 |
| 1e-3 | 137 | 135 | 137 | 136 |
| 1e-6 | 134 | 129 | 134 | 131 |
| 1e-9 | 122 | 105 | 122 | 114 |

- The first pair uses the rule below: the gap itself must be under the tolerance. The second pair keeps the residual limits but accepts a gap under 0.1% of the objective (`gap / max(1, |objective|) < 1e-3`), because an absolute gap is a hard test when the objective is large.
- For the last three rows PIQP was given the same absolute limits, with its relative limits set to 0 and its gap check on.
- PIQP solves one problem at `1e-9` that v6.15 does not: QSIERRA.
- **This counts solved problems, not speed.** PIQP is faster on most of these problems. See the next section.

Per-problem numbers are in [`piqp_results.csv`](piqp_results.csv).

## Speed of v6.15.1

v6.15.1 changes only how the arithmetic is scheduled. All 552 cases above give the same answer as v6.15.0, bit for bit.

Times were measured on the same server with no other jobs, four processes at a time on separate cores, alternating the three solvers, on the problems v6.15 solves in under 0.4 seconds.

| Tolerance | Problems | Solver time, v6.15.0 / v6.15.1 | Time against PIQP, v6.15.0 | Time against PIQP, v6.15.1 | Faster than PIQP on |
|---|---:|---:|---:|---:|---:|
| 1.0 (each solver's own defaults) | 128 | 1.04 | 1.32 | **1.23** | 40 of 128 |
| 1e-6 | 125 | 1.06 | 1.36 | **1.33** | 30 of 123 |

- All ratios are medians. Below 1.0 in the PIQP columns would mean v6.15 is faster, so **PIQP is still faster on most of these problems.**
- The gain is uneven. The LISWET problems, POWELL20, QSIERRA, and STADAT2 run 10% to 24% faster. About a dozen problems with only a few variables run up to 12% slower, which is 1 to 6 microseconds. At 1.0, HUESTIS and HUES-MOD also ran about 10% slower.
- Times include the Python wrappers. At `1e-6` the v6.15 wrapper also checks every answer with the public formula, about 0.1 ms per call. PIQP's does not.

Per-problem times are in [`speed_v6151.csv`](speed_v6151.csv).

## How a problem counts as solved

The solver must claim a solution within 300 seconds, and both of these checks must agree:

1. **Exact.** The primal residual, dual residual, and duality gap are recomputed from the problem data with error-free products and correctly rounded sums (`TwoProduct` and `math.fsum`).
2. **Public formula.** The same three numbers from `qpsolvers.Solution` in ordinary double precision.

A wrong claim is a claimed solution that fails either check. The checker shares no code with the solver.

## What changed

Of the problems v6.14 missed at `1e-9`, most were not failed solves. The residuals were already below `1e-9`, and only the gap was above it. With an objective of `1e7`, neighbouring double-precision numbers are `1.9e-9` apart, so a rounded solution meets the gap tolerance only by luck. v6.15 moves single coordinates by a few units in the last place, with exact bookkeeping, until the point meets all three tolerances. See [`core24_finish.cpp`](../../core24_qp/src/core24_finish.cpp).

## Limits

- **This is a development result, not a sealed test.** We used these 138 problems while developing the solver.
- v6.15 runs the public formula on its own answer and reports "not solved" if it fails. PIQP does not, so "0 wrong claims" is partly a design choice, not only accuracy.
- The public formula rounds, and at `1e-9` its own error can exceed the tolerance. v6.15 therefore generates up to 256 points that are valid in exact arithmetic and returns the first one that the public formula also accepts. If none is accepted, the problem counts as not solved.
- Of the 16 problems still missed at `1e-9`, several already have a point that is valid in exact arithmetic but fails the public formula. Others, such as BOYD1, BOYD2, CVXQP1_L, and CVXQP3_L, are not converged.
- On failed solves the new stage adds time: up to 33 seconds on BOYD1.
- The timings in `mm138_results.csv` and `piqp_results.csv` come from a machine that was running other jobs. Use `speed_v6151.csv` to compare speed.

## Setup

AMD EPYC 7R13, 8 vCPU, Ubuntu 24.04, GCC 13.3 with `-O3 -ffp-contract=off`, Python 3.13, numpy 2.5.5, scipy 1.18.1, qpsolvers 4.14.0, PIQP 0.8.2, one thread per solve, 2026-12-25. Problems: [`maros_meszaros_qpbenchmark`](https://github.com/qpsolvers/maros_meszaros_qpbenchmark).
