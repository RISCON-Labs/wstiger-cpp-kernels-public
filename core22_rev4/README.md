# Core 22 AAD Rev 4

A drop-in replacement for `qc/aad.hpp` that makes reverse-mode gradients up to twice as fast with GCC on x86-64. The gradients are the same bits as in Rev 3.

| AMD EPYC 7R13, GCC 13.3 | Rev 3 | Rev 4 |
|---|---:|---:|
| Pairs faster than the other library, 14 problems x 9 configurations | 95 of 126 | 126 of 126 |
| Correlated basket, `X-W2-k2` | 4.43 ms | 2.07 ms |

## What changed

Rev 3 was tuned on an Apple M2 Max. We first ran it on x86-64 on 2026-12-25, and [it was slower than XAD, CoDiPack, and Adept on baskets](../docs/core22_rev3_sota/README.md#x86-64-with-gcc).

An expression such as `S * exp(r - v * v)` builds small nested objects that hold their operands. Each variable took 40 bytes, and every nested level copied everything below it. Clang removes these copies. GCC kept them. A profile showed about 30% of the time in block copies and in loads waiting for the stores just before them.

Rev 4 makes two changes:

- An expression keeps 24 bytes per variable: value, identity, and node index. The recorder never read the other two fields.
- The objects copy one field at a time, which GCC can remove.

The tape, the recorder, the handle checks, and the reverse sweep are untouched.

## Speed on x86-64

AMD EPYC 7R13, GCC 13.3, `-std=c++20 -O3 -ffp-contract=off -DNDEBUG`, one thread, nothing else running, 2026-12-25. Each cell is the time of the other library divided by the time of Rev 4. The lower end of the 95% bootstrap interval is in brackets, and a pair counts only if that end is above 1.0. The harness, problems, and rules are those of the [Rev 3 comparison](../docs/core22_rev3_sota/README.md).

| Problem | Rev 4, ms | Rev 3 | `xad_fast` | `codipack_jlin` | `xad` | `adept` | `codipack_jidx` | `codipack_plin` | `stanmath` | `codipack_pidx` | `cppad` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `X-W1-k0` | 2.163 | 1.00 | 1.11 [1.09] | 1.33 [1.26] | 1.17 [1.15] | 1.29 [1.29] | 1.72 [1.70] | 1.85 [1.83] | 2.75 [2.71] | 3.13 [3.10] | 3.62 [3.60] |
| `X-W1-k1` | 2.164 | 1.00 | 1.07 [1.05] | 1.27 [1.25] | 1.15 [1.14] | 1.29 [1.28] | 1.69 [1.66] | 1.85 [1.82] | 2.74 [2.73] | 3.14 [3.10] | 3.60 [3.57] |
| `X-W1-k2` | 0.734 | 1.00 | 1.58 [1.54] | 1.72 [1.66] | 1.64 [1.61] | 1.87 [1.85] | 2.66 [2.61] | 2.51 [2.47] | 3.50 [3.46] | 4.75 [4.64] | 4.19 [4.15] |
| `X-W1-k3` | 1.085 | 1.01 | 1.05 [1.03] | 1.24 [1.22] | 1.14 [1.12] | 1.29 [1.28] | 1.77 [1.74] | 1.98 [1.97] | 2.75 [2.72] | 3.51 [3.50] | 3.65 [3.62] |
| `X-W2-k0` | 2.160 | 2.04 | 1.20 [1.19] | 1.24 [1.23] | 1.31 [1.30] | 1.36 [1.35] | 1.81 [1.80] | 1.95 [1.93] | 2.74 [2.72] | 3.24 [3.18] | 2.94 [2.89] |
| `X-W2-k1` | 1.310 | 1.99 | 1.28 [1.27] | 1.39 [1.38] | 1.42 [1.41] | 1.44 [1.43] | 2.00 [1.98] | 2.20 [2.19] | 2.30 [2.28] | 3.57 [3.56] | 2.95 [2.93] |
| `X-W2-k2` | 2.103 | 2.11 | 1.12 [1.11] | 1.21 [1.20] | 1.22 [1.21] | 1.29 [1.27] | 1.71 [1.70] | 1.88 [1.86] | 2.30 [2.29] | 2.94 [2.91] | 2.91 [2.77] |
| `X-W2-k3` | 1.689 | 2.07 | 1.21 [1.20] | 1.23 [1.19] | 1.34 [1.33] | 1.38 [1.37] | 1.80 [1.79] | 1.98 [1.93] | 2.84 [2.83] | 3.49 [3.41] | 3.05 [3.03] |
| `X-W3-k0` | 1.154 | 1.00 | 1.39 [1.38] | 1.64 [1.63] | 1.56 [1.54] | 1.71 [1.70] | 2.23 [2.22] | 2.11 [2.09] | 2.11 [2.09] | 3.40 [3.32] | 4.59 [4.55] |
| `X-W3-k1` | 1.536 | 1.73 | 1.10 [1.07] | 1.89 [1.84] | 1.37 [1.33] | 1.58 [1.57] | 2.41 [2.29] | 2.34 [2.25] | 4.63 [4.50] | 3.17 [3.11] | 7.27 [7.07] |
| `X-W3-k2` | 1.600 | 1.49 | 1.05 [1.05] | 1.34 [1.33] | 1.20 [1.19] | 1.40 [1.39] | 1.77 [1.75] | 1.82 [1.81] | 3.22 [3.20] | 2.82 [2.78] | 5.64 [5.60] |
| `X-W4-k0` | 1.037 | 1.20 | 1.15 [1.14] | 1.30 [1.29] | 1.19 [1.18] | 1.61 [1.60] | 2.31 [2.29] | 1.64 [1.62] | 7.07 [7.02] | 3.05 [3.01] | 5.90 [5.85] |
| `X-W4-k1` | 0.403 | 1.00 | 1.29 [1.27] | 1.40 [1.39] | 1.32 [1.30] | 1.74 [1.66] | 2.72 [2.68] | 2.24 [2.20] | 8.56 [8.45] | 4.63 [4.54] | 6.72 [6.52] |
| `X-W4-k2` | 0.484 | 1.01 | 1.13 [1.12] | 1.39 [1.39] | 1.14 [1.13] | 1.35 [1.34] | 2.16 [2.11] | 2.59 [2.56] | 2.78 [2.75] | 4.51 [4.48] | 3.69 [3.66] |

126 of 126 pairs meet the criterion. The closest is 1.05 [1.03], `X-W1-k3` against `xad_fast`.

These 14 problems were known while we wrote Rev 4. To check that the gain is not specific to them, we drew six new sets of 8 problems from a fixed seed, with random sizes and parameters, and ran them once ([`rehearsal.py`](bench/rehearsal.py)):

| Practice set | Pairs that meet the criterion | Closest pair |
|---|---:|---|
| 1 | 72 of 72 | `T-W1-k3` against `xad_fast` 1.11 [1.09] |
| 2 | 72 of 72 | `T-W2-k3` against `codipack_jlin` 1.05 [1.03] |
| 3 | 71 of 72 | `T-W1-k1` against `xad_fast` 1.01 [0.99] |
| 4 | 72 of 72 | `T-W4-k0` against `xad_fast` 1.09 [1.08] |
| 5 | 72 of 72 | `T-W3-k2` against `xad_fast` 1.06 [1.06] |
| 6 | 72 of 72 | `T-W3-k2` against `xad_fast` 1.07 [1.06] |

5 of 6 sets passed, with 431 of 432 pairs.

On an Apple M2 Max with Apple Clang, both revisions take the same time. Over 42 alternating rounds the median ratio was between 0.996 and 1.010 on every problem, on a machine that was busy with other work ([data](bench/results/rev3_vs_rev4_m2max.txt)).

## Use it

Put the Rev 4 directory first in the include path. `qc/mc_asian.hpp` still comes from `core22_aad`.

```bash
c++ -std=c++20 -O3 -ffp-contract=off -Icore22_rev4/include -Icore22_aad/include your_file.cpp
```

## Test it

```bash
cmake -S core22_rev4 -B build-rev4 && cmake --build build-rev4 && ctest --test-dir build-rev4 --output-on-failure
```

The tests cover the Rev 3 suite, the repository's negative controls, and new cases for expression objects: reassigned variables, copied and assigned expressions, and operands that became invalid. They also compare gradient bits between `-O0` and `-O3`, and between Rev 3 and Rev 4. CI repeats them with GCC, Clang, and Apple Clang, and adds the address, undefined-behavior, and thread sanitizers.

To repeat the timing, build a tree with both revisions and run the six gates:

```bash
python3 -I core22_rev4/bench/make_tree.py /tmp/rev4-tree && cd /tmp/rev4-tree
bash scripts/setup_third_party.sh       # downloads the five pinned libraries
WS_CXX=g++ python3 -I scripts/verify_gates.py --allow-unfrozen --suite bench_sota/suites/dev_ext.json
```

[`bench/results/`](bench/results) holds the raw files, and [`bench/summarize.py`](bench/summarize.py) recomputes the tables on this page.

## Limits

- Rev 4 has not been graded in a sealed run. The Rev 3 result does not carry over to it.
- Speed was measured on one x86-64 server and one compiler. Clang on x86-64 was tested for correctness only.
- The new problem sets were drawn by the author of the engine, so they are practice and not a grading run.
- The margin over XAD is thin on Asian options with GCC, where most of the time goes into `exp`. One practice problem ended level.
- Enzyme and XAD's code generator were not measured.
