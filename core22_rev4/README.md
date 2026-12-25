# Core 22 AAD Rev 4

A drop-in replacement for `qc/aad.hpp` that makes reverse-mode gradients up to twice as fast with GCC on x86-64. The gradients are the same bits as in Rev 3. The current version is 4.1.

| AMD EPYC 7R13, GCC 13.3 | Rev 3 | Rev 4.1 |
|---|---:|---:|
| Pairs faster than the other library, 14 problems x 9 configurations | 95 of 126 | 126 of 126 |
| Correlated basket, `X-W2-k2` | 4.43 ms | 1.97 ms |

## What changed

Rev 3 was tuned on an Apple M2 Max. We first ran it on x86-64 on 2026-12-25, and [it was slower than XAD, CoDiPack, and Adept on baskets](../docs/core22_rev3_sota/README.md#x86-64-with-gcc).

An expression such as `S * exp(r - v * v)` builds small nested objects that hold their operands. Each variable took 40 bytes, and every nested level copied everything below it. Clang removes these copies. GCC kept them. A profile showed about 30% of the time in block copies and in loads waiting for the stores just before them.

Rev 4.0 made two changes:

- An expression keeps 24 bytes per variable: value, identity, and node index. The recorder never read the other two fields.
- The objects copy one field at a time, which GCC can remove.

Rev 4.1 executes fewer instructions per statement. It targets Asian options, where the margin over XAD was thinnest:

- After `mark()`, the check that an operand is still valid stops at the first range that matches. Rev 4.0 always tested both ranges.
- GCC no longer compiles three of the recorder's helper functions for size.
- New adjoints are cleared with `memset`, and the reverse sweep uses unsigned indices.

Both versions accept and reject the same handles as Rev 3, and write the same tape.

## Speed on x86-64

### AMD

AMD EPYC 7R13, GCC 13.3, `-std=c++20 -O3 -ffp-contract=off -DNDEBUG`, one thread, 2026-12-25. The server is shared, so [`quiet.py`](bench/quiet.py) waited until it was idle and then checked every 2 seconds that no other work interfered. Each cell is the time of the other version or library divided by the time of Rev 4.1. The lower end of the 95% bootstrap interval is in brackets, and a pair counts only if that end is above 1.0. The harness, problems, and rules are those of the [Rev 3 comparison](../docs/core22_rev3_sota/README.md). The Rev 4.0 times come from another server of the same type, earlier the same day.

| Problem | Rev 4.1, ms | Rev 4.0 | Rev 3 | `xad_fast` | `codipack_jlin` | `xad` | `adept` | `codipack_jidx` | `codipack_plin` | `stanmath` | `codipack_pidx` | `cppad` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `X-W1-k0` | 2.054 | 1.05 | 1.06 | 1.15 [1.12] | 1.34 [1.32] | 1.25 [1.23] | 1.36 [1.36] | 1.78 [1.76] | 1.94 [1.92] | 2.90 [2.88] | 3.27 [3.24] | 3.78 [3.77] |
| `X-W1-k1` | 2.048 | 1.06 | 1.05 | 1.17 [1.16] | 1.35 [1.31] | 1.22 [1.21] | 1.36 [1.35] | 1.76 [1.75] | 1.96 [1.92] | 2.90 [2.88] | 3.29 [3.27] | 3.80 [3.78] |
| `X-W1-k2` | 0.715 | 1.03 | 1.02 | 1.59 [1.56] | 1.74 [1.71] | 1.72 [1.68] | 1.91 [1.90] | 2.68 [2.67] | 2.55 [2.52] | 3.57 [3.55] | 4.91 [4.85] | 4.27 [4.25] |
| `X-W1-k3` | 1.026 | 1.06 | 1.05 | 1.10 [1.09] | 1.47 [1.30] | 1.20 [1.19] | 1.37 [1.37] | 1.87 [1.85] | 2.10 [2.08] | 2.93 [2.89] | 4.03 [3.80] | 3.95 [3.84] |
| `X-W2-k0` | 2.014 | 1.07 | 2.17 | 1.29 [1.27] | 1.33 [1.33] | 1.40 [1.40] | 1.46 [1.45] | 1.95 [1.93] | 2.07 [2.05] | 2.98 [2.95] | 3.42 [3.39] | 3.19 [3.17] |
| `X-W2-k1` | 1.250 | 1.05 | 2.07 | 1.34 [1.33] | 1.47 [1.45] | 1.49 [1.47] | 1.51 [1.49] | 2.10 [2.08] | 2.24 [2.23] | 2.40 [2.38] | 3.84 [3.77] | 3.10 [3.06] |
| `X-W2-k2` | 1.969 | 1.07 | 2.28 | 1.19 [1.17] | 1.30 [1.29] | 1.29 [1.28] | 1.37 [1.35] | 1.84 [1.82] | 1.99 [1.96] | 2.48 [2.44] | 3.15 [3.10] | 3.04 [2.93] |
| `X-W2-k3` | 1.577 | 1.07 | 2.21 | 1.30 [1.29] | 1.41 [1.29] | 1.45 [1.44] | 1.48 [1.47] | 1.94 [1.92] | 2.05 [2.04] | 3.06 [3.04] | 3.69 [3.65] | 3.27 [3.25] |
| `X-W3-k0` | 1.077 | 1.07 | 1.05 | 1.48 [1.45] | 1.73 [1.71] | 1.65 [1.63] | 1.81 [1.78] | 2.38 [2.33] | 2.22 [2.19] | 2.23 [2.20] | 3.56 [3.50] | 4.84 [4.77] |
| `X-W3-k1` | 1.456 | 1.05 | 1.79 | 1.18 [1.18] | 2.01 [2.01] | 1.46 [1.45] | 1.67 [1.66] | 2.52 [2.46] | 2.43 [2.41] | 4.92 [4.89] | 3.43 [3.38] | 7.70 [7.67] |
| `X-W3-k2` | 1.551 | 1.03 | 1.57 | 1.09 [1.09] | 1.39 [1.38] | 1.24 [1.23] | 1.44 [1.43] | 1.83 [1.82] | 1.85 [1.84] | 3.33 [3.32] | 3.00 [2.93] | 5.83 [5.82] |
| `X-W4-k0` | 1.067 | 0.97 | 1.16 | 1.16 [1.10] | 1.26 [1.25] | 1.20 [1.20] | 1.57 [1.56] | 2.24 [2.22] | 1.57 [1.56] | 6.88 [6.83] | 2.99 [2.95] | 5.73 [5.65] |
| `X-W4-k1` | 0.423 | 0.95 | 0.96 | 1.24 [1.22] | 1.34 [1.33] | 1.26 [1.25] | 1.61 [1.60] | 2.60 [2.58] | 2.15 [2.14] | 8.73 [8.21] | 4.75 [4.63] | 6.33 [6.24] |
| `X-W4-k2` | 0.466 | 1.04 | 1.05 | 1.18 [1.17] | 1.44 [1.44] | 1.25 [1.18] | 1.39 [1.39] | 2.23 [2.21] | 2.69 [2.67] | 2.95 [2.93] | 4.86 [4.76] | 3.84 [3.81] |

126 of 126 pairs meet the criterion. The closest is 1.09 [1.09], `X-W3-k2` against `xad_fast`.

These 14 problems were known while we wrote Rev 4. To check that the gain is not specific to them, we draw new sets of 8 problems from a fixed seed, with random sizes and parameters, and run them once ([`rehearsal.py`](bench/rehearsal.py)). Rev 4.0 passed 5 of 6 sets, with 431 of 432 pairs. The missed pair was an Asian option that ended level with `xad_fast`. We used those problems to develop Rev 4.1, and drew six new sets for it:

| Practice set | Pairs that meet the criterion | Closest pair |
|---|---:|---|
| 1 | 72 of 72 | `T-W3-k2` against `xad_fast` 1.10 [1.09] |
| 2 | 72 of 72 | `T-W1-k0` against `xad_fast` 1.04 [1.03] |
| 3 | 72 of 72 | `T-W4-k0` against `xad_fast` 1.09 [1.08] |
| 4 | 72 of 72 | `T-W3-k2` against `xad_fast` 1.09 [1.08] |
| 5 | 72 of 72 | `T-W3-k2` against `xad_fast` 1.07 [1.06] |
| 6 | 72 of 72 | `T-W2-k1` against `xad_fast` 1.08 [1.06] |

6 of 6 sets passed, with 432 of 432 pairs.

### Intel

We also timed the 14 problems on an Intel Xeon Platinum 8488C with the same compiler and flags. 123 of 126 pairs meet the criterion there. The others are `X-W4-k1` against `codipack_jlin` 0.92 [0.88], `X-W4-k0` against `codipack_jlin` 1.00 [0.97], and `X-W2-k2` against `codipack_jlin` 1.02 [0.99]. CoDiPack is faster than Rev 4.1 there on the softmax regression `X-W4-k1` and about level on the other two. Rev 3 was slower on all 14 problems ([data](bench/results/x86_xeon8488c_gcc13_rev4.1)).

### Apple M2 Max

With Apple Clang, Rev 4.1 and Rev 3 take about the same time. Over 95 alternating rounds the median ratio of Rev 3 to Rev 4.1 was between 0.99 and 1.10, on a machine that was busy with other work ([data](bench/results/rev3_vs_rev4.1_m2max.txt)).

## Use it

Put the Rev 4 directory first in the include path. `qc/mc_asian.hpp` still comes from `core22_aad`.

```bash
c++ -std=c++20 -O3 -ffp-contract=off -Icore22_rev4/include -Icore22_aad/include your_file.cpp
```

## Test it

```bash
cmake -S core22_rev4 -B build-rev4 && cmake --build build-rev4 && ctest --test-dir build-rev4 --output-on-failure
```

The tests cover the Rev 3 suite, the repository's negative controls, and new cases for expression objects: reassigned variables, copied and assigned expressions, and operands that became invalid before or after `mark()`. They also compare gradient bits between `-O0` and `-O3`, and between Rev 3 and Rev 4. CI repeats them with GCC, Clang, and Apple Clang, and adds the address, undefined-behavior, and thread sanitizers.

To repeat the timing, build a tree with both revisions and run the six gates:

```bash
python3 -I core22_rev4/bench/make_tree.py /tmp/rev4-tree && cd /tmp/rev4-tree
bash scripts/setup_third_party.sh       # downloads the five pinned libraries
WS_CXX=g++ python3 -I scripts/verify_gates.py --allow-unfrozen --suite bench_sota/suites/dev_ext.json
```

[`bench/results/`](bench/results) holds the raw files, and [`bench/summarize.py`](bench/summarize.py) recomputes the tables on this page.

## Limits

- Rev 4 has not been graded in a sealed run. The Rev 3 result does not carry over to it.
- Speed on x86-64 was measured with one compiler, GCC 13.3, on one AMD and one Intel processor type. Not every pair passes on Intel. Clang on x86-64 was tested for correctness only.
- The new problem sets were drawn by the author of the engine, so they are practice and not a grading run.
- On AMD, Rev 4.1 is slower than Rev 4.0 on two dense objectives: by 3% on `X-W4-k0` and 5% on `X-W4-k1`. On `X-W4-k1` it is also 4% slower than Rev 3.
- The closest practice pair on AMD is `T-W1-k0` against `xad_fast`, 1.04 [1.03]. Results this close to 1.0 can change on a busy machine.
- Enzyme and XAD's code generator were not measured.
