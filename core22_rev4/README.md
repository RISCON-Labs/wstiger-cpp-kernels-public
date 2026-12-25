# Core 22 AAD Rev 4

A replacement for `qc/aad.hpp` that makes reverse-mode gradients up to 2.6 times as fast as Rev 3 with GCC on x86-64. The gradients are the same bits as in Rev 3. The current version is 4.2.

| GCC 13.3 | Rev 3 | Rev 4.1 | Rev 4.2 |
|---|---:|---:|---:|
| Pairs faster than the other library on an AMD EPYC 7R13, 14 problems x 9 configurations | 95 of 126 | 126 of 126 | 126 of 126 |
| The same on an Intel Xeon 8488C | not counted | 123 of 126 | 126 of 126 |
| Speed relative to CoDiPack on Intel, correlated basket `X-W2-k2` | 0.44 | 1.02 | 1.15 |
| The same for softmax regression, `X-W4-k1` | 0.90 | 0.92 | 1.04 |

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

Rev 4.2 targets the three problems on which CoDiPack was level or faster on the Intel server:

- The variable itself, `AD`, shrinks from 40 to 24 bytes. An identity is unique in the process and never reused, so it already tells which tape a variable belongs to. The owner address and the tape number repeated that.
- `AD` is copied one field at a time, like the expression objects.
- A statement that mixes active and passive variables no longer rechecks storage that is known to suffice. In `X-W2-k2` the first Cholesky factor is a constant, so one statement per time step took that path.

All versions accept and reject the same variables as Rev 3, and write the same tape.

## Speed on x86-64

GCC 13.3, `-std=c++20 -O3 -ffp-contract=off -DNDEBUG`, one thread, 2026-12-25. The servers are shared, so [`quiet.py`](bench/quiet.py) waited until they were idle and then checked every 2 seconds that no other work interfered. Each cell is the time of the other version or library divided by the time of Rev 4.2. The lower end of the 95% bootstrap interval is in brackets, and a pair counts only if that end is above 1.0. The harness, problems, and rules are those of the [Rev 3 comparison](../docs/core22_rev3_sota/README.md). Rev 4.1 was timed in an earlier session the same day, and the Intel server ran everything about 9% faster then. The Rev 4.1 column therefore compares the two versions through Rev 3, which was timed in both sessions.

### AMD EPYC 7R13

| Problem | Rev 4.2, ms | Rev 4.1 | Rev 3 | `xad_fast` | `codipack_jlin` | `xad` | `adept` | `codipack_jidx` | `codipack_plin` | `stanmath` | `codipack_pidx` | `cppad` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `X-W1-k0` | 2.043 | 1.01 | 1.06 | 1.15 [1.12] | 1.35 [1.33] | 1.24 [1.23] | 1.36 [1.36] | 1.84 [1.79] | 1.95 [1.93] | 3.05 [3.03] | 3.33 [3.31] | 3.81 [3.79] |
| `X-W1-k1` | 2.042 | 1.00 | 1.06 | 1.20 [1.14] | 1.34 [1.32] | 1.24 [1.22] | 1.36 [1.36] | 1.79 [1.76] | 1.94 [1.92] | 3.07 [3.05] | 3.33 [3.30] | 3.81 [3.80] |
| `X-W1-k2` | 0.706 | 1.01 | 1.03 | 1.62 [1.59] | 1.76 [1.74] | 1.71 [1.67] | 1.93 [1.92] | 2.73 [2.71] | 2.58 [2.56] | 3.61 [3.58] | 5.05 [5.02] | 4.33 [4.31] |
| `X-W1-k3` | 1.021 | 1.03 | 1.09 | 1.13 [1.11] | 1.33 [1.31] | 1.23 [1.20] | 1.37 [1.37] | 1.88 [1.86] | 2.09 [2.08] | 3.12 [3.06] | 3.87 [3.86] | 4.11 [3.88] |
| `X-W2-k0` | 1.981 | 1.02 | 2.21 | 1.31 [1.30] | 1.35 [1.33] | 1.43 [1.41] | 1.49 [1.47] | 1.96 [1.94] | 2.11 [2.09] | 3.02 [2.98] | 3.52 [3.48] | 3.23 [3.19] |
| `X-W2-k1` | 1.218 | 1.02 | 2.12 | 1.39 [1.37] | 1.59 [1.47] | 1.53 [1.51] | 1.59 [1.54] | 2.15 [2.13] | 2.33 [2.31] | 2.46 [2.44] | 3.90 [3.87] | 3.17 [3.13] |
| `X-W2-k2` | 1.900 | 1.04 | 2.37 | 1.23 [1.21] | 1.35 [1.33] | 1.35 [1.33] | 1.44 [1.43] | 1.90 [1.88] | 2.05 [2.03] | 2.57 [2.53] | 3.28 [3.26] | 3.13 [3.10] |
| `X-W2-k3` | 1.544 | 1.01 | 2.24 | 1.33 [1.32] | 1.31 [1.29] | 1.49 [1.47] | 1.52 [1.50] | 1.98 [1.96] | 2.10 [2.09] | 3.14 [3.11] | 3.77 [3.74] | 3.34 [3.32] |
| `X-W3-k0` | 1.108 | 0.99 | 1.05 | 1.45 [1.43] | 1.72 [1.70] | 1.63 [1.60] | 1.79 [1.76] | 2.33 [2.30] | 2.19 [2.15] | 2.20 [2.17] | 3.59 [3.54] | 4.77 [4.71] |
| `X-W3-k1` | 1.424 | 1.02 | 1.82 | 1.18 [1.16] | 2.04 [2.00] | 1.48 [1.44] | 1.69 [1.65] | 2.49 [2.44] | 2.45 [2.38] | 5.01 [4.90] | 3.46 [3.38] | 7.77 [7.57] |
| `X-W3-k2` | 1.514 | 1.00 | 1.57 | 1.12 [1.12] | 1.42 [1.42] | 1.26 [1.25] | 1.48 [1.47] | 1.86 [1.85] | 1.89 [1.88] | 3.56 [3.54] | 3.04 [3.02] | 5.95 [5.93] |
| `X-W4-k0` | 0.986 | 1.09 | 1.27 | 1.21 [1.19] | 1.38 [1.37] | 1.26 [1.25] | 1.70 [1.69] | 2.43 [2.42] | 1.69 [1.67] | 7.53 [7.47] | 3.34 [3.30] | 6.25 [6.20] |
| `X-W4-k1` | 0.399 | 1.07 | 1.02 | 1.35 [1.34] | 1.43 [1.42] | 1.36 [1.34] | 1.73 [1.72] | 2.77 [2.75] | 2.29 [2.26] | 8.74 [8.71] | 5.11 [5.03] | 6.82 [6.78] |
| `X-W4-k2` | 0.466 | 1.00 | 1.05 | 1.17 [1.16] | 1.45 [1.44] | 1.19 [1.17] | 1.38 [1.37] | 2.21 [2.18] | 2.70 [2.67] | 3.02 [2.98] | 5.00 [4.95] | 3.84 [3.80] |

126 of 126 pairs meet the criterion. The closest is 1.12 [1.12], `X-W3-k2` against `xad_fast`.

### Intel Xeon Platinum 8488C

| Problem | Rev 4.2, ms | Rev 4.1 | Rev 3 | `xad_fast` | `codipack_jlin` | `xad` | `adept` | `codipack_jidx` | `codipack_plin` | `stanmath` | `codipack_pidx` | `cppad` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `X-W1-k0` | 1.897 | 0.98 | 1.06 | 1.38 [1.35] | 1.16 [1.15] | 1.37 [1.34] | 1.24 [1.23] | 1.56 [1.53] | 1.98 [1.96] | 2.67 [2.65] | 3.87 [3.78] | 3.60 [3.54] |
| `X-W1-k1` | 1.852 | 0.99 | 1.08 | 1.40 [1.39] | 1.18 [1.16] | 1.39 [1.36] | 1.25 [1.23] | 1.56 [1.53] | 2.05 [2.01] | 2.70 [2.68] | 3.86 [3.80] | 3.68 [3.62] |
| `X-W1-k2` | 0.688 | 1.01 | 1.18 | 1.50 [1.45] | 1.31 [1.28] | 1.34 [1.29] | 1.68 [1.66] | 1.97 [1.91] | 2.71 [2.68] | 2.74 [2.71] | 6.21 [6.10] | 3.71 [3.67] |
| `X-W1-k3` | 0.955 | 0.99 | 1.04 | 1.24 [1.21] | 1.18 [1.13] | 1.28 [1.26] | 1.22 [1.19] | 1.66 [1.62] | 2.27 [2.21] | 2.57 [2.51] | 4.83 [4.73] | 3.55 [3.48] |
| `X-W2-k0` | 1.693 | 1.09 | 2.53 | 1.71 [1.69] | 1.20 [1.16] | 1.93 [1.91] | 1.48 [1.46] | 1.75 [1.72] | 2.24 [2.18] | 2.78 [2.74] | 4.21 [4.03] | 3.08 [3.05] |
| `X-W2-k1` | 1.059 | 1.10 | 2.48 | 2.12 [2.08] | 1.25 [1.23] | 2.35 [2.31] | 1.52 [1.49] | 1.87 [1.84] | 2.34 [2.29] | 2.48 [2.45] | 4.64 [4.53] | 3.02 [2.99] |
| `X-W2-k2` | 1.634 | 1.11 | 2.59 | 1.98 [1.96] | 1.15 [1.13] | 2.08 [2.04] | 1.41 [1.39] | 1.64 [1.61] | 2.06 [1.96] | 2.34 [2.31] | 4.01 [3.91] | 2.85 [2.81] |
| `X-W2-k3` | 1.316 | 1.08 | 2.58 | 1.46 [1.44] | 1.13 [1.10] | 1.66 [1.63] | 1.53 [1.51] | 1.77 [1.75] | 2.28 [2.25] | 2.93 [2.90] | 4.62 [4.51] | 3.20 [3.16] |
| `X-W3-k0` | 1.078 | 1.04 | 1.17 | 2.33 [2.30] | 1.34 [1.32] | 2.40 [2.38] | 1.70 [1.68] | 1.90 [1.88] | 2.05 [1.93] | 2.07 [2.04] | 3.98 [3.88] | 2.98 [2.95] |
| `X-W3-k1` | 1.499 | 1.07 | 1.78 | 1.75 [1.73] | 1.50 [1.48] | 1.99 [1.97] | 1.49 [1.48] | 1.81 [1.79] | 2.34 [2.32] | 4.19 [4.14] | 3.87 [3.68] | 4.72 [4.67] |
| `X-W3-k2` | 1.652 | 1.05 | 1.49 | 1.66 [1.65] | 1.14 [1.13] | 1.71 [1.70] | 1.29 [1.28] | 1.49 [1.47] | 1.75 [1.73] | 3.17 [3.15] | 3.08 [3.02] | 3.70 [3.68] |
| `X-W4-k0` | 1.006 | 1.15 | 1.30 | 1.63 [1.61] | 1.13 [1.11] | 1.63 [1.62] | 1.57 [1.55] | 2.15 [2.14] | 1.72 [1.71] | 4.48 [4.44] | 4.07 [3.97] | 4.90 [4.84] |
| `X-W4-k1` | 0.407 | 1.11 | 1.16 | 1.62 [1.54] | 1.04 [1.01] | 1.58 [1.54] | 1.51 [1.48] | 2.39 [2.30] | 2.59 [2.50] | 4.89 [4.75] | 7.17 [6.80] | 5.22 [5.04] |
| `X-W4-k2` | 0.388 | 1.03 | 1.05 | 1.59 [1.56] | 1.29 [1.28] | 1.67 [1.64] | 1.46 [1.43] | 2.26 [2.22] | 3.52 [3.42] | 2.93 [2.88] | 8.30 [8.01] | 3.61 [3.56] |

126 of 126 pairs meet the criterion. The closest is 1.04 [1.01], `X-W4-k1` against `codipack_jlin`.

### New problems

These 14 problems were known while we wrote Rev 4. To check that the gain is not specific to them, we draw new sets of 8 problems from a fixed seed, with random sizes and parameters, and run them once ([`rehearsal.py`](bench/rehearsal.py)). Each version got its own six sets. Rev 4.0 passed 431 of 432 pairs on AMD, and Rev 4.1 passed 432 of 432. For Rev 4.2 we used both servers. Sets 3 and 6 are missing on Intel because the shared server did not become idle:

| Practice set | AMD | Closest pair | Intel | Closest pair |
|---|---:|---|---:|---|
| 1 | 72 of 72 | `T-W3-k2` against `xad_fast` 1.11 [1.10] | 72 of 72 | `T-W4-k0` against `codipack_jlin` 1.08 [1.06] |
| 2 | 71 of 72 | `T-W2-k0` against `xad_fast` 0.98 [0.96] | 71 of 72 | `T-W2-k0` against `codipack_jlin` 0.98 [0.94] |
| 3 | 72 of 72 | `T-W2-k0` against `xad_fast` 1.10 [1.09] | not run |  |
| 4 | 72 of 72 | `T-W3-k2` against `xad_fast` 1.08 [1.07] | 72 of 72 | `T-W2-k3` against `codipack_jlin` 1.13 [1.10] |
| 5 | 72 of 72 | `T-W1-k3` against `xad_fast` 1.15 [1.13] | 72 of 72 | `T-W2-k3` against `codipack_jlin` 1.09 [1.08] |
| 6 | 72 of 72 | `T-W3-k2` against `xad_fast` 1.13 [1.12] | not run |  |

On AMD, 431 of 432 pairs and 5 of 6 sets pass. On Intel, 287 of 288 pairs and 3 of 4 sets pass.

## Speed on Apple M2 Max

With Apple Clang, Rev 4.2 is about as fast as Rev 3 or slightly faster. Over 45 alternating rounds the median ratio of Rev 3 to Rev 4.2 was between 1.01 and 1.10, on a machine that was busy with other work ([data](bench/results/rev3_vs_rev4.2_m2max.txt)).

## Use it

Put the Rev 4 directory first in the include path. `qc/mc_asian.hpp` still comes from `core22_aad`.

```bash
c++ -std=c++20 -O3 -ffp-contract=off -Icore22_rev4/include -Icore22_aad/include your_file.cpp
```

Two things differ for code that uses `AD` directly. Since 4.2, `AD` has no `owner_addr()` and `tape_uid()`, and it is no longer trivially copyable. To ask whether a variable belongs to a tape, call `tape.is_live(x.node(), x.id())`.

## Test it

```bash
cmake -S core22_rev4 -B build-rev4 && cmake --build build-rev4 && ctest --test-dir build-rev4 --output-on-failure
```

The tests cover the Rev 3 suite, the repository's negative controls, and new cases: expression objects that are reassigned, copied, or outlive their operands, and random programs that mix active and passive variables up to and beyond the tape's limits. They also compare gradient bits between `-O0` and `-O3`, and between Rev 3 and Rev 4. CI repeats them with GCC, Clang, and Apple Clang, and adds the address, undefined-behavior, and thread sanitizers.

To repeat the timing, build a tree with both revisions and run the six gates:

```bash
python3 -I core22_rev4/bench/make_tree.py /tmp/rev4-tree && cd /tmp/rev4-tree
bash scripts/setup_third_party.sh       # downloads the five pinned libraries
WS_CXX=g++ python3 -I scripts/verify_gates.py --allow-unfrozen --suite bench_sota/suites/dev_ext.json
```

[`bench/results/`](bench/results) holds the raw files, and [`bench/summarize.py`](bench/summarize.py) recomputes the tables on this page.

## Limits

- Rev 4 has not been graded in a sealed run. The Rev 3 result does not carry over to it.
- Speed on x86-64 was measured with one compiler, GCC 13.3, on one AMD and one Intel processor type. Clang on x86-64 was tested for correctness only.
- The new problem sets were drawn by the author of the engine, so they are practice and not a grading run.
- One practice problem misses on both servers: `T-W2-k0` in set 2, a basket of two assets over 12 steps (`xad_fast` 0.98 [0.96] on AMD, `codipack_jlin` 0.98 [0.94] on Intel). About one statement in eleven there mixes in a constant, and such statements still take a slower path.
- Results close to 1.0 can change with the machine and with where the compiler places the code. Moving the same machine code by 16 to 48 bytes changed single timings by up to 5%.
- Enzyme and XAD's code generator were not measured.
