# Core 22 AAD Rev 4

A replacement for `qc/aad.hpp` that makes reverse-mode gradients up to 2.6 times as fast as Rev 3 with GCC on x86-64. The gradients are the same bits as in Rev 3, except in two cases that Rev 3 got wrong (see 4.4 below). The current version is 4.4. The timings on this page are those of 4.3.

| GCC 13.3 | Rev 3 | Rev 4.2 | Rev 4.3 |
|---|---:|---:|---:|
| Pairs faster than the other library on an AMD EPYC 7R13, 14 problems x 9 configurations | 95 of 126 | 126 of 126 | 126 of 126 |
| The same on an Intel Xeon 8488C | not counted | 126 of 126 | 126 of 126 |
| Speed relative to XAD on AMD, basket of two assets | 0.45 | 0.98 | 1.10 |
| Speed relative to CoDiPack on Intel, the same basket | 0.45 | 0.98 | 1.04 |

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

Rev 4.3 targets the one kind of new problem on which Rev 4.2 was slightly slower, a basket of two assets:

- A statement of four or more operands that calls a function such as `exp` and mixes active and passive operands is now recorded in place, not in a separate function. In that basket, one of the two price updates in every time step is such a statement. Other mixed statements still use the separate function, because the extra code made narrow statements and sums of products about 5% slower on AMD.
- With GCC, the test for a zero weight compares integers instead of floating-point numbers. That saves instructions in statements that apply a nonlinear function to an expression.

The 14 development problems hardly change: Rev 4.3 runs them at 0.96 to 1.06 times the speed of Rev 4.2.

Rev 4.4 corrects three defects that an independent static audit found on 2026-12-25. The first two are also in Rev 3:

- Above 4,294,963,199 dependencies on one tape (about 52 GB) a counter could wrap, and a statement that no longer fit was accepted. It now throws `std::overflow_error`, as documented.
- The derivative of `pow(x, k)` had the wrong sign for negative `x` when `|k|` was above 2^53 or `k` was -2^53.
- The operands stored in an expression were public in Rev 4.0 to 4.3, so a program could redirect a derivative by editing them. They are private now.

All versions accept and reject the same variables as Rev 3 and write the same tape, apart from these corrections.

## Speed on x86-64

GCC 13.3, `-std=c++20 -O3 -ffp-contract=off -DNDEBUG`, one thread, 2026-12-25. The servers are shared, so [`quiet.py`](bench/quiet.py) waited until they were idle and then checked every 2 seconds that no other work interfered. Each cell is the time of the other version or library divided by the time of Rev 4.3. The lower end of the 95% bootstrap interval is in brackets, and a pair counts only if that end is above 1.0. The harness, problems, and rules are those of the [Rev 3 comparison](../docs/core22_rev3_sota/README.md). Rev 4.2 was timed in an earlier session the same day, when the servers may have run at a different speed. The Rev 4.2 column therefore compares the two versions through Rev 3, which was timed in both sessions.

### AMD EPYC 7R13

| Problem | Rev 4.3, ms | Rev 4.2 | Rev 3 | `xad_fast` | `codipack_jlin` | `xad` | `adept` | `codipack_jidx` | `codipack_plin` | `stanmath` | `codipack_pidx` | `cppad` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `X-W1-k0` | 2.000 | 1.01 | 1.07 | 1.15 [1.12] | 1.39 [1.34] | 1.24 [1.23] | 1.38 [1.35] | 1.80 [1.75] | 1.98 [1.93] | 2.91 [2.83] | 3.34 [3.29] | 3.85 [3.75] |
| `X-W1-k1` | 1.982 | 1.03 | 1.09 | 1.18 [1.16] | 1.38 [1.37] | 1.26 [1.24] | 1.41 [1.40] | 1.83 [1.82] | 2.01 [2.00] | 2.98 [2.95] | 3.42 [3.40] | 3.93 [3.92] |
| `X-W1-k2` | 0.703 | 1.01 | 1.04 | 1.65 [1.62] | 1.76 [1.73] | 1.73 [1.68] | 1.94 [1.93] | 2.74 [2.71] | 2.57 [2.55] | 3.64 [3.60] | 5.00 [4.97] | 4.35 [4.32] |
| `X-W1-k3` | 0.995 | 1.00 | 1.09 | 1.20 [1.19] | 1.35 [1.33] | 1.26 [1.23] | 1.53 [1.42] | 1.94 [1.90] | 2.15 [2.13] | 2.99 [2.95] | 3.94 [3.91] | 3.97 [3.95] |
| `X-W2-k0` | 1.899 | 1.04 | 2.31 | 1.35 [1.34] | 1.42 [1.40] | 1.50 [1.49] | 1.56 [1.55] | 2.33 [2.05] | 2.18 [2.17] | 3.14 [3.12] | 3.67 [3.64] | 3.36 [3.33] |
| `X-W2-k1` | 1.192 | 1.02 | 2.16 | 1.41 [1.40] | 1.56 [1.52] | 1.56 [1.55] | 1.58 [1.57] | 2.22 [2.19] | 2.35 [2.32] | 2.51 [2.49] | 3.99 [3.96] | 3.23 [3.20] |
| `X-W2-k2` | 1.809 | 1.05 | 2.48 | 1.29 [1.27] | 1.43 [1.38] | 1.40 [1.37] | 1.51 [1.48] | 1.98 [1.94] | 2.13 [2.08] | 2.67 [2.63] | 3.44 [3.39] | 3.29 [3.20] |
| `X-W2-k3` | 1.487 | 1.05 | 2.35 | 1.37 [1.37] | 1.36 [1.35] | 1.54 [1.52] | 1.59 [1.56] | 2.05 [2.03] | 2.20 [2.16] | 3.20 [3.18] | 3.92 [3.89] | 3.44 [3.41] |
| `X-W3-k0` | 1.117 | 1.00 | 1.04 | 1.44 [1.42] | 1.84 [1.70] | 1.62 [1.60] | 1.78 [1.76] | 2.35 [2.31] | 2.17 [2.15] | 2.18 [2.16] | 3.63 [3.54] | 4.77 [4.72] |
| `X-W3-k1` | 1.418 | 1.04 | 1.90 | 1.20 [1.19] | 2.06 [2.05] | 1.50 [1.49] | 1.71 [1.70] | 2.53 [2.52] | 2.48 [2.45] | 5.04 [5.01] | 3.51 [3.47] | 7.94 [7.87] |
| `X-W3-k2` | 1.520 | 1.01 | 1.59 | 1.11 [1.10] | 1.41 [1.41] | 1.26 [1.26] | 1.46 [1.46] | 1.87 [1.86] | 1.89 [1.88] | 3.41 [3.37] | 3.09 [3.01] | 5.94 [5.92] |
| `X-W4-k0` | 0.991 | 0.98 | 1.25 | 1.21 [1.20] | 1.37 [1.35] | 1.25 [1.24] | 1.68 [1.68] | 2.42 [2.40] | 1.69 [1.67] | 7.43 [7.39] | 3.31 [3.29] | 6.20 [6.13] |
| `X-W4-k1` | 0.399 | 0.99 | 1.02 | 1.32 [1.29] | 1.42 [1.41] | 1.36 [1.35] | 1.71 [1.69] | 2.77 [2.75] | 2.28 [2.27] | 8.72 [8.70] | 5.02 [4.98] | 6.79 [6.77] |
| `X-W4-k2` | 0.460 | 1.01 | 1.06 | 1.19 [1.18] | 1.48 [1.47] | 1.20 [1.19] | 1.40 [1.40] | 2.25 [2.23] | 2.74 [2.71] | 2.91 [2.89] | 5.14 [5.09] | 3.90 [3.88] |

126 of 126 pairs meet the criterion. The closest is 1.11 [1.10], `X-W3-k2` against `xad_fast`.

### Intel Xeon Platinum 8488C

| Problem | Rev 4.3, ms | Rev 4.2 | Rev 3 | `xad_fast` | `codipack_jlin` | `xad` | `adept` | `codipack_jidx` | `codipack_plin` | `stanmath` | `codipack_pidx` | `cppad` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `X-W1-k0` | 1.539 | 1.06 | 1.12 | 1.43 [1.41] | 1.20 [1.18] | 1.41 [1.37] | 1.27 [1.26] | 1.59 [1.57] | 2.08 [2.06] | 2.80 [2.77] | 3.73 [3.69] | 3.82 [3.79] |
| `X-W1-k1` | 1.534 | 1.04 | 1.12 | 1.42 [1.40] | 1.21 [1.18] | 1.41 [1.39] | 1.28 [1.27] | 1.60 [1.59] | 2.08 [2.06] | 2.84 [2.81] | 3.75 [3.73] | 3.82 [3.78] |
| `X-W1-k2` | 0.600 | 0.99 | 1.17 | 1.53 [1.47] | 1.32 [1.29] | 1.32 [1.28] | 1.70 [1.69] | 1.96 [1.91] | 2.70 [2.67] | 2.73 [2.71] | 6.13 [6.02] | 3.71 [3.69] |
| `X-W1-k3` | 0.794 | 1.04 | 1.08 | 1.31 [1.27] | 1.15 [1.11] | 1.31 [1.27] | 1.27 [1.24] | 1.67 [1.63] | 2.36 [2.33] | 2.71 [2.62] | 4.75 [4.67] | 3.73 [3.66] |
| `X-W2-k0` | 1.476 | 0.98 | 2.49 | 1.68 [1.66] | 1.23 [1.14] | 1.88 [1.85] | 1.45 [1.43] | 1.74 [1.70] | 2.17 [2.15] | 2.73 [2.70] | 3.81 [3.77] | 3.00 [2.97] |
| `X-W2-k1` | 0.956 | 0.96 | 2.37 | 2.05 [2.02] | 1.20 [1.19] | 2.26 [2.25] | 1.39 [1.37] | 1.78 [1.76] | 2.23 [2.19] | 2.35 [2.33] | 4.36 [4.31] | 2.88 [2.83] |
| `X-W2-k2` | 1.358 | 1.02 | 2.65 | 2.03 [2.01] | 1.18 [1.18] | 2.16 [2.14] | 1.43 [1.41] | 1.67 [1.66] | 2.05 [2.02] | 2.40 [2.38] | 3.79 [3.77] | 2.97 [2.95] |
| `X-W2-k3` | 1.137 | 1.02 | 2.64 | 1.44 [1.42] | 1.12 [1.11] | 1.64 [1.62] | 1.48 [1.45] | 1.78 [1.76] | 2.24 [2.20] | 2.97 [2.93] | 4.28 [4.21] | 3.19 [3.16] |
| `X-W3-k0` | 0.940 | 0.98 | 1.14 | 2.31 [2.26] | 1.27 [1.24] | 2.37 [2.32] | 1.69 [1.64] | 1.88 [1.83] | 1.89 [1.84] | 2.06 [2.01] | 3.74 [3.65] | 2.93 [2.87] |
| `X-W3-k1` | 1.296 | 0.98 | 1.75 | 1.75 [1.74] | 1.47 [1.43] | 1.97 [1.95] | 1.49 [1.48] | 1.79 [1.77] | 2.28 [2.26] | 4.24 [4.21] | 3.55 [3.50] | 4.73 [4.68] |
| `X-W3-k2` | 1.457 | 0.98 | 1.47 | 1.63 [1.62] | 1.10 [1.09] | 1.67 [1.66] | 1.26 [1.25] | 1.46 [1.45] | 1.73 [1.72] | 3.14 [3.12] | 2.92 [2.86] | 3.68 [3.64] |
| `X-W4-k0` | 0.876 | 1.02 | 1.32 | 1.63 [1.62] | 1.15 [1.11] | 1.63 [1.61] | 1.54 [1.53] | 2.10 [2.07] | 1.69 [1.67] | 4.46 [4.43] | 3.93 [3.89] | 4.82 [4.79] |
| `X-W4-k1` | 0.338 | 1.04 | 1.21 | 1.72 [1.67] | 1.12 [1.07] | 1.66 [1.64] | 1.60 [1.58] | 2.51 [2.44] | 2.71 [2.65] | 5.16 [5.10] | 7.27 [7.21] | 5.53 [5.46] |
| `X-W4-k2` | 0.331 | 1.01 | 1.06 | 1.66 [1.64] | 1.29 [1.27] | 1.69 [1.67] | 1.47 [1.45] | 2.26 [2.23] | 3.57 [3.53] | 2.98 [2.93] | 8.02 [7.92] | 3.68 [3.62] |

126 of 126 pairs meet the criterion. The closest is 1.10 [1.09], `X-W3-k2` against `codipack_jlin`.

### New problems

These 14 problems were known while we wrote Rev 4. To check that the gain is not specific to them, we draw new sets of 8 problems from a fixed seed, with random sizes and parameters, and run them once ([`rehearsal.py`](bench/rehearsal.py)). Each version got its own six sets. Rev 4.0 passed 431 of 432 pairs on AMD, Rev 4.1 passed 432 of 432, and Rev 4.2 passed 431 of 432 on AMD and 287 of 288 on Intel. These are the six new sets for Rev 4.3:

| Practice set | AMD | Closest pair | Intel | Closest pair |
|---|---:|---|---:|---|
| 1 | 72 of 72 | `T-W3-k2` against `xad_fast` 1.16 [1.15] | 72 of 72 | `T-W3-k2` against `codipack_jlin` 1.10 [1.09] |
| 2 | 72 of 72 | `T-W4-k2` against `xad_fast` 1.21 [1.20] | 72 of 72 | `T-W4-k0` against `codipack_jlin` 1.11 [1.09] |
| 3 | 72 of 72 | `T-W1-k3` against `xad_fast` 1.15 [1.12] | 72 of 72 | `T-W4-k0` against `codipack_jlin` 1.13 [1.08] |
| 4 | 72 of 72 | `T-W1-k0` against `xad_fast` 1.18 [1.15] | 72 of 72 | `T-W4-k0` against `codipack_jlin` 1.14 [1.12] |
| 5 | 72 of 72 | `T-W3-k2` against `xad_fast` 1.12 [1.11] | 72 of 72 | `T-W4-k1` against `codipack_jlin` 1.07 [1.03] |
| 6 | 72 of 72 | `T-W2-k2` against `xad_fast` 1.06 [1.05] | 71 of 72 | `T-W1-k1` against `xad_fast` 0.98 [0.96] |

On AMD, 432 of 432 pairs and 6 of 6 sets pass. On Intel, 431 of 432 pairs and 5 of 6 sets pass.

Rev 4.2 missed the same problem on both servers, the basket of two assets in its set 2. Rev 4.3 was developed on that problem, so it no longer counts as new. It is now 1.10 [1.09] against `xad_fast` on AMD and 1.04 [1.01] against `codipack_jlin` on Intel, and the whole set passes 72 of 72 pairs on AMD and 72 of 72 on Intel.

## Speed on Apple M2 Max

With Apple Clang, Rev 4.3 is about as fast as Rev 3 or slightly faster. Over 99 alternating rounds the median ratio of Rev 3 to Rev 4.3 was between 1.01 and 1.11, on a machine that was busy with other work ([data](bench/results/rev3_vs_rev4.3_m2max.txt)).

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
- One new problem misses on Intel: `T-W1-k1` in set 6, an Asian option with 388 time steps, 0.98 [0.96] against `xad_fast`. On the other 15 Asian options there the ratio to `xad_fast` was 1.18 to 1.61. We did not look for the reason.
- Results close to 1.0 can change with the machine and with where the compiler places the code. Moving the same machine code by 16 to 48 bytes changed single timings by up to 5%.
- Enzyme and XAD's code generator were not measured.
