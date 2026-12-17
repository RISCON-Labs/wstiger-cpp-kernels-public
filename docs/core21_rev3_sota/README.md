# Core 21 BitPack Rev 3: Sealed SOTA Lock Package and Reproduction Harness

This directory mirrors the byte-identical sealed **Core 21 BitPack Rev 3** headers (`frozen_headers/qc/bitpack_vnext.hpp`, `frozen_headers/qc/bitpack.hpp`), pre-registered lock specification, unseen dataset catalogs, standalone benchmark/grading harness, and archived raw run JSONs across three CPU configurations.

**Relationship to `core21_columnar/`.** The root `core21_columnar/include/qc/bitpack.hpp` (`1e19502e...`) remains unchanged so the repository's SHA-256-stamped baseline benchmark (`docs/bench21_current_m2max.txt`) and CI provenance checks remain intact. The exact sealed Rev 3 headers (`f2b49fa0...`, `e4e863ce...`, dual-licensed MIT OR Apache-2.0) live unmodified under `frozen_headers/qc/` in this directory.

---

## Summary of the Sealed Run

- **Sillok Public Hash-Chain Receipts** (`sillok.risconlabs.com`):
  - Pre-lock specification & prediction: `S-20261204-2349` (`lineSha256` prefix `9043e50719999507`, derived seed `S = 2420368647`)
  - Official 3-configuration grade: `S-20261205-2549`
  - Independent audit: `S-20261205-2551`
- **Frozen Rev 3 Header Digests (`frozen_core21_rev3_sha256.txt`):**
  - `frozen_headers/qc/bitpack_vnext.hpp`: `f2b49fa01aa90a323ec5825a6628fea0d7dee693296dcf5c61f3b8b3da0a5686`
  - `frozen_headers/qc/bitpack.hpp`: `e4e863cec69530361f34198cbfc21bda9bd352452b4bc8ffe9d41882ee0cc7ef`
- **Formal Verification & Cross-ISA Determinism (Pre-Lock Archive):** CBMC 6.11.0 `102/102` positive proofs, `3/3` fault-injection negative controls rejected, `0` diff across 9-mode cross-ISA hash checks, mandatory `memcmp == 0` on every measured decode.
- **Four Pinned Comparators (Identical Host & Flags):**
  - `fls`: CWI `FastLanes` (`cwida/FastLanes@916286313e0c0a43ee6f990a098b1727b36e1a76`, MIT)
  - `tp4`: `TurboPFor` (`powturbo/TurboPFor-Integer-Compression@1f646d9`, GPLv2, benchmark binary only)
  - `sc`: `simdcomp` (`lemire/simdcomp@d530177`, BSD)
  - `fp4`: `FastPFor` BP128 (`fast-pack/FastPFor@f6afa88`, Apache-2.0)
- **Three Reference Configurations (3 Fresh Processes x 7 Trials, 10,000-Resample Paired Bootstrap, `S = 2420368647`):**
  - `m2max_native`: Apple M2 Max ARM64 NEON, Clang, `-O3 -mcpu=native`
  - `zen4_avx512`: AMD EPYC 9V74, Ubuntu 24.04, GCC 13, `-O3 -march=native`
  - `zen4_avx2`: AMD EPYC 9V74, Ubuntu 24.04, GCC 13, `-O3 -march=x86-64-v3`

---

## Sealed Cross-Architecture Results (`S = 2420368647`)

Each cell reports `geomean [ci95_lo, ci95_hi]` of throughput ratio `Core21 / Comparator` across all widths/columns (`n=20` for `A2 Delta-Seq`, `n=31` for `A2 Unpack`/`A2 FOR`, `n=41` unseen ClickBench + Public BI columns for `real_for`).

### Claim (I): `A2` 16M `u32` Streaming `Delta-Seq` (`bw=1..20`, All 4 Comparators — 12/12 PASS)

| Config | vs FastLanes (`fls`) | vs TurboPFor (`tp4`) | vs simdcomp (`sc`) | vs FastPFor (`fp4`) |
|---|---:|---:|---:|---:|
| `m2max_native` | 3.951x [3.840, 4.066] | 1.994x [1.950, 2.043] | 1.650x [1.620, 1.678] | 3.746x [3.661, 3.837] |
| `zen4_avx512` | 3.626x [3.512, 3.745] | 1.386x [1.347, 1.426] | 1.546x [1.504, 1.590] | 2.944x [2.846, 3.043] |
| `zen4_avx2` | 2.306x [2.182, 2.432] | 1.422x [1.379, 1.481] | 1.610x [1.560, 1.677] | 3.037x [2.958, 3.140] |

### Claim (II): Streaming Unpack/FOR & 41 Unseen Real Columns (`FastLanes` & `FastPFor` — 12/12 PASS)

| Config | `A2 Unpack` vs `fls` | `A2 FOR` vs `fls` | `real_for` (41) vs `fls` | `A2 Unpack` vs `fp4` |
|---|---:|---:|---:|---:|
| `m2max_native` | 1.766x [1.702, 1.834] | 1.673x [1.618, 1.737] | 1.738x [1.620, 1.863] | 1.091x [1.062, 1.121] |
| `zen4_avx512` | 1.664x [1.593, 1.739] | 1.719x [1.662, 1.782] | 1.477x [1.383, 1.571] | 1.103x [1.082, 1.129] |
| `zen4_avx2` | 2.163x [2.091, 2.244] | 2.103x [2.032, 2.175] | 1.788x [1.649, 1.923] | 1.114x [1.093, 1.139] |

### Side-by-Side Parity Cells (`TurboPFor` & `simdcomp` in the Exact Same Runs)

| Config | `A2 Unpack` vs `tp4` | `A2 Unpack` vs `sc` | `real_for` vs `tp4` | `real_for` vs `sc` |
|---|---:|---:|---:|---:|
| `m2max_native` | 1.054x [1.030, 1.078] | 1.012x [0.988, 1.038] | 1.034x [1.017, 1.050] | 1.039x [1.023, 1.055] |
| `zen4_avx512` | 1.166x [1.147, 1.187] | 1.081x [1.059, 1.104] | 0.999x [0.977, 1.018] | 1.068x [1.031, 1.112] |
| `zen4_avx2` | 1.101x [1.081, 1.122] | 1.016x [1.009, 1.022] | 0.990x [0.972, 1.008] | 1.061x [1.033, 1.096] |

---

## Explicit Limitations and Non-Claims

- **Delta-Seq compression ratio trade-off:** Core 21 achieves `3.31x` vs `3.69x–3.81x` on `A2` (`5.33x` vs `6.02x` on pre-lock TPC-H SF1 sorted columns) because it stores 32 bases per 1024-value vector (`+0.69 bit/val` relative to 1 base per 128 values).
- **Post-lock real monotonic columns (`real_delta_seq`, `n=2`):** Both monotonic columns selected post-lock by seed `2420368647` turned out to be constant columns; on Zen 4, Core 21 measures `0.908x–0.932x` vs `TurboPFor`/`simdcomp` (`0.999x` vs `TurboPFor` on M2 Max). Non-constant sorted real columns (TPC-H SF1 `l_orderkey`/`o_orderkey`) were measured in pre-lock diagnostics on M2 Max only (`1.67x–1.70x` vs `TurboPFor`/`simdcomp`), not on Zen 4 or vs `FastPFor`.
- **Unpack/FOR parity cells:** As shown in the side-by-side table above, `real_for` vs `TurboPFor` on Zen 4 (`0.990x–0.999x`, `ci95_lo = 0.972–0.977`) and `A2 Unpack` vs `simdcomp` on M2 Max (`ci95_lo = 0.988`) are at parity; superiority is claimed only per Claim (I) and Claim (II).
- **Excluded suites:** L1-resident workloads (`A1`, including Zen 4 AVX-512 `u32` FOR `bw=3,5,6,7` at `0.62x–0.65x` vs FastLanes) and fused scans (`C`) are outside the locked SOTA claim.

---

## Offline & Full Reproduction

### 1. Fast Offline Verification (< 5 s, Zero Network)

```bash
bash docs/core21_rev3_sota/verify_local.sh
```

This checks the frozen Rev 3 SHA-256 digests (`2/2`), compiles and runs a standalone C++20 lossless round-trip check, verifies that `prepare_unseen_inputs.py --seed 2420368647 --dry-run` reproduces the exact 16 ClickBench partitions and 41 columns in `grade/unseen_input_manifest.json`, and (when `numpy` is installed) replays `grade_core21_lock.py` against all 9 archived raw runs to confirm byte-identical grade JSONs.

### 2. Full End-to-End Hardware Reproduction (No Local Sillok Files Required)

```bash
bash docs/core21_rev3_sota/run_repro_grade.sh \
  --seed 2420368647 \
  --arch host_native \
  --work-dir /tmp/core21-grade
```

Requires `git`, `cmake`, `make`, a C++20 compiler (`g++` or `clang++`), and Python 3 with `numpy` and `pyarrow` to download the 16 ClickBench Parquet partitions and 10 Public BI shards.
