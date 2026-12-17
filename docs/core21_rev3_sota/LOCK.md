# Core 21 Bit-Packing (`wstiger-cpp-kernels`) Pre-Registered SOTA Lock Specification

> **Public mirror note:** This is the sanitized public mirror of the `2026-12-03` pre-lock specification sealed in Sillok receipt `S-20261204-2349` (`lineSha256` prefix `9043e50719999507`, derived seed `S = 2420368647`). Local workstation paths, an internal cloud VM hostname, and an internal session identifier were replaced with generic repository-relative paths for public release; all frozen header digests, pinned comparator commits, claims, input selection rules, and statistical pass gates are unchanged.

- **Sealed Receipts (`sillok.risconlabs.com`):**
  - Pre-lock prediction & specification: `S-20261204-2349` (`S = 2420368647`)
  - Official cross-architecture grade: `S-20261205-2549`
  - Independent audit: `S-20261205-2551`
- **Target Kernel:** `Core 21` (`wstiger-cpp-kernels`, formerly `riscon-cpp-kernels`), vertical SIMD integer bit-packing, FOR, and sequential Delta decoding (Rev 3).

---

## 1. Frozen Target Headers (Byte-Identical Rev 3)

Exact SHA-256-locked headers under `frozen_headers/qc/`:

- `frozen_headers/qc/bitpack_vnext.hpp`: `f2b49fa01aa90a323ec5825a6628fea0d7dee693296dcf5c61f3b8b3da0a5686`
- `frozen_headers/qc/bitpack.hpp`: `e4e863cec69530361f34198cbfc21bda9bd352452b4bc8ffe9d41882ee0cc7ef`
- Verification manifest: `frozen_core21_rev3_sha256.txt` (`sha256sum -c` / `shasum -a 256 -c` 2/2 OK required).

**Freeze decision:** Rev 3 is frozen without modification. The L1-hot (`a1_u32`) Zen 4 AVX-512 FOR regressions at `bw = 3, 5, 6, 7` (`0.624–0.652x`) occur only in the L1-resident suite excluded from the locked claim; in the claimed 16M DRAM-streaming suite (`a2_stream_u32`), those four widths measure `1.318x / 1.381x / 1.341x / 1.330x`. All bit widths `bw = 1..31` are retained without cherry-picking.

---

## 2. Root-Cause Measurement of Streaming Throughput Difference

Measured on Apple M2 Max (16M `u32` = 64 MB, `memcmp == 0`, single core):

1. **Buffer/LLC invariance:** Across separate output buffers (`separate_buf`), a shared aligned output buffer (`shared_out_buf`), and a 64 MB LLC scrub (`shared+scrub`), `bw = 1/8/12/16/24` speedups stayed identical (`2.42x / 2.02x / 1.79x / 1.66x / 1.45x`) with `minflt = 0 / majflt = 0` inside the timed region.
2. **Working-set sweep (`bw = 12`, shared buffer):** `16 KB` (L1) `1.007x` -> `64 KB` (L1) `0.978x` -> `256 KB–4 MB` (L2) `1.074–1.107x` -> `16 MB` `1.340x` -> `64 MB` (DRAM) `1.904x`.
3. **Physical mechanism (write-stream control):** FastLanes `fallback_scalar_aav_1024_uf1_unpack_src.cpp` scatters each 1024-value block across 32 concurrent 128B-strided partial cache-line write streams (`out[i + 0..992]`), saturating DRAM write-combining and prefetch buffers. A pure write-pattern control reproduces the gap directly: 1-stream contiguous writes (`14.00 G/s`) vs 32-stream 128B-strided writes (`7.54 G/s`) = `1.856x`.

---

## 3. Four Pinned External Comparators (Identical Host & Compiler Flags)

| Comparator | Repository & Pinned Commit | License | ARM64 M2 Max Backend | x86-64 Zen 4 Backend |
|---|---|---|---|---|
| **CWI FastLanes** | `cwida/FastLanes@916286313e0c0a43ee6f990a098b1727b36e1a76` | MIT | Scalar auto-vec (`-mcpu=native`) | Scalar auto-vec (`-march=native` / `x86-64-v3`) |
| **TurboPFor** | `powturbo/TurboPFor-Integer-Compression@1f646d9` | GPLv2 *(benchmark binary only)* | `bit*128v32` (NEON) | `bit*256v32` (AVX2) |
| **simdcomp** | `lemire/simdcomp@d530177` | BSD | `simdpack/FOR/d1` (NEON 128) | `avx512`/`avx2` (Unpack), `simd*` (FOR/d1) |
| **FastPFor (BP128)** | `fast-pack/FastPFor@f6afa88` | Apache-2.0 | `SIMDBinaryPacking` (NEON) | `SIMDBinaryPacking` (SSE4/AVX2) |

### Pre-Lock Diagnostic Summary (M2 Max, `shared_out_buf`)

- **`A2` 16M Unpack (`bw=1..31`):** `FastLanes` `1.811x (31/31)`, `FastPFor(BP128)` `1.101x (30/31)`, parity with `TurboPFor` (`1.003x`) and `simdcomp` (`1.017x`) at single-stream DRAM bandwidth saturation.
- **`B1` TPC-H SF1 11 columns FOR (matched 1024-vector, matched CR):** `FastLanes` `1.303x (11/11)`, parity tier with `TurboPFor` (`1.018x`) and `simdcomp` (`1.026x`).
- **`A2` 16M Delta-Seq (`bw=1..20`) & `B2` sorted columns (`l_orderkey`, `o_orderkey`):**
  - `A2 Delta-Seq`: `FastLanes` `4.103x (20/20)`, `TurboPFor` `1.608x (20/20)`, `simdcomp` `1.620x (20/20)`.
  - `B2 Delta-Seq`: `FastLanes` `4.376x / 3.968x` (same CR `5.33x`), `TurboPFor` `1.667x / 1.680x`, `simdcomp` `1.677x / 1.698x` (compression ratio trade-off disclosed: Core 21 `5.33x` vs TurboPFor/simdcomp `6.02x`, `+0.69 bit/val` for 32-base/1024 vs 1-base/128 metadata).

---

## 4. Scoped Claims (Split into Claim I and Claim II)

- **Claim (I) [vs All 4 Pinned Comparators — Sequential Delta Decode (`Delta-Seq`)]:**
  - On `A2` 16M `u32` `Delta-Seq` (`bw=1..20`, `shared_out_buf`, seed `S`), the 95% paired bootstrap CI lower bound (`ci95_lo`) of geometric mean throughput ratio `c21 / comp` is `> 1.00` against **all 4 comparators** (`FastLanes`, `TurboPFor`, `simdcomp`, `FastPFor`). Compression ratio differences are always reported alongside throughput.
  - Transposed-output `Delta-Tr` is kept strictly separate from sequential `Delta-Seq`.
- **Claim (II) [vs FastLanes `@91628631` and FastPFor `@f6afa88` — Streaming Unpack/FOR & Unseen Real FOR]:**
  - On `A2` 16M Unpack (`bw=1..31`), `A2` FOR (`bw=1..31`), and 41 unseen ClickBench + Public BI FOR columns (matched 1024-vector blocks), `ci95_lo > 1.00` vs `FastLanes@91628631`, and on `A2` Unpack `ci95_lo > 1.00` vs `FastPFor@f6afa88`.
  - `TurboPFor` and `simdcomp` measurements from the exact same runs are reported side by side without claiming superiority where they are at parity.
- **Explicitly Excluded:** L1-resident suites (`A1`) and fused compressed scans (`C`).

---

## 5. Post-Seal Unseen Inputs (Zero Pre-Lock Execution)

Catalogs frozen prior to lock (metadata/URLs only):
- `inputs/clickbench_integer_catalog.json` (ClickHouse ClickBench `create.sql`, 73 integer columns: 19 `INTEGER`, 48 `SMALLINT`, 6 `BIGINT`).
- `inputs/public_bi_integer_catalog.json` (CWI Public BI Benchmark, 10 tables, 123 integer columns).

**Deterministic selection rule (`prepare_unseen_inputs.py`, seed `S = 2420368647`):**
- **Set A (ClickBench):** Top 16 partitions from `0..99` ranked by `sha256(f"{S}:cb_part:{p}")` ascending (~16M rows, 64 MB/column > Zen 4 L3 & M2 Max L2); all 19 `INTEGER` columns + top 12 `SMALLINT` columns ranked by `sha256(f"{S}:cb_col:{col}")` ascending = **31 columns**.
- **Set B (Public BI):** Top 10 integer columns ranked by `sha256(f"{S}:pbi:{table}/{col}")` ascending (first shard per table).
- **Lossless mapping:** `u32 = (int64 + 2**31) & 0xFFFFFFFF` (order-preserving, 100% reversible). SHA-256 digests of all 41 extracted `.u32` files are recorded in `grade/unseen_input_manifest.json`.

---

## 6. Statistical, Hardware & Pass Criteria

- **Three reference builds:** `zen4_avx512` (`g++ -O3 -march=native`), `zen4_avx2` (`g++ -O3 -march=x86-64-v3`), `m2max_native` (`clang++ -O3 -mcpu=native`).
- **Independent runs:** `>= 3` fresh processes per configuration (`--runs 3`), rotated codec order per trial, `shared_out_buf`, mandatory `memcmp == 0` lossless verification on every decode.
- **Bootstrap:** Median across fresh processes per bit-width/column -> geometric mean of `c21 / competitor` -> 10,000-resample percentile 95% CI (`np.random.default_rng(S)`).
- **Pass gates:**
  - Claim (I) met iff all 3 configurations achieve `ci95_lo > 1.00` against all 4 comparators on `A2 Delta-Seq`.
  - Claim (II) met iff all 3 configurations achieve `ci95_lo > 1.00` against `FastLanes` on `A2 Unpack`, `A2 FOR`, and `real_for` (and against `FastPFor` on `A2 Unpack`).

---

## 7. Reproduction Command

```bash
bash run_repro_grade.sh --seed 2420368647 --arch host_native --work-dir /tmp/core21-grade
```
