# Core 24 QP v6.12 — 30-Cell Benchmark Scorecard & Independent KKT Verifier

This directory publishes the **benchmark scorecard, pre-registered lock specification, dual-script grading tools, independent C11/Python KKT verifier, and CBMC formal proof harness** for **Core 24 QP v6.12** (RISCON Labs / WSTiger).

**What is intentionally kept private.** The Core 24 QP v6.12 proximal Mehrotra IPM solver headers (`qp_pipm.hpp` and the v6.12 supernodal LDLT backend) remain private in `RISCON-Labs/quant-cores` (tagged `core24-v6.12-sota-met`). This public repository continues to ship the MIT/Apache-2.0 header-only sparse LDLT and ADMM baseline in `core24_sparse/` alongside the standalone verification and grading artifacts below.

---

## Summary of the Sealed Single-Shot Run

- **Verdict:** **30/30 cells PASS** (`SOTA_MET`, Attempt #2 after `v6.9` Attempt #1 `not_met`, Sillok `S-20261203-2142`).
- **Sillok Public Hash-Chain Receipts** (`sillok.risconlabs.com`, DigiCert & Certum RFC 3161 verified):
  - Candidate freeze: `S-20261216-5292` (12 frozen files)
  - Non-author static audit: `S-20261216-5313` (Claude Fable 5.2, `PASS`, Critical 0 / Major 0 / Minor 4 / Warning 4)
  - Pre-locked specification & prediction: `S-20261216-5334` ([`grade/LOCK-v612.md`](grade/LOCK-v612.md))
  - Official resolution: **`S-20261216-5373` (`HIT`)**
  - Final report: `S-20261216-5374`
- **Post-Seal Unseen Problem Set (`Set 1`):** Seed `S = int(lineSha256[:8], 16) = 597145426` derived cryptographically *after* sealing `S-20261216-5334` (5 unseen seeds `597145426..597145430`, 0 overlap with prior seeds; `osqp/osqp_benchmarks` commit `5c79e870c4bd697383f66f5dff26aea29dc1ebfa`, 7 classes x 3 dims x 5 seeds = **105 unseen QPs**, manifest SHA-256 `975029fe2d2f532aea0a359ed9545b173846b421470e78a2959caea877cf8516`).
- **Two Real CPU Architectures (Pinned Identical Envs):**
  - **Machine 1 (x86-64):** Linux Ubuntu 24.04.5, AMD EPYC 9V74, GCC 13.3.0
  - **Machine 2 (ARM64):** Linux Ubuntu 24.04.1, AWS Graviton2 Neoverse-N1 (`g5g.2xlarge`), GCC 13.3.0
  - **GPU Disclosure (`LOCK-v612.md` §6):** All six solvers are single-threaded CPU solvers (`OMP/OPENBLAS/MKL/VECLIB/RAYON_NUM_THREADS=1`). The NVIDIA T4G GPU on the ARM64 host stayed idle throughout the run and contributed nothing to any number here. Do not cite these numbers as GPU performance.
- **Pinned Comparators (PyPI latest checked 2026-12-16):** `PIQP 0.8.1`, `Clarabel 0.11.1`, `ProxQP 0.8.4`, `HiGHS 1.16.1` (`threads=1`), `OSQP 1.1.3`, with `Python 3.12.3`, `numpy 2.5.5`, `scipy 1.18.1`, `qpsolvers 4.13.0`, `qpbenchmark 2.7.1`.
- **Correctness & Cross-Architecture Determinism:**
  - Core 24 solves: **`5,670 / 5,670`** (`105/105` valid across all 18 paired blocks; `0` crashes, `0` server restarts, `0` rotation-order discrepancies)
  - Core 24 **`false_solved = 0`**, **`demoted_by_adapter = 0`**, **`raw_false_solved = 0`**, **`fsum_gap_exceeded = 0`** (max `duality_gap_fsum`: `low 9.415603e-04`, `mid 9.234923e-07`, `high 9.435104e-10`)
  - Cross-architecture 0-ULP determinism on unseen Set 1: **`315 / 315`** (`105 x 3` accuracy settings) bit-identical across x86-64 and ARM64 (`iters`, `obj_internal`, and internal primal/dual/gap residuals).
- **Independent Dual-Script Grading (`LOCK-v612.md` §10):**
  - Script A ([`grade/judge_codex.py`](grade/judge_codex.py), authored independently by OpenAI Codex) and Script B ([`grade/judge_crosscheck.py`](grade/judge_crosscheck.py)) agree to 6 decimal places across all 30 cells (`max_abs_diff`: `shgeom10_core24 = 5.329e-15`, `shgeom10_comp = 4.547e-13`, `d_point = 1.767e-13`, `p2_5 = 0.000e+00`).

---

## Official 30-Cell Results (`S = 597145426`, `B = 10,000` Paired Bootstrap)

Metric: `shgeom10 = exp(mean(log(t + 10.0))) - 10.0`, where `t` is the median of 3 valid repeats (`primal_residual`, `dual_residual`, `duality_gap <= tol` via unmodified `qpsolvers.Solution`, `runtime <= 1000.0 s`) or a `1000.0 s` penalty otherwise. Each cell uses only the paired Core 24 timings from the same block and dedicated CPU core. A cell passes iff the linear 2.5th percentile (`p2.5`) of `d = log(shgeom10_comp) - log(shgeom10_core24)` over shared bootstrap indices `default_rng(597145426).integers(0, 105, size=(10000, 105))` is strictly positive (`p2.5 > 0.0`).

| # | Architecture | Block | Accuracy | Comparator | Core 24 `shgeom10` (s) | Comp `shgeom10` (s) | Speedup | `d` | `p2.5` | Solved (`c24/comp`) | `false_solved` (`c24/comp`) | Status |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | Linux x86-64 (EPYC 9V74) | B1 | `low_accuracy` | PIQP 0.8.1 | `0.030140` | `0.056553` | 1.876x | `0.629339` | `0.429445` | 105/105 | 0/0 | PASS |
| 2 | Linux x86-64 (EPYC 9V74) | B1 | `low_accuracy` | Clarabel 0.11.1 | `0.030140` | `0.140573` | 4.664x | `1.539879` | `1.324754` | 105/105 | 0/0 | PASS |
| 3 | Linux x86-64 (EPYC 9V74) | B2 | `low_accuracy` | ProxQP 0.8.4 | `0.031823` | `7.485690` | 235.230x | `5.460563` | `5.165937` | 105/103 | 0/6 | PASS |
| 4 | Linux x86-64 (EPYC 9V74) | B3 | `low_accuracy` | HiGHS 1.16.1 | `0.029863` | `19.235808` | 644.131x | `6.467903` | `5.837196` | 105/81 | 0/27 | PASS |
| 5 | Linux x86-64 (EPYC 9V74) | B1 | `low_accuracy` | OSQP 1.1.3 | `0.030140` | `3.267282` | 108.404x | `4.685867` | `3.543558` | 105/99 | 0/0 | PASS |
| 6 | Linux x86-64 (EPYC 9V74) | B1 | `mid_accuracy` | PIQP 0.8.1 | `0.036611` | `0.062780` | 1.715x | `0.539296` | `0.363441` | 105/105 | 0/0 | PASS |
| 7 | Linux x86-64 (EPYC 9V74) | B1 | `mid_accuracy` | Clarabel 0.11.1 | `0.036611` | `0.149933` | 4.095x | `1.409847` | `1.216824` | 105/105 | 0/0 | PASS |
| 8 | Linux x86-64 (EPYC 9V74) | B2 | `mid_accuracy` | ProxQP 0.8.4 | `0.035736` | `6.940126` | 194.203x | `5.268905` | `5.040879` | 105/105 | 0/0 | PASS |
| 9 | Linux x86-64 (EPYC 9V74) | B3 | `mid_accuracy` | HiGHS 1.16.1 | `0.034529` | `492.260885` | 14256.511x | `9.564969` | `9.036270` | 105/16 | 0/201 | PASS |
| 10 | Linux x86-64 (EPYC 9V74) | B1 | `mid_accuracy` | OSQP 1.1.3 | `0.036611` | `12.310144` | 336.244x | `5.817836` | `5.214083` | 105/87 | 0/0 | PASS |
| 11 | Linux x86-64 (EPYC 9V74) | B1 | `high_accuracy` | PIQP 0.8.1 | `0.044331` | `0.067335` | 1.519x | `0.418010` | `0.251338` | 105/105 | 0/0 | PASS |
| 12 | Linux x86-64 (EPYC 9V74) | B1 | `high_accuracy` | Clarabel 0.11.1 | `0.044331` | `0.606234` | 13.675x | `2.615589` | `1.107889` | 105/104 | 0/3 | PASS |
| 13 | Linux x86-64 (EPYC 9V74) | B2 | `high_accuracy` | ProxQP 0.8.4 | `0.044079` | `7.445501` | 168.913x | `5.129383` | `4.893082` | 105/105 | 0/0 | PASS |
| 14 | Linux x86-64 (EPYC 9V74) | B3 | `high_accuracy` | HiGHS 1.16.1 | `0.043269` | `1000.000000` | 23111.432x | `10.048083` | `9.758691` | 105/0 | 0/249 | PASS |
| 15 | Linux x86-64 (EPYC 9V74) | B1 | `high_accuracy` | OSQP 1.1.3 | `0.044331` | `20.265555` | 457.145x | `6.125001` | `5.633901` | 105/80 | 0/0 | PASS |
| 16 | Linux ARM64 (Graviton2) | B1 | `low_accuracy` | PIQP 0.8.1 | `0.052618` | `0.096908` | 1.842x | `0.610691` | `0.448614` | 105/105 | 0/0 | PASS |
| 17 | Linux ARM64 (Graviton2) | B1 | `low_accuracy` | Clarabel 0.11.1 | `0.052618` | `0.232098` | 4.411x | `1.484093` | `1.291555` | 105/105 | 0/0 | PASS |
| 18 | Linux ARM64 (Graviton2) | B2 | `low_accuracy` | ProxQP 0.8.4 | `0.052350` | `13.254052` | 253.183x | `5.534114` | `5.267099` | 105/103 | 0/6 | PASS |
| 19 | Linux ARM64 (Graviton2) | B3 | `low_accuracy` | HiGHS 1.16.1 | `0.053075` | `19.612722` | 369.526x | `5.912222` | `5.303702` | 105/81 | 0/27 | PASS |
| 20 | Linux ARM64 (Graviton2) | B1 | `low_accuracy` | OSQP 1.1.3 | `0.052618` | `3.476237` | 66.065x | `4.190639` | `3.167996` | 105/99 | 0/0 | PASS |
| 21 | Linux ARM64 (Graviton2) | B1 | `mid_accuracy` | PIQP 0.8.1 | `0.062272` | `0.110247` | 1.770x | `0.571213` | `0.432540` | 105/105 | 0/0 | PASS |
| 22 | Linux ARM64 (Graviton2) | B1 | `mid_accuracy` | Clarabel 0.11.1 | `0.062272` | `0.249768` | 4.011x | `1.389026` | `1.221296` | 105/105 | 0/0 | PASS |
| 23 | Linux ARM64 (Graviton2) | B2 | `mid_accuracy` | ProxQP 0.8.4 | `0.061596` | `13.175173` | 213.898x | `5.365498` | `5.120925` | 105/105 | 0/0 | PASS |
| 24 | Linux ARM64 (Graviton2) | B3 | `mid_accuracy` | HiGHS 1.16.1 | `0.062113` | `494.056627` | 7954.113x | `8.981444` | `8.462453` | 105/16 | 0/201 | PASS |
| 25 | Linux ARM64 (Graviton2) | B1 | `mid_accuracy` | OSQP 1.1.3 | `0.062272` | `12.536623` | 201.322x | `5.304903` | `4.711316` | 105/87 | 0/0 | PASS |
| 26 | Linux ARM64 (Graviton2) | B1 | `high_accuracy` | PIQP 0.8.1 | `0.075319` | `0.118031` | 1.567x | `0.449210` | `0.320869` | 105/105 | 0/0 | PASS |
| 27 | Linux ARM64 (Graviton2) | B1 | `high_accuracy` | Clarabel 0.11.1 | `0.075319` | `0.710654` | 9.435x | `2.244449` | `1.103976` | 105/104 | 0/3 | PASS |
| 28 | Linux ARM64 (Graviton2) | B2 | `high_accuracy` | ProxQP 0.8.4 | `0.076368` | `13.902858` | 182.051x | `5.204288` | `4.948327` | 105/105 | 0/0 | PASS |
| 29 | Linux ARM64 (Graviton2) | B3 | `high_accuracy` | HiGHS 1.16.1 | `0.074220` | `1000.000000` | 13473.436x | `9.508475` | `9.219935` | 105/0 | 0/249 | PASS |
| 30 | Linux ARM64 (Graviton2) | B1 | `high_accuracy` | OSQP 1.1.3 | `0.075319` | `20.517810` | 272.411x | `5.607312` | `5.124897` | 105/80 | 0/0 | PASS |

---

## Independent Verifier, CBMC Proofs & Local Checks

Because the v6.12 solver headers are private, third parties cannot re-run the solver from this repository alone. What any auditor *can* inspect and verify offline right now:

1. **Independent C11 KKT Verifier** ([`verifier/src/qp_kkt_verify.h`](verifier/src/qp_kkt_verify.h), [`verifier/src/qp_kkt_verify.c`](verifier/src/qp_kkt_verify.c)): zero-dependency C11 verifier using 106-bit Sterbenz-Neumaier double-double summation for primal residual, dual residual, and exact support-function duality gap.
2. **Independent Python KKT Verifier** ([`verifier/src/qp_io_and_verify.py`](verifier/src/qp_io_and_verify.py)): `math.fsum`-based reference KKT checker aligned with the C11 support-function duality gap.
3. **CBMC Formal Proof Harness (6/6 Proofs)** ([`verifier/cbmc/harness_qp_kkt_verify.c`](verifier/cbmc/harness_qp_kkt_verify.c)): bounded model-checking proofs covering ABI/CSC guards, non-finite rejection, primal/dual soundness, gap/sign soundness, near-equality exact support counterexamples (`S-20261205-2622`), and symbolic dyadic soundness.
4. **Dual-Script 30-Cell Agreement** ([`grade/verify_dual_agreement.py`](grade/verify_dual_agreement.py)): reproduces exact 6-decimal agreement between [`grade/score_a_final.json`](grade/score_a_final.json) and [`grade/score_b_final.json`](grade/score_b_final.json). Note that `grade/judge_codex.py` and `grade/judge_crosscheck.py` here differ from the sealed internal copies only in replacing hardcoded local default CLI paths with `Path(__file__).resolve().parent`.

Run offline verification:

```bash
./docs/core24_v612_sota/verify_local.sh
```

### Published Artifact SHA-256 Digest Table

| File | SHA-256 | Matches Sealed Archive |
|---|---|---|
| `verifier/src/qp_kkt_verify.h` | `2912937e0ba56aee6939f494bf12cb366b34842ab897714d88f90cbd7173cda7` | Exact (`S-20261216-5292`) |
| `verifier/src/qp_kkt_verify.c` | `fb7428082d60c5f977484c5ea056372220b3a83415e3591f56d5671b508c56f4` | Exact (`S-20261216-5292`) |
| `verifier/src/qp_io_and_verify.py` | `853912433017ceebdf966242c34ff9cdf5e80b363b012ef988851b19e5f74896` | Exact (`S-20261216-5292`) |
| `verifier/cbmc/harness_qp_kkt_verify.c` | `b2195621270baae00a2b93f984270a84543916ea184e9aeb4d8b9d2e300f170a` | Exact (`S-20261216-5292`) |
| `grade/LOCK-v612.md` | `ced386158223bd34370d781b286772c9c3f4f02c087ec72f8ffb01c9ae197750` | Exact (`S-20261216-5334`) |
| `grade/SEED-v612.json` | `daf7520c3b491f31d9de3248102deeb8e0ae6b70da8296919d7d72d7aa3d920a` | Exact (`S-20261216-5334`) |
| `grade/EVIDENCE.sha256` | `a10ec745aeac2410d5c582f489cda9a1f458aeb7bdbe86ed33ca3c429ea92192` | Exact (`S-20261216-5374`) |
| `grade/score_a_final.json` | `3b0ef2871c625b37a93de6bb14a063de72bc2054e21154e49c076ba676eeda77` | Exact (`S-20261216-5373`) |
| `grade/score_b_final.json` | `c04252066e0b1be8c8d272e96675d1fd1e8fec1484b6384d6323a2cdcbeb82b6` | Exact (`S-20261216-5374`) |
| `grade/verify_dual_agreement.py` | `2cfed1bf15ad80fccb5802e6a195f8c2fd8bcaedba5b2e07b6b36b2bf496497b` | Exact (`S-20261216-5374`) |

---

## Scope and What This Does Not Claim

- **Benchmark scope:** These 30/30 results apply strictly to the post-seal `osqp_benchmarks` Set 1 (`105` sparse convex QPs). They do **not** claim superiority over PIQP on the full `Maros-Meszaros 138` ill-conditioned suite at `high_accuracy` (`1e-9`).
- **Private solver source:** Because the v6.12 solver headers are not public, external readers can independently verify the verifier, CBMC proofs, dual-script grading agreement, and RFC 3161 hash chain, but cannot independently rebuild the v6.12 solver binary without access to the private archive.
- **CPU-only measurement:** The T4G GPU on the ARM64 AWS instance was idle throughout.
- **Runner metadata string note:** The frozen benchmark server printed a legacy string (`"v6.11-portable-DEV"`) in the JSONL header's `solver_version` label; actual loaded binaries were verified by `lib_sha256` across all 18 headers (`7bc898bb...` x86-64, `ec4767b4...` ARM64, built from `S-20261216-5292`).
