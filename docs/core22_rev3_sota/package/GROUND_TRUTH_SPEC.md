# GROUND_TRUTH_SPEC — wstiger-cpp-kernels Core 22 AAD (layout revision 3)

Status at pre-lock: **`SOTA = not_met`**, **`holdout_executed: false`**.
This document fixes, before any holdout exists, what would have to be measured for the claim
below to count as met, and what counts as its refutation. It is part of the frozen manifest
(`frozen_core22_v3_sha256.txt`).

History: layout revision 2 was locked as `S-20261206-3044` / `S-20261206-3067` and its first
holdout attempt (RISCON common directive 18, attempt 1) missed (`S-20261207-3378`). The static
audit `S-20261207-3366` found three grader defects; they are fixed in this package (sections 5
and 6). Revision 3 is the engine of attempt 2; a new holdout is required (a used holdout is never
re-graded).

## 1. Claim under test

> On the same hardware, compiler and flags, `qc::aad::AD` (Core 22 AAD, `QC_AAD_LAYOUT_REVISION 3`)
> computes reverse-mode gradients (a) correctly, (b) with its handle-identity and fail-closed
> guarantees intact, (c) bit-reproducibly, (d) within a stated tape-memory bound, and
> (e) faster than every compiled open-source C++ competitor, on reverse-mode workloads it has
> not been tuned on.

The claim is **met** only if all six gates of section 5 pass on an **unseen holdout suite**
supplied and graded **once** by a **non-Anthropic** auditor, **at least 24 hours after the
lock time in `LOCK.md`**, or earlier only under the explicit RISCON directive-18 waiver
(section 6.2). Passing the DEV and DEV-EXT suites is a precondition for locking, not evidence
that the claim is met. Section 7 lists the DEV-scale measurements and their margins.

## 2. What is frozen

Every path in `frozen_core22_v3_sha256.txt`: the engine (`wstiger-cpp-kernels/core22_aad/`),
its tests, the benchmark harness (`bench_sota/`, including the archived revision-1 and
revision-2 headers in `bench_sota/ref/`), the suites, the build and gate scripts (`scripts/`),
the competitor tarballs and their provenance (`third_party/`), this file,
`grade_core22_lock.py` and `run_repro_grade.sh`. A holdout graded on anything else is void.
`LOCK.md` records the SHA-256 of the manifest file itself and its number of entries; the grader
refuses a holdout when either differs. `LOCK.md`, `REPORT.ko.md`, `DONE`, `results/` and
`build/` are outside the manifest.

## 3. Workloads and the holdout parameter space

All workloads are templates in `bench_sota/include/ws/workloads.hpp`, written once over the
number type and compiled unchanged for every library:
`F(x) = (1/B) sum_j sample(setup(x), xi_j)`, gradient `dF/dx`.
A problem is a set of `key=value` arguments; unknown keys are rejected (exit status 2).

| Workload | `kind` | Inputs `n` | Arguments (range) |
|---|---|---|---|
| **W1** path-dependent Asian options, MC pathwise Greeks | 0 arithmetic call, 1 arithmetic put, 2 geometric call, 3 floating-strike call | `2*steps + 1` | `steps` 1..1e6, `samples` (paths), `spot`, `strike`, `vol`, `rate`, `maturity`, `seed` |
| **W2** correlated multi-asset basket, CEV(1/2) local vol, Cholesky of the correlation matrix | 0 up-and-out call (smoothed barrier), 1 worst-of put (smooth min), 2 smoothed digital, 3 down-and-in put | `2K + 1 + K(K-1)/2` | `dim` K 2..512, `steps`, `samples`, `strike`, `barrier`, `eps`, `rho` 0..0.9, `maturity`, `seed` |
| **W3** coupled nonlinear ODE, explicit RK4, trajectory loss | 0 generalized Lotka-Volterra, 1 Van der Pol chain, 2 Lorenz-96 (`dim` >= 4) | `2K + K^2`, `3K + 1`, `2K` | `dim` K, `steps`, `obs_every` <= `steps`, `samples` (trajectories), `horizon`, `seed` |
| **W4** high-dimensional expression-rich objective | 0 MLP + softmax cross-entropy + Rosenbrock regularizer, 1 softmax regression + regularizer, 2 Rosenbrock/trigonometric chain | `H*I + H + C*H + C`, `C*I + C`, `dim` | `dim`, `hidden`, `classes`, `samples`, `lambda`, `seed` |

Inputs, passive data and reference constants are deterministic functions of the arguments
(`ws::make_problem`, counter-based RNG), so every executable receives the same instance; each
prints a `problem_digest` and the gates require the digests to agree.

## 4. Fairness rules

1. One compiler and one flag set for every executable, ours included:
   `-std=c++20 -O3 -ffp-contract=off -DNDEBUG` (`scripts/build_bench.sh`, mirrored by
   `bench_sota/CMakeLists.txt`). No library is patched.
2. Same problem instance, same RNG stream, same accuracy criterion for every library.
3. The timed region is the complete gradient computation of one driver call (recording,
   sweeps, gradient extraction). Results are written to disk and folded into a volatile sink.
4. Each library runs in every recording pattern it supports (`mono`, `rewind`, `checkpoint`,
   CppAD `replay` / `replay_opt`); the comparison uses **its best valid mode** per problem.
   A mode is skipped only if listed in the suite's `skip_modes` with a stated reason.
5. Timing: `warmup` untimed calls, then `reps` timed calls per executable invocation; the
   per-invocation statistic is the minimum; invocations of all libraries are interleaved over
   `rounds` rounds with a rotating start.
6. A competitor configuration whose gradient fails the accuracy criterion is excluded from the
   speed comparison and reported by name; it is never counted as beaten.
7. Enzyme: no Enzyme number may be reported unless `ws_bench_enzyme` was actually built with
   the Enzyme plugin on the grading host (`scripts/setup_enzyme_linux.sh`). If built, it is a
   gating competitor like the others.

## 5. The six gates (pass criteria)

Computed by `scripts/verify_gates.py --suite <suite.json>`; exit status 0 iff all six pass.

- **Gate 1 — gradient accuracy.** For every accuracy problem, the gradient of `wstiger_v3`
  (every mode) is compared with the full complex-step gradient (`h = 1e-30`) and, for W1 and W4,
  with a hand-written analytic adjoint. Every component must satisfy
  `|g - r| <= 1e-11` **or** `|g - r| <= 1e-10 * |r|`. The analytic adjoint must satisfy the same
  criterion against complex-step. For every timing problem, `|g.d - Im F(x + i h d)/h| <=
  1e-11 + 1e-10 * sum|g_i d_i|` for each of `csdir_dirs` deterministic random directions; this
  directional check is applied to **every** executable (ours, the archived engines and every
  competitor configuration in every mode it runs in Gate 5). A competitor configuration that
  fails it on any problem (accuracy or timing size) is excluded from Gate 5 and named.
  All executables must report the same `problem_digest`.
- **Gate 2 — handle safety and negative controls.** `test_aad` and the unmodified
  `test_negative_controls` exit 0 (stale, rewound, cleared, reused-slot, foreign-tape,
  destroyed-tape, no-tape and tampered handles and marks throw `std::logic_error`; index limits
  throw `std::overflow_error`; a rejected operation leaves node/entry counts, identities,
  adjoints, capacities and buffer addresses unchanged). The benchmark command line rejects
  unknown, duplicate, malformed and out-of-range arguments with status 2. The comparator
  rejects a 1e-8 relative perturbation and the gradient of a different seed.
- **Gate 3 — 0-ULP determinism and FMA divergence control.** For every accuracy and timing
  problem and every mode, the gradient bytes and the value of `wstiger_v3` built at `-O0` and at
  `-O3` (both `-ffp-contract=off`) are identical, two `-O3` runs are identical, and
  `test_aad --digest` is identical at `-O0` and `-O3`. Control: the `-ffp-contract=fast` build
  must change the gradient bits of at least one problem (so the check can see contraction) and
  the change must satisfy `max|dg| <= 1e-9 * max|g|`.
- **Gate 4 — peak tape memory.** For every timing problem: (a) live tape bytes
  `<= 12 * dependencies + 12 * nodes + 4096` in `rewind` and `mono` mode; (b) the `rewind` peak
  with all samples is `<= 1.25 x` the peak with 2 samples (pathwise memory does not grow with
  the sample count); (c) if CoDiPack is built, the `rewind` peak is `<= 1.15 x` the payload of
  CoDiPack's Jacobian linear tape for the same recording (1 byte per statement, 12 bytes per
  argument, 8 bytes per adjoint).
- **Gate 5 — same-hardware speedup vs all compiled competitors.** For every timing problem and
  every compiled competitor library configuration (at least 3 external libraries), the paired
  per-round ratio `t(competitor best mode) / t(wstiger_v3 best mode)` is bootstrapped
  (10,000 resamples, fixed seed) over the rounds; the 95 % percentile interval of its geometric
  mean must lie **entirely above 1.0**. One problem and one competitor with a lower bound
  `<= 1.0` fails the gate. In addition, **every** competitor library family compiled in Gate 6
  must keep at least one valid configuration on **every** timing problem: a family whose
  configurations were all excluded (run failure, Gate 1 gradient mismatch, no mode completing
  every round) fails the gate instead of leaving the comparison. `wstiger_v1` and `wstiger_v2`
  (archived revisions 1 and 2) are reported and not gating.
- **Gate 6 — clean build and integrity.** Every executable and test builds with
  `-Wall -Wextra -Werror` and no compiler warning in any build log (third-party translation
  units excepted, see 4.1), at least 3 external competitor libraries are compiled, and every
  file in `frozen_core22_v3_sha256.txt` matches its SHA-256.

## 6. Holdout protocol

1. **Who.** A non-Anthropic auditor (a Codex or Gemini session, or a person, not an Anthropic
   model). The authoring model must not write, see in advance, or execute the holdout.
2. **When.** Not earlier than 24 hours after `locked_at_utc` in `LOCK.md`, unless the auditor
   passes `--directive-18-waive-24h` (RISCON common directive 18, `S-20261206-3123`: SOTA grading
   need not wait 24 hours once the lock is sealed in the RISCON ledger, a static audit by a
   different model family exists and the rules are sealed first). The waiver is OFF by default,
   waives only the waiting period, and is recorded in the result together with the lock age.
3. **What the auditor supplies.** A JSON suite in the format of
   `bench_sota/suites/holdout_template.json` with an `auditor` block and **unseen** problems:
   - at least 8 timing problems covering all four workloads and at least two `kind`s of each;
   - at least 8 accuracy problems (small enough for full complex-step; `n` up to a few hundred);
   - no problem whose arguments equal a problem of `dev.json`, `dev_ext.json` or `full.json`,
     and no seed used there;
   - `rounds >= 9`, `reps >= 3`; `skip_modes` empty unless the auditor measures and states why.
   Dimensions, seeds, payoff kinds and real parameters are otherwise free within section 3.
4. **How.** On a quiet host: `scripts/setup_third_party.sh`, then
   `python3 -I grade_core22_lock.py --execute-holdout --holdout-spec <file>
   --i-am-not-anthropic-auditor --confirm-24h-lock` (or `--directive-18-waive-24h` instead of
   `--confirm-24h-lock`). The grader verifies every manifest entry, the SHA-256 of the manifest
   file and its entry count against `LOCK.md`, the 24-hour condition (or the recorded waiver), the
   auditor block and unseen-ness, refuses if a holdout result already exists, runs
   `verify_gates.py` once with a clean rebuild, and writes `holdout/HOLDOUT_RESULT.json` (suite
   SHA-256, host, lock age, waiver flag, per-gate results, verdict).
5. **Once.** The first completed run is the result. A rerun is allowed only for a documented
   infrastructure failure (build could not complete, host interrupted) and must be recorded.
6. **Verdict.** All six gates pass: `SOTA = achieved` for the measured host and competitor
   set. Any gate fails: `SOTA = not_achieved`, with the failing problems and competitors named.
   Either way the result is recorded as measured; it is not adjusted afterwards.

## 7. What the DEV evidence says (2026-12-07, Apple M2 Max, one shared machine)

- The gate runs recorded at lock time are `results/dev/gates_dev.json` (DEV suite, all six
  gates, clean rebuild) and `results/dev_ext/gates_dev_ext.json` (DEV-EXT suite, gates 1, 3, 4
  and 5, one timing problem for **every** workload kind). Their SHA-256 digests are in `LOCK.md`;
  `REPORT.ko.md` tabulates them against revisions 1 and 2 and every competitor.
- `bench_sota/suites/dev_ext.json` was raised from 3 to 7 rounds before the revision-3
  acceptance runs (with 3 rounds the 2.5 % bootstrap quantile equals the smallest round).
- Every earlier pre-lock run is kept in `results/` and disclosed in `REPORT.ko.md`: a 3-round
  DEV-EXT Gate 5 run of a development engine (12 of 14 kinds met the criterion), and, for the
  engine one step before the locked one (`results/prev_engine_r3j/`), a DEV six-gate run (6/6)
  and two 7-round DEV-EXT runs: 11 of 14 kinds while the host's load average rose to 51 on 12
  cores (W2 kind 3 vs CoDiPack jlin, W4 kinds 1 and 2 vs `xad_fast`), and 13 of 14 at load 12 to
  14 (W1 kind 2 vs CoDiPack jlin, lower bound 1.00). The locked engine adds one change to that
  engine (the counter-word room test, section "Layout revision 3" in `qc/aad.hpp`).
- The development measurements (interleaved, separate processes) put revision 3 ahead of
  revision 2 by 2 to 22 % depending on the kind. The narrowest margins are against `xad_fast`
  (XAD 2.3.0 with strong inlining and no thread-local tape) on the short-statement kinds:
  W1 kinds 0 to 3, W3 kinds 1 and 2, W4 kinds 1 and 2, typically 1.05x to 1.15x. On W4 kind 2
  most of the time is spent in the C library's sin/cos for every engine, which bounds every
  engine's speedup on that kind. A holdout drawn over these kinds may therefore still fail Gate 5
  on a busy host; this expectation is recorded here before any holdout exists.
- Revision 3 changes no accuracy, safety or determinism rule; its tests (`test_aad`, the
  unmodified `test_negative_controls`, `bench_aad` threads) and gates 1 to 4 are part of the
  lock-time runs above.
- No Enzyme measurement exists. No measurement exists on Linux, on x86-64, or with GCC.
- The full-scale suite (`full.json`) has not been run.

## 8. Not claimed

Nothing here is evidence about vector (multi-adjoint) mode, higher-order derivatives,
GPU/SIMD batch taping, checkpointing of long tapes, source-transformation tools other than the
Enzyme harness, or workloads outside section 3.
