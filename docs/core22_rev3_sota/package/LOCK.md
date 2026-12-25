# LOCK — wstiger-cpp-kernels Core 22 AAD (layout revision 3) pre-lock package

- `locked_at_utc`: `2026-12-07T06:12:33Z`
- `earliest_holdout_utc`: `2026-12-08T06:12:33Z` (or earlier only with `--directive-18-waive-24h`, see `GROUND_TRUTH_SPEC.md` section 6.2)
- `manifest_file`: `frozen_core22_v3_sha256.txt`
- `manifest_sha256`: `57f1185effe6617d462c690512eaa17ab35bb1784485462617a1d44bc84547b7`
- `manifest_count`: `72`
- `holdout_executed`: `false`
- `SOTA` = `not_met`
- `dev_ext_acceptance`: `not_met` (lock-time run: 12 of 14 kinds met the Gate 5 criterion; the previous run of the identical engine: 13 of 14)
- `locked_by`: `claude-opus-5-5` (Anthropic), session `kantukan-core22-v3-opus`
- `prior_attempt`: layout revision 2 (`S-20261206-3044` / `S-20261206-3067`), directive-18 attempt 1 MISS `S-20261207-3378`; static audit `S-20261207-3366` (3 grader defects, fixed here)
- `holdout_grader`: must be non-Anthropic (Codex / Gemini / a person); a NEW unseen holdout is required (the attempt-1 holdout is never re-graded)

## What is locked

Every file listed in `frozen_core22_v3_sha256.txt` (72 files, `shasum -a 256 -c` exit 0 at lock
time): the engine repository copy (`wstiger-cpp-kernels/`), the benchmark harness and suites
(`bench_sota/`, including the archived revision-1 and revision-2 headers in `bench_sota/ref/`),
the build / gate / setup scripts (`scripts/`), the five competitor tarballs and
`third_party/PROVENANCE.md`, `GROUND_TRUTH_SPEC.md`, `grade_core22_lock.py` and
`run_repro_grade.sh`. `grade_core22_lock.py --execute-holdout` refuses unless every entry
verifies AND the SHA-256 of the manifest file and its entry count equal the two values above.

Key digests (also in the manifest):

- `wstiger-cpp-kernels/core22_aad/include/qc/aad.hpp` `9b6e3424ae4a235fe64b9d80605a9a3a419462bbb6156801ec5f5fa773aab5ff` (`QC_AAD_LAYOUT_REVISION 3`)
- `wstiger-cpp-kernels/core22_aad/include/qc/mc_asian.hpp` `5518a250aea8d143649aee802f3bb8dbd002745c35c83772562c26712d20c101` (unchanged since revision 2)
- `wstiger-cpp-kernels/tests/test_aad.cpp` `8ef9ce86097f91cc2d9730f0fdfa0e6575b0fdbc9cbaeb7c5ebd34f8f41a3842`
- `wstiger-cpp-kernels/tests/test_negative_controls.cpp` `3b26a372f1f7b9e059b926ddb9c275df46926cd771c2ed68441541c44814ec63` (byte-identical to the revision-2 lock)
- `bench_sota/include/ws/workloads.hpp` `e1334a6abf9befdd62ed9f7c7871cf900bb54ce8abd4a0bec06a73d10c998e6d` (unchanged)
- `bench_sota/include/ws/drivers.hpp` `73de2a7f9c4ea5bcd9a9b5eee0461cc477f89ece197f3812b622d71528105fcf` (unchanged)
- `bench_sota/suites/dev.json` `6c8b9e18cdf24b082afbad18b11ecd82312f76a6d69f75bc09bbef8790ef30b3` (unchanged)
- `bench_sota/suites/dev_ext.json` `6dd3de87695d0fcd977608dab6f3529aefce8cf846b7a6cded654023dbd7c9aa` (rounds 3 -> 7, reason inside)
- `bench_sota/ref/qc_v2/qc/aad.hpp` `4c0d1c8e848cd5fed22f822b88a95b581edb00e97cdbfbce31afc51e5b7f47be` (= the revision-2 locked engine)
- `scripts/verify_gates.py` `ce52c99bdc72634b8fb1abe27833f44afc5353d240953247f428162db91364f6`
- `grade_core22_lock.py` `3211fb990993253a89a57de959f233f255e9aa9eca21390671cc42c25247584e`
- `GROUND_TRUTH_SPEC.md` `ad62ff42b4ab9f0eb0d11360adebda27b670172dbaa557e2e0751ec4d0c9ddcb`

## Evidence recorded at lock time (outside the manifest)

Locked package (the manifest above):

- `results/dev/gates_dev.json` `4f597642c62cdab8eb0b77f047ac447c02eb65e14250680696ace12cb41479a9`
- `results/dev/gates_dev.log` `a83284610d077d90d0a100ef2dd32639866cf15b6d26312cfc42569e99569412`
- `results/dev_ext/gates_dev_ext.json` `501a193b39aa6c3e78fc6c03246b3e558c140b29af5f2fa5e65552c250aab5e1`
- `results/dev_ext/gates_dev_ext.log` `08861fa8145377eeca4db2122c03d134f5139a2aa08f356ec9fb054f9ff3789b`

- DEV suite, `python3 -I scripts/verify_gates.py --rebuild --json results/dev/gates_dev.json`:
  exit 0, `gates_passed=6/6`, measurement 25.74 s (load average 14.3 -> 11.6).
- DEV-EXT suite (14 kinds, 7 rounds), `--gates 1,3,4,5`: exit 1. Gates 1, 3 and 4 PASS; Gate 5
  met on 12 of 14 kinds. W4 kind 0 against `xad_fast`: 1.30x, CI95 [0.95, 1.84] (the
  revision-3 time on this problem was 1.215 ms against 0.715 ms in the previous run: a load
  spike inside the rounds widened the interval); W4 kind 2 against `xad_fast`: 1.04x,
  CI95 [0.90, 1.13]. Load average 11.6 -> 15.9. **The DEV-EXT acceptance criterion is not met.**

Same engine, package before the self-test fix (superseded only because `grade_core22_lock.py`
changed: one variable rename in its self-test; manifest `b6823aa0...`, the engine and every other
file identical):

- `results/superseded_selftest_fix/frozen_core22_v3_sha256.b6823aa0.txt` `b6823aa04eec3e9606a2e2c65e5dcfceee8f9ce3b5aedbaeeb3469f1c1b85724`
- `results/superseded_selftest_fix/gates_dev.json` `3a0c778f734ec8aa2c585b0aef3b622703a0bd914f6355586dcc38d5741d93a7` (DEV 6/6)
- `results/superseded_selftest_fix/gates_dev.log` `ceceddaccb8969f4ddeccb226d6faab151164ff57b996ec1e22b8ed3d5576285`
- `results/superseded_selftest_fix/gates_dev_ext.json` `cccc832fe88970bd4fe198c89949da4c45083368c4b591fb4f107ce65e3129cc` (DEV-EXT 13/14: W3 kind 2 vs `xad_fast` 1.01x, CI95 [0.94, 1.07])
- `results/superseded_selftest_fix/gates_dev_ext.log` `324a21674ec9370f18254a1ad8291ae24d7fd38057cb312a21ea48105462aa22`

Earlier pre-lock runs (kept, not selected away):

- `results/dev_ext/run0_gate5_dev_ext_3r_dev_engine.json` `27b2c1d0c74766e9f8a252b96b1731d5e4ada13067347f527eade39ce42a4a7d` (development engine, 3 rounds, Gate 5 only: 12/14)
- `results/dev_ext/run0_gate5_dev_ext_3r_dev_engine.log` `b686f99b9b2b2d0429c50dce67e7b09bc8aad908cc8d88e2a6f2deba86dfd9fe`
- `results/prev_engine_r3j/aad.prev_engine.hpp` `698215ef5628230045b5edc1708e47d9969ab6c7ab4d5de9fd92cb3e20bb5517` (engine one step before the locked one)
- `results/prev_engine_r3j/frozen_core22_v3_sha256.prev_engine.txt` `91cd92b201f6e70ecea6aec7a2e5bab4161271f920655d9c4d685a2e3f1d2012`
- `results/prev_engine_r3j/dev_gates_dev.json` `bf6edca8ae11917e7d69d150a0ff89d3dfc5efc73e0561dfcf8401d3baa220bd` (DEV 6/6)
- `results/prev_engine_r3j/dev_gates_dev.log` `ac91b95d18cdc8a67b22e99c2d34c47814b9f258e23699e48f4346557dc1ed95`
- `results/prev_engine_r3j/run1_gates_dev_ext_7r.json` `31da8b615a3c0108cad0a284648dfeab68eb6bbfc07b03c14dfffcb192a8a13e` (DEV-EXT 11/14, load average up to 51)
- `results/prev_engine_r3j/run1_gates_dev_ext_7r.log` `99b39a2ec3d76e3d037fa8e5293f06e03bc0c0e032f46f41e0edbdf681a64c58`
- `results/prev_engine_r3j/run2_gates_dev_ext_7r.json` `9cd899a2a0f72928a20e9d81abbbd848d51910e42041074672e602cd4d5e88de` (DEV-EXT 13/14, W1 kind 2 vs CoDiPack jlin lower bound 1.00)
- `results/prev_engine_r3j/run2_gates_dev_ext_7r.log` `9d8c81fb8de50cc6f931864ee29e97d9bec4a577d0d9148cc520ff739de5106d`

## Rules after the lock

1. No holdout before `earliest_holdout_utc`, unless the non-Anthropic auditor passes
   `--directive-18-waive-24h` (RISCON common directive 18, `S-20261206-3123`); the waiver is
   recorded in the result.
2. The holdout suite is written by the non-Anthropic auditor and is not shown to the authoring
   model in advance. It must be unseen (no DEV / DEV-EXT / FULL problem or seed) and must not be
   the attempt-1 holdout.
3. One graded run (`grade_core22_lock.py --execute-holdout ...`); its result is
   `holdout/HOLDOUT_RESULT.json`. Until that file exists, `SOTA` stays `not_met`.
4. The authoring session did not create, see or execute any holdout suite, and did not read
   the attempt-1 holdout or its run directory.
5. Whether to submit this package to an attempt-2 holdout although its DEV-EXT runs met 12 and
   13 of 14 kinds is a decision outside this session.
