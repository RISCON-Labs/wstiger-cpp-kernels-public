# bench_sota — wstiger-cpp-kernels Core 22 AAD multi-baseline benchmark harness

Four reverse-mode AD workloads written once as templates (`include/ws/workloads.hpp`) and
compiled unchanged for every library; one adapter per library (`src/lib_*.cpp`); three shared
gradient drivers (`include/ws/drivers.hpp`: `mono`, `rewind`, `checkpoint`); a library-free
reference executable (`src/ws_ref.cpp`: plain-double timing, complex-step, hand-written adjoints).

```
scripts/setup_third_party.sh          # verify SHA-256 of the pinned tarballs, unpack, configure
scripts/build_bench.sh                # one compiler, one flag set, every executable -> build/bench
python3 -I scripts/verify_gates.py    # six gates on suites/dev.json
```

Every executable takes strict `key=value` arguments (unknown keys exit with status 2) and prints
one JSON line per mode:

```
build/bench/ws_bench_wstiger_v3 workload=2 kind=1 dim=12 steps=24 samples=64 seed=7 reps=5 out=/tmp/g
build/bench/ws_ref              workload=2 kind=1 dim=12 steps=24 samples=64 seed=7 modes=primal,cs out=/tmp/g
```

| Executable | Library | Modes |
|---|---|---|
| `ws_bench_wstiger_v3` | Core 22 AAD, layout revision 3 (the engine under test) | rewind, mono |
| `ws_bench_wstiger_v2` | Core 22 AAD, archived revision 2 (`ref/qc_v2`, informational) | rewind, mono |
| `ws_bench_wstiger_v1` | Core 22 AAD, archived revision 1 (`ref/qc_v1`, informational) | rewind, mono |
| `ws_bench_codipack_{jlin,jidx,plin,pidx}` | CoDiPack 3.1.3, four tape types | rewind, mono |
| `ws_bench_xad`, `ws_bench_xad_fast` | XAD 2.3.0, default / strong-inline + no-thread-local | rewind, mono |
| `ws_bench_adept` | Adept 2.1.3 | mono, checkpoint |
| `ws_bench_stanmath` | Stan Math 5.4.0 | rewind (nested autodiff), mono |
| `ws_bench_cppad` | CppAD 20260000.0 | mono, checkpoint, replay, replay_opt |
| `ws_bench_enzyme` | Enzyme (only with `-DENABLE_ENZYME=ON`; never built on the authoring host) | reverse |

Suites: `suites/dev.json` (DEV gate), `suites/dev_ext.json` (every workload kind, 7 rounds;
revision-3 pre-lock acceptance with `--gates 1,3,4,5`), `suites/full.json` (dedicated host only, `scripts/run_full_bench.sh`),
`suites/holdout_template.json` (format for the non-Anthropic auditor). Pass criteria:
`GROUND_TRUTH_SPEC.md`. Provenance of the competitors: `third_party/PROVENANCE.md`.
