#!/usr/bin/env bash
# wstiger-cpp-kernels bench_sota: FULL-scale benchmark (bench_sota/suites/full.json: every workload
# kind, large instances, 15 rounds x 5 repeats). It runs for many minutes on one core.
#
# DO NOT run this on the development Mac Studio (local compute rule). Run it on a dedicated
# benchmark host (Mac Mini) or a Linux VM with nothing else running:
#   I_AM_ON_A_DEDICATED_BENCH_HOST=1 scripts/run_full_bench.sh [extra verify_gates.py arguments]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [ "${I_AM_ON_A_DEDICATED_BENCH_HOST:-0}" != "1" ]; then
  echo "refusing to run: set I_AM_ON_A_DEDICATED_BENCH_HOST=1 on a dedicated benchmark host" >&2
  exit 2
fi
bash scripts/setup_third_party.sh
python3 -I scripts/verify_gates.py --suite bench_sota/suites/full.json --rebuild \
  --json "build/gates_full/gates_full_$(date -u +%Y%m%dT%H%M%SZ).json" "$@"
