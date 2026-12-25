#!/usr/bin/env bash
# wstiger-cpp-kernels Core 22 AAD (layout revision 3) pre-lock package: (re)generate frozen_core22_v3_sha256.txt.
# Frozen = the engine repository copy, the benchmark harness and suites, the scripts, the
# competitor tarballs and their provenance, the spec, the grader and the repro script.
# Not frozen: build/, logs/, results/, holdout/, the unpacked third-party trees, LOCK.md,
# REPORT.ko.md, DONE and the manifest itself.
# Run this only BEFORE locking; after the lock the manifest must not change.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
{
  printf '%s\n' GROUND_TRUTH_SPEC.md grade_core22_lock.py run_repro_grade.sh third_party/PROVENANCE.md
  find wstiger-cpp-kernels bench_sota scripts -type f ! -name '.DS_Store' ! -name '*.pyc' ! -path '*/__pycache__/*'
  find third_party/_tarballs -type f -name '*.tar.gz'
} | LC_ALL=C sort -u | while IFS= read -r f; do
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$f"; else shasum -a 256 "$f"; fi
done > frozen_core22_v3_sha256.txt
echo "frozen_core22_v3_sha256.txt: $(grep -c . frozen_core22_v3_sha256.txt) files"
