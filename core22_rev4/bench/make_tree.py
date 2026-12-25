#!/usr/bin/env python3
"""Lay out a benchmark tree that measures Core 22 Rev 4 with the unchanged Rev 3 harness.

  python3 -I core22_rev4/bench/make_tree.py DEST

DEST must not exist. The harness, the problems, the competitor adapters and the pass criteria are
the ones of docs/core22_rev3_sota/package. Only these differ, and each edit is checked:
  * the engine headers are Rev 4; Rev 3 is kept beside them and reported as wstiger_v3;
  * build_bench.sh gets a wstiger_v4 target, lib_wstiger.cpp learns the revision number;
  * verify_gates.py tests wstiger_v4 and lists wstiger_v3 with the archived engines;
  * tests/test_aad.cpp is the Rev 4 test. tests/test_negative_controls.cpp comes from the repository:
    it no longer calls AD::owner_addr(), which Rev 4 no longer has since Rev 4.2.
  * on x86-64 the FMA divergence control is built with -mfma. Rev 3's control cannot fire there.
The Rev 3 manifest does not describe this tree, so it is left out: run Gate 6 with --allow-unfrozen.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PKG = os.path.join(REPO, "docs", "core22_rev3_sota", "package")


def edit(path, pairs):
    s = open(path).read()
    for old, new in pairs:
        if s.count(old) != 1:
            sys.exit(f"{path}: expected exactly one '{old[:60]}', found {s.count(old)}")
        s = s.replace(old, new)
    open(path, "w").write(s)


def main():
    if len(sys.argv) != 2 or os.path.exists(sys.argv[1]):
        sys.exit(__doc__)
    d = sys.argv[1]
    shutil.copytree(PKG, d, ignore=shutil.ignore_patterns("build"))
    os.remove(os.path.join(d, "frozen_core22_v3_sha256.txt"))
    inc = os.path.join(d, "wstiger-cpp-kernels", "core22_aad", "include", "qc")
    old = os.path.join(d, "bench_sota", "ref", "qc_v3", "qc")
    os.makedirs(old)
    shutil.copy2(os.path.join(inc, "aad.hpp"), old)
    shutil.copy2(os.path.join(REPO, "core22_rev4", "include", "qc", "aad.hpp"), inc)
    for t in (("core22_rev4", "tests", "test_aad.cpp"), ("tests", "test_negative_controls.cpp")):
        shutil.copy2(os.path.join(REPO, *t), os.path.join(d, "wstiger-cpp-kernels", "tests"))
    edit(os.path.join(d, "bench_sota", "src", "lib_wstiger.cpp"), [
        ('  const char* ver = "core22-layout-rev3";\n',
         '  const char* ver = "core22-layout-rev3";\n#elif QC_AAD_LAYOUT_REVISION == 4 && QC_AAD_LAYOUT_PATCH == 4\n  const char* ver = "core22-layout-rev4.4";\n')])
    edit(os.path.join(d, "scripts", "build_bench.sh"), [
        ('ALL="wstiger_v3 ', 'ALL="wstiger_v4 wstiger_v3 '),
        ("""    wstiger_v3)
      "$CXX" $OWN "-DWS_BUILD_FLAGS=\\"$FLAGSTR\\"" -Iwstiger-cpp-kernels/core22_aad/include \\
""", """    wstiger_v4)
      "$CXX" $OWN "-DWS_BUILD_FLAGS=\\"$FLAGSTR\\"" -Iwstiger-cpp-kernels/core22_aad/include '-DWS_LIB_NAME="wstiger_v4"' \\
        $B/src/lib_wstiger.cpp -o "$exe" >"$log" 2>&1 || rc=$? ;;
    wstiger_v3)
      "$CXX" $OWN "-DWS_BUILD_FLAGS=\\"$FLAGSTR\\"" -I$B/ref/qc_v3 '-DWS_LIB_NAME="wstiger_v3"' \\
""")])
    edit(os.path.join(d, "scripts", "verify_gates.py"), [
        ('OURS = "wstiger_v3"  # Core 22 AAD, layout revision 3 (the engine under test)',
         'OURS = "wstiger_v4"  # Core 22 AAD, layout revision 4 (the engine under test)'),
        ('INFORMATIONAL = {"wstiger_v1", "wstiger_v2"}', 'INFORMATIONAL = {"wstiger_v1", "wstiger_v2", "wstiger_v3"}'),
        ("The engine under test is wstiger_v3 (Core 22 AAD, layout revision 3); wstiger_v1 and\nwstiger_v2 (archived revisions 1 and 2) are reported and never gating.",
         "The engine under test is wstiger_v4 (Core 22 AAD, layout revision 4); wstiger_v1, wstiger_v2\nand wstiger_v3 (archived revisions 1 to 3) are reported and never gating."),
        # Baseline x86-64 has no FMA instructions, so contraction alone changes nothing there and
        # the divergence control could not fire. Enable them for that one build.
        ('{"WS_FPC": "fast", ', '{"WS_FPC": "fast -mfma" if platform.machine() == "x86_64" else "fast", ')])
    print(f"wrote {d}")


if __name__ == "__main__":
    main()
