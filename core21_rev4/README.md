# Core 21 BitPack Rev 4

A smaller Delta format for sorted `u32` columns. A vector of 1,024 values takes `128 * width + 48` bytes, against `128 * width + 128` in Rev 3. Decoding is 3 to 4% slower at the median width.

| | Rev 3 | Rev 4 |
|---|---:|---:|
| Compression ratio, geometric mean over widths 1 to 20 | 3.31 | 3.61 |
| Compression ratio at width 5 | 5.33 | 5.94 |
| Compression ratio at width 1 | 15.94 | 23.14 |
| Compression ratio of a constant column | 31.75 | 83.59 |

The sizes above decide these numbers, so they are the same on any machine. They count one extra byte per vector for the width. For comparison, the sealed Rev 3 run measured 3.69 to 3.81 for TurboPFor, simdcomp, and FastPFor on the same kind of data. Rev 4 is still behind them on ratio.

## Format

A vector is 32 lanes of 32 consecutive values, in 4 blocks of 8 lanes. The decoder runs a prefix sum down each lane, so it needs the first value of all 32 lanes. Rev 3 stores them as 32 raw values and leaves the first slot of every lane empty.

Rev 4 stores the first value of each block, 4 in total. Every other lane start is a distance from there. That distance spans at most 224 deltas, so it needs at most 8 bits more than one delta. The low bits go into the empty first slot, and the 8 high bits go into the header.

| Part | Bytes | Content |
|---|---:|---|
| Header | 0 to 15 | First value of each block, 4 little-endian `u32` |
| Header | 16 to 47 | High 8 bits of the distance, one byte per lane |
| Payload | 128 x width | Same layout as Rev 3, first slots in use |

The Rev 3 decoder ignores the first slot, so Rev 4 runs it unchanged after rebuilding the lane starts. The frozen Rev 3 headers in [`docs/core21_rev3_sota/frozen_headers`](../docs/core21_rev3_sota/frozen_headers) are used as they are.

## Speed

AMD EPYC 7R13, one thread, nothing else running, GCC 13.3, `-O3 -mavx2 -mbmi -mbmi2`, 2026-12-25. Speed of Rev 4 divided by speed of Rev 3:

| Values per run | Median, widths 1 to 20 | Lowest width | Constant column |
|---:|---:|---:|---:|
| 16,384 | 0.967 | 0.958 | 1.079 |
| 65,536 | 0.959 | 0.921 | 1.077 |
| 2,097,152 | 0.964 | 0.944 | 1.136 |

Our target was a loss of at most 5% at every width. The smallest size meets it. The other two miss it at 6 of 40 widths. All 63 rows are in [`bench/results_epyc7r13_avx2.csv`](bench/results_epyc7r13_avx2.csv).

Speed depends on where the buffers lie within a memory page. The benchmark therefore reads from 32 start offsets, the same ones for both versions, and reports the median.

An earlier Rev 4 draft used a 24-byte header and reached a ratio of 3.73. It chained all 32 lane starts together and lost about 10%, so we dropped it.

## Build and test

```bash
cmake -S core21_rev4 -B build-rev4 && cmake --build build-rev4 && ctest --test-dir build-rev4 --output-on-failure
./build-rev4/bench_rev4_vs_rev3 64 20   # vectors, milliseconds per measurement
```

Add `-DCORE21_REV4_AVX2=ON` on x86-64 to build the measured configuration.

The test checks 792 random vectors over widths 0 to 32, 200 rounds of unsorted, constant, and stepped data, and 768 widths that are too small and must be rejected before anything is written. It also decodes every vector with a second decoder written from the table above, and flips every bit of one packed vector to confirm that the output changes.

## Limits

- Rev 4 has not been graded in a sealed run. The SOTA result of Rev 3 does not carry over to it.
- Speed was measured on one x86-64 machine. The NEON path passes the same tests, but its speed is not reported because the machine was busy. AVX-512 was not measured.
- A Rev 3 reader cannot read Rev 4 data.
- The decoder has no checksum. Damaged input gives wrong values, but it never reads outside the header and payload.
