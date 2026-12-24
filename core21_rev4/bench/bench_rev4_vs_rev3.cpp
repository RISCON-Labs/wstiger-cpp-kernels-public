// SPDX-License-Identifier: MIT OR Apache-2.0
// Decoding speed of Rev 4 against Rev 3 on random sorted columns of width 0 to 20.
// Speed depends on where input and output lie within a memory page. Both versions therefore read from
// the same 32 start offsets, and the result is the median over the offsets.
// usage: bench_rev4_vs_rev3 [vectors] [milliseconds per measurement]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "qc/bitpack_rev4.hpp"

namespace {
double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
std::uint8_t* pages(std::size_t n) { return static_cast<std::uint8_t*>(std::aligned_alloc(16384, (n + 16383) / 16384 * 16384)); }
}  // namespace

int main(int argc, char** argv) {
  const std::size_t V = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 64;
  const double budget = 1e6 * (argc > 2 ? std::atof(argv[2]) : 2.0);
  auto* src = reinterpret_cast<std::uint32_t*>(pages(V * 4096));
  auto* out = reinterpret_cast<std::uint32_t*>(pages(V * 4096));
  auto* bases = reinterpret_cast<std::uint32_t*>(pages(V * 128));
  std::uint8_t *buf = pages(V * 4096 + 4096), *head = pages(V * qc::rev4::kHeaderBytes);
  std::vector<double> all;
  std::printf("width  ratio rev3  ratio rev4  Gvalues/s rev3  Gvalues/s rev4  rev4/rev3\n");
  for (unsigned bw = 0; bw <= 20; ++bw) {
    std::mt19937_64 g(bw + 1);
    std::uint32_t acc = 5;
    for (std::size_t i = 0; i < V * 1024; ++i) src[i] = acc += std::uint32_t(g()) & ((1u << bw) - 1u);
    std::vector<double> rel, speed[2];
    for (std::size_t offset = 0; offset < 4096; offset += 128) {
      std::uint8_t* p = buf + offset;
      double best[2] = {1e300, 1e300};
      for (int v = 0; v < 2; ++v) {
        const auto decode = [&] {
          for (std::size_t i = 0; i < V; ++i) {
            if (v) qc::rev4::delta_unpack_seq_1024(p + i * bw * 128, out + i * 1024, head + i * qc::rev4::kHeaderBytes, bw);
            else qc::vnext::delta_unpack_seq_1024(p + i * bw * 128, out + i * 1024, bases + i * 32, bw);
          }
        };
        for (std::size_t i = 0; i < V; ++i) {
          if (v) qc::rev4::delta_pack_1024(src + i * 1024, p + i * bw * 128, head + i * qc::rev4::kHeaderBytes, bw);
          else qc::vnext::delta_pack_1024(src + i * 1024, p + i * bw * 128, bases + i * 32, bw);
        }
        const std::size_t loops = std::max<std::size_t>(1, 128 / V);
        for (const double begin = now(); now() - begin < budget / 32;) {
          const double t = now();
          for (std::size_t k = 0; k < loops; ++k) decode();
          best[v] = std::min(best[v], (now() - t) / double(loops * V * 1024));
        }
        if (!std::equal(src, src + V * 1024, out)) { std::printf("wrong output\n"); return 1; }
        speed[v].push_back(1.0 / best[v]);
      }
      rel.push_back(best[0] / best[1]);
    }
    if (bw) all.push_back(median(rel));
    std::printf("%5u  %10.2f  %10.2f  %14.2f  %14.2f  %9.3f\n", bw, 4096.0 / (bw * 128 + 129), 4096.0 / (bw * 128 + 49), median(speed[0]), median(speed[1]), median(rel));
  }
  std::printf("%zu vectors, widths 1 to 20: median rev4/rev3 %.3f, lowest %.3f\n", V, median(all), *std::min_element(all.begin(), all.end()));
}
