// SPDX-License-Identifier: MIT OR Apache-2.0
// Round trips, exact-size buffers, fail-closed widths, and an independent scalar decoder.
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#include "qc/bitpack_rev4.hpp"

namespace {
int failures = 0;
void check(bool ok, const char* what) { if (!ok) { ++failures; if (failures < 20) std::printf("FAIL %s\n", what); } }

// Written from the format description, sharing no code with the header.
std::vector<uint32_t> reference_decode(const uint8_t* in, const uint8_t* h, unsigned bw) {
  auto bit = [](const uint8_t* p, size_t i) { return uint32_t(p[i / 8] >> (i % 8)) & 1u; };
  auto slot = [&](unsigned blk, unsigned lane, unsigned s) {
    uint32_t v = 0;
    for (unsigned b = 0; b < bw; ++b) {
      const size_t pos = size_t(s) * bw + b, word = pos / 32;
      v |= bit(in + size_t(blk) * bw * 32 + (word * 8 + lane) * 4, pos % 32) << b;
    }
    return v;
  };
  std::vector<uint32_t> out(1024);
  for (unsigned i = 0; i < 32; ++i) {
    const uint8_t* f = h + i / 8 * 4;
    const uint32_t first = f[0] | uint32_t(f[1]) << 8 | uint32_t(f[2]) << 16 | uint32_t(f[3]) << 24;
    uint32_t v = first + slot(i / 8, i % 8, 0) + (bw < 32 ? uint32_t(uint64_t(h[16 + i]) << bw) : 0u);
    out[i * 32] = v;
    for (unsigned s = 1; s < 32; ++s) out[i * 32 + s] = v += slot(i / 8, i % 8, s);
  }
  return out;
}

void round_trip(const std::vector<uint32_t>& v, unsigned bw, const char* what) {
  // Heap buffers of the exact size, so AddressSanitizer sees any access past the end.
  std::unique_ptr<uint8_t[]> p(new uint8_t[qc::rev4::payload_bytes(bw)]), h(new uint8_t[qc::rev4::kHeaderBytes]);
  std::unique_ptr<uint32_t[]> out(new uint32_t[1024]);
  qc::rev4::delta_pack_1024(v.data(), p.get(), h.get(), bw);
  qc::rev4::delta_unpack_seq_1024(p.get(), out.get(), h.get(), bw);
  check(std::memcmp(out.get(), v.data(), 4096) == 0, what);
  check(reference_decode(p.get(), h.get(), bw) == v, "reference decoder agrees");
}
}  // namespace

int main() {
  std::mt19937_64 g(20261225);
  int cases = 0, tight = 0;
  for (unsigned bw = 0; bw <= 32; ++bw) {
    const uint32_t mask = bw == 32 ? 0xffffffffu : (1u << bw) - 1u;
    for (int rep = 0; rep < 24; ++rep) {
      std::vector<uint32_t> v(1024);
      uint32_t acc = rep % 3 == 0 ? 0xffffff00u : uint32_t(g());  // some start near the wrap
      for (auto& x : v) { const uint32_t r = uint32_t(g()); acc += rep % 4 == 1 ? mask : (rep % 4 == 2 && r % 7 ? 0u : r & mask); x = acc; }
      const unsigned need = qc::rev4::delta_width_1024(v.data());
      check(need <= bw, "the needed width is not above the width of the deltas");
      round_trip(v, need, "round trip at the needed width");
      round_trip(v, bw, "round trip at a larger width");
      round_trip(v, 32, "round trip at width 32");
      ++cases;
      if (need > 0) {
        std::vector<uint8_t> p(qc::rev4::payload_bytes(need), 0xA5), h(qc::rev4::kHeaderBytes, 0xA5);
        const auto p0 = p, h0 = h;
        bool threw = false;
        try { qc::rev4::delta_pack_1024(v.data(), p.data(), h.data(), need - 1); } catch (const std::invalid_argument&) { threw = true; }
        check(threw && p == p0 && h == h0, "a width that is too small is rejected before writing");
        ++tight;
      }
    }
  }
  for (int rep = 0; rep < 200; ++rep) {  // unsorted data: deltas wrap, width 32 always works
    std::vector<uint32_t> v(1024);
    for (auto& x : v) x = uint32_t(g());
    round_trip(v, 32, "unsorted data");
    v.assign(1024, uint32_t(g()));
    check(qc::rev4::delta_width_1024(v.data()) == 0, "a constant vector has width 0");
    round_trip(v, 0, "constant vector");
    const size_t blk = g() % 4, at = 256 * blk + 32 * (1 + g() % 7);  // one step, at a lane start only
    for (size_t i = at; i < 1024; ++i) v[i] += 255;
    check(qc::rev4::delta_width_1024(v.data()) == 0, "a step at a lane start fits the header alone");
    round_trip(v, 0, "step at a lane start");
    for (size_t i = at; i < 1024; ++i) v[i] += 1;
    check(qc::rev4::delta_width_1024(v.data()) == 1, "a larger step needs one more bit");
    round_trip(v, 1, "larger step");
    v.assign(1024, uint32_t(g()));
    const uint32_t step = uint32_t(g());  // between two blocks a step of any size is free
    for (size_t i = 256 * (1 + g() % 3); i < 1024; ++i) v[i] += step;
    check(qc::rev4::delta_width_1024(v.data()) == 0, "constant blocks have width 0");
    round_trip(v, 0, "constant blocks");
  }
  {  // negative control: any flipped bit in the header or payload changes the output
    std::vector<uint32_t> v(1024), out(1024);
    uint32_t acc = 7;
    for (auto& x : v) x = acc += uint32_t(g()) & 31u;
    const unsigned bw = qc::rev4::delta_width_1024(v.data());
    std::vector<uint8_t> p(qc::rev4::payload_bytes(bw)), h(qc::rev4::kHeaderBytes);
    qc::rev4::delta_pack_1024(v.data(), p.data(), h.data(), bw);
    for (size_t bit = 0; bit < (h.size() + p.size()) * 8; ++bit) {
      auto& b = bit < 8 * h.size() ? h[bit / 8] : p[bit / 8 - h.size()];
      b ^= uint8_t(1u << (bit % 8));
      qc::rev4::delta_unpack_seq_1024(p.data(), out.data(), h.data(), bw);
      check(out != v, "a flipped bit is visible in the output");
      b ^= uint8_t(1u << (bit % 8));
    }
  }
  bool threw = false;
  try { uint32_t o[1024]; uint8_t h[qc::rev4::kHeaderBytes] = {}; qc::rev4::delta_unpack_seq_1024(h, o, h, 33); } catch (const std::invalid_argument&) { threw = true; }
  check(threw, "width 33 is rejected");
  std::printf("rev4: %d vectors, %d tight-width rejections, %d failure(s)\n", cases, tight, failures);
  return failures != 0;
}
