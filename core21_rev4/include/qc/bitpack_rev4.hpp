// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/bitpack_rev4.hpp - Core 21 Rev 4: a smaller Delta vector for sorted u32 columns.
//
// A vector holds 1,024 values as 32 lanes (4 blocks of 8) of 32 consecutive values. Decoding runs
// a prefix sum down each lane, so every lane needs its first value. Rev 3 stores those 32 values
// raw (128 bytes) and leaves the first slot of every lane empty.
//
// Rev 4 stores the first value of each block raw. A lane's first value lies at most 224 deltas
// further on, so its distance from there needs at most 8 bits more than a delta. The low B bits
// go into the empty first slot and the 8 high bits into the header:
//
//   header (48 bytes)   4 block values, u32 | 32 bytes, one per lane
//   payload (128*B)     the Rev 3 payload, first slots in use
//
// The Rev 3 decoder ignores the first slot, so it runs unchanged once the lane starts are rebuilt.
// Vectors with B = 0 and a constant value are filled directly.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "qc/bitpack_vnext.hpp"

namespace qc::rev4 {

inline constexpr std::size_t kValues = 1024;
inline constexpr std::size_t kHeaderBytes = 48;
constexpr std::size_t payload_bytes(unsigned bw) { return std::size_t(bw) * 128; }

namespace detail {
namespace v3 = qc::vnext::detail;

template <unsigned B> constexpr std::uint32_t low_mask() {
  if constexpr (B >= 32) return 0xffffffffu;
  else return (std::uint32_t(1) << B) - 1u;
}

// First value of every lane. The main decoder keeps the vector units busy, so each operation here
// adds to the total: no step may depend on another lane.
template <unsigned B>
inline void lane_starts(const std::uint8_t* __restrict in, const std::uint8_t* __restrict header,
                        std::uint32_t* __restrict starts) {
  const std::uint8_t* const high = header + 16;
  for (unsigned blk = 0; blk < 4; ++blk) {
    const std::uint8_t* const row = in + blk * (std::size_t(B) * 32);
#if defined(QC_HAS_NEON)
    const uint32x4_t first = vld1q_dup_u32(reinterpret_cast<const std::uint32_t*>(header) + blk);
    uint32x4_t a = first, b = first;
    if constexpr (B < 32) {
      const uint16x8_t h = vmovl_u8(vld1_u8(high + 8 * blk));
      a = vaddq_u32(a, vshlq_n_u32(vmovl_u16(vget_low_u16(h)), B));
      b = vaddq_u32(b, vshlq_n_u32(vmovl_high_u16(h), B));
    }
    if constexpr (B > 0) {
      const uint32x4_t mask = vdupq_n_u32(low_mask<B>());
      const auto* r = reinterpret_cast<const std::uint32_t*>(row);
      a = vaddq_u32(a, vandq_u32(vld1q_u32(r), mask));
      b = vaddq_u32(b, vandq_u32(vld1q_u32(r + 4), mask));
    }
    vst1q_u32(starts + 8 * blk, a);
    vst1q_u32(starts + 8 * blk + 4, b);
#elif defined(QC_HAS_AVX2) || defined(QC_HAS_AVX512)
    std::int32_t first;
    std::memcpy(&first, header + 4 * blk, 4);
    __m256i s = _mm256_set1_epi32(first);
    if constexpr (B < 32) {
      const __m256i h = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(high + 8 * blk)));
      s = _mm256_add_epi32(s, _mm256_slli_epi32(h, int(B)));
    }
    if constexpr (B > 0) {
      const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
      s = _mm256_add_epi32(s, _mm256_and_si256(r, _mm256_set1_epi32(int(low_mask<B>()))));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(starts + 8 * blk), s);
#else
    std::uint32_t first, r[8] = {};
    std::memcpy(&first, header + 4 * blk, 4);
    if constexpr (B > 0) std::memcpy(r, row, 32);
    for (unsigned l = 0; l < 8; ++l) {
      std::uint32_t s = r[l] & low_mask<B>();
      if constexpr (B < 32) s += std::uint32_t(high[8 * blk + l]) << B;
      starts[8 * blk + l] = first + s;
    }
#endif
  }
}

template <unsigned B>
inline void unpack(const std::uint8_t* __restrict in, std::uint32_t* __restrict out, const std::uint8_t* __restrict header) {
  if constexpr (B == 0) {
    std::uint32_t first[4]; std::uint64_t high[4];
    std::memcpy(first, header, 16); std::memcpy(high, header + 16, 32);
    if ((high[0] | high[1] | high[2] | high[3]) == 0 && first[0] == first[1] && first[0] == first[2] && first[0] == first[3]) {
      std::fill_n(out, kValues, first[0]);
      return;
    }
  }
  alignas(64) std::uint32_t starts[32];
  lane_starts<B>(in, header, starts);
  v3::delta_unpack_u32_1024_impl<B, true>(in, out, starts);
}

template <unsigned B>
inline void pack(const std::uint32_t* __restrict orig, std::uint8_t* __restrict out, std::uint8_t* __restrict header) {
  alignas(64) std::uint32_t tr[kValues];
  std::uint32_t starts[32];
  v3::delta_prepare_u32_1024(orig, tr, starts);
  std::uint8_t h[kHeaderBytes];
  for (unsigned blk = 0; blk < 4; ++blk) {
    const std::uint32_t first = starts[8 * blk];
    std::memcpy(h + 4 * blk, &first, 4);
    for (unsigned l = 0; l < 8; ++l) {
      const std::uint32_t distance = starts[8 * blk + l] - first;
      tr[blk * 256 + l] = distance & low_mask<B>();
      if constexpr (B < 32) h[16 + 8 * blk + l] = std::uint8_t(distance >> B);
      else h[16 + 8 * blk + l] = 0;
    }
  }
  v3::pack_u32_1024_impl<B>(tr, out);
  std::memcpy(header, h, kHeaderBytes);
}

using PackFn = void (*)(const std::uint32_t*, std::uint8_t*, std::uint8_t*);
using UnpackFn = void (*)(const std::uint8_t*, std::uint32_t*, const std::uint8_t*);
template <std::size_t... B> constexpr std::array<PackFn, 33> packs(std::index_sequence<B...>) { return {&pack<unsigned(B)>...}; }
template <std::size_t... B> constexpr std::array<UnpackFn, 33> unpacks(std::index_sequence<B...>) { return {&unpack<unsigned(B)>...}; }
inline constexpr auto kPack = packs(std::make_index_sequence<33>{});
inline constexpr auto kUnpack = unpacks(std::make_index_sequence<33>{});
}  // namespace detail

// Smallest width this vector can be packed with.
inline unsigned delta_width_1024(const std::uint32_t* orig) {
  std::uint32_t max_delta = 0, max_distance = 0;
  for (std::size_t lane = 0; lane < 32; ++lane) {
    const std::uint32_t* p = orig + lane * 32;
    for (std::size_t s = 1; s < 32; ++s) max_delta = std::max(max_delta, p[s] - p[s - 1]);
    max_distance = std::max(max_distance, p[0] - orig[lane / 8 * 256]);
  }
  const unsigned d = max_delta ? 32u - unsigned(__builtin_clz(max_delta)) : 0u;
  const unsigned s = max_distance ? 32u - unsigned(__builtin_clz(max_distance)) : 0u;
  return std::max(d, s > 8 ? s - 8 : 0u);
}

// Packs 1,024 values into payload_bytes(bw) and a 48-byte header. Any input is representable at
// bw = 32. Throws when bw is too small, before writing anything.
inline void delta_pack_1024(const std::uint32_t* orig, std::uint8_t* out, std::uint8_t* header, unsigned bw) {
  if (bw > 32u) throw std::invalid_argument("bitpack_rev4: bw > 32");
  if (bw < delta_width_1024(orig)) throw std::invalid_argument("bitpack_rev4: bw is too small for this vector");
  detail::kPack[bw](orig, out, header);
}

// Restores the 1,024 values in order. Reads exactly payload_bytes(bw) and 48 header bytes.
inline void delta_unpack_seq_1024(const std::uint8_t* in, std::uint32_t* out, const std::uint8_t* header, unsigned bw) {
  if (__builtin_expect(bw > 32u, 0)) throw std::invalid_argument("bitpack_rev4: bw > 32");
  detail::kUnpack[bw](in, out, header);
}

}  // namespace qc::rev4
