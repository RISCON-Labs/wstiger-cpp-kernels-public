// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/bitpack_vnext.hpp - Core 21 vNext (Rev 2) unified 1024-value SIMD columnar bit-packing,
// fused FOR+unpack, fused Delta+unpack (transposed & 8x8/2x4x4 in-register transposed sequential),
// and fused register-resident compressed scan kernels (zero-branch NEON vpadd / AVX2 movemask filter
// & filtered count+sum).
//
// Zero external dependencies (pure C++20 + standard arch intrinsics behind #ifdef,
// with bit-identical portable ISO C++20 scalar fallback).
//
// Unified Cross-Platform Binary Format (1024 values = 4 blocks x 256 values, 32B SIMD slots):
//   - uint8_t  (W=8):  32-lane vertical x 8 slots  (32B/slot, 256 vals/blk, 4 blks = 1024)
//   - uint16_t (W=16): 16-lane vertical x 16 slots (32B/slot, 256 vals/blk, 4 blks = 1024)
//   - uint32_t (W=32):  8-lane vertical x 32 slots (32B/slot, 256 vals/blk, 4 blks = 1024)
//   - uint64_t (W=64):  4-lane vertical x 64 slots (32B/slot, 256 vals/blk, 4 blks = 1024)
//
// Every packed 1024-value vector occupies EXACTLY (1024 * B / 8) = 128 * B bytes (zero padding,
// identical compression ratio to CWI FastLanes, 100% binary identical across ARM64, x86-64, scalar).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if !defined(QC_FORCE_SCALAR)
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define QC_HAS_NEON 1
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#include <immintrin.h>
#define QC_HAS_AVX512 1
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#define QC_HAS_AVX2 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#define QC_HAS_SSE2 1
#endif
#endif

namespace qc::vnext {

using std::size_t;
using std::uint8_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;

inline constexpr size_t kVec = 1024;
inline constexpr size_t kBlk = 256;
inline constexpr size_t kBlksPerVec = 4;

template <size_t... I, class F>
inline __attribute__((always_inline)) void static_for_impl(std::index_sequence<I...>, F&& f) {
  (f(std::integral_constant<size_t, I>{}), ...);
}
template <size_t N, class F>
inline __attribute__((always_inline)) void static_for(F&& f) {
  static_for_impl(std::make_index_sequence<N>{}, std::forward<F>(f));
}

template <class T>
inline unsigned bits_needed(T max_val) {
  if (max_val == 0) return 0u;
  if constexpr (sizeof(T) == 8) {
    return 64u - static_cast<unsigned>(__builtin_clzll(static_cast<unsigned long long>(max_val)));
  } else {
    return 32u - static_cast<unsigned>(__builtin_clz(static_cast<uint32_t>(max_val)));
  }
}

template <class T, unsigned B>
constexpr T bit_mask() {
  if constexpr (B == 0) return T(0);
  else if constexpr (B >= sizeof(T) * 8) return ~T(0);
  else return static_cast<T>((T(1) << B) - T(1));
}

inline constexpr size_t packed_bytes_1024(unsigned bw) {
  return static_cast<size_t>(bw) * 128u;
}

namespace detail {

// ============================================================================
// Portable Scalar Reference / Fallback (Exact Unified Vertical-256 Layout)
// ============================================================================
template <class T, unsigned B>
inline void pack_vert256_scalar(const T* __restrict in, T* __restrict out) {
  constexpr unsigned W = static_cast<unsigned>(sizeof(T) * 8);
  constexpr size_t L = 32 / sizeof(T);
  if constexpr (B == 0) {
    (void)in; (void)out;
    return;
  } else if constexpr (B == W) {
    std::memcpy(out, in, kBlk * sizeof(T));
    return;
  } else {
    constexpr T mask = bit_mask<T, B>();
    T acc[L] = {};
    for (unsigned k = 0; k < W; ++k) {
      const unsigned bit = k * B;
      const unsigned w = bit / W;
      const unsigned off = bit % W;
      for (size_t l = 0; l < L; ++l) {
        const T v = in[k * L + l] & mask;
        acc[l] = static_cast<T>(acc[l] | static_cast<T>(v << off));
        if (off + B >= W) {
          out[w * L + l] = acc[l];
          if (off + B > W) acc[l] = static_cast<T>(v >> (W - off));
          else acc[l] = T(0);
        }
      }
    }
  }
}

template <class T, unsigned B, bool HasBase>
inline void unpack_vert256_scalar(const T* __restrict in, T* __restrict out, T base) {
  constexpr unsigned W = static_cast<unsigned>(sizeof(T) * 8);
  constexpr size_t L = 32 / sizeof(T);
  if constexpr (B == 0) {
    (void)in;
    const T fill = HasBase ? base : T(0);
    for (size_t i = 0; i < kBlk; ++i) out[i] = fill;
    return;
  } else if constexpr (B == W) {
    if constexpr (!HasBase) {
      std::memcpy(out, in, kBlk * sizeof(T));
    } else {
      for (size_t i = 0; i < kBlk; ++i) out[i] = static_cast<T>(in[i] + base);
    }
    return;
  } else {
    constexpr T mask = bit_mask<T, B>();
    for (unsigned k = 0; k < W; ++k) {
      const unsigned bit = k * B;
      const unsigned w = bit / W;
      const unsigned off = bit % W;
      for (size_t l = 0; l < L; ++l) {
        T v = static_cast<T>(in[w * L + l] >> off);
        if (off + B > W) {
          v = static_cast<T>(v | static_cast<T>(in[(w + 1) * L + l] << (W - off)));
        }
        if (off + B != W) v = static_cast<T>(v & mask);
        if constexpr (HasBase) v = static_cast<T>(v + base);
        out[k * L + l] = v;
      }
    }
  }
}

#if defined(QC_HAS_AVX512)
// Prevents GCC from reloading a vector from memory on a second use while allowing all 32 YMM/ZMM regs (+v).
inline __attribute__((always_inline)) __m256i pin_ymm(__m256i v) {
#if defined(__GNUC__) && !defined(__clang__)
  __asm__("" : "+v"(v));
#endif
  return v;
}
inline __attribute__((always_inline)) __m512i pin_zmm(__m512i v) {
#if defined(__GNUC__) && !defined(__clang__)
  __asm__("" : "+v"(v));
#endif
  return v;
}
#elif defined(QC_HAS_AVX2)
// Prevents GCC from reloading a vector from memory on a second use (e.g., vpand [mem]).
inline __attribute__((always_inline)) __m256i pin_ymm(__m256i v) {
#if defined(__GNUC__) && !defined(__clang__)
  __asm__("" : "+x"(v));
#endif
  return v;
}
#elif defined(QC_HAS_SSE2)
inline __attribute__((always_inline)) __m128i pin_xmm(__m128i v) {
#if defined(__GNUC__) && !defined(__clang__)
  __asm__("" : "+x"(v));
#endif
  return v;
}
#endif

// ============================================================================
// UINT32_T (W=32, L=8 lanes, S=32 slots, 256 vals/block x 4 = 1024 vals)
// Pure Unified 8-Lane Vertical Format for ALL bw = 0..32!
// ============================================================================
template <unsigned B>
inline void pack_u32_1024_impl(const uint32_t* __restrict in, uint8_t* __restrict out) {
  if constexpr (B == 0) {
    (void)in; (void)out;
    return;
  } else if constexpr (B == 32) {
    std::memcpy(out, in, kVec * 4);
    return;
  } else {
    auto* out32 = reinterpret_cast<uint32_t*>(out);
#if defined(QC_HAS_NEON)
    const uint32x4_t vmask = vdupq_n_u32(bit_mask<uint32_t, B>());
    for (size_t blk = 0; blk < 4; ++blk) {
      const uint32_t* __restrict pin = in + blk * 256;
      uint32_t* __restrict pout = out32 + blk * (B * 8);
      uint32x4_t acc_a = vdupq_n_u32(0), acc_b = vdupq_n_u32(0);
      static_for<32>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 32, off = bit % 32;
        uint32x4_t va = vandq_u32(vld1q_u32(pin + k * 8), vmask);
        uint32x4_t vb = vandq_u32(vld1q_u32(pin + k * 8 + 4), vmask);
        if constexpr (off == 0) {
          acc_a = va; acc_b = vb;
        } else {
          acc_a = vorrq_u32(acc_a, vshlq_n_u32(va, off));
          acc_b = vorrq_u32(acc_b, vshlq_n_u32(vb, off));
        }
        if constexpr (off + B >= 32) {
          vst1q_u32(pout + w * 8, acc_a);
          vst1q_u32(pout + w * 8 + 4, acc_b);
          if constexpr (off + B > 32) {
            acc_a = vshrq_n_u32(va, 32 - off);
            acc_b = vshrq_n_u32(vb, 32 - off);
          } else {
            acc_a = vdupq_n_u32(0); acc_b = vdupq_n_u32(0);
          }
        }
      });
    }
#elif defined(QC_HAS_AVX2)
    const __m256i vmask = _mm256_set1_epi32(static_cast<int>(bit_mask<uint32_t, B>()));
    for (size_t blk = 0; blk < 4; ++blk) {
      const uint32_t* __restrict pin = in + blk * 256;
      uint32_t* __restrict pout = out32 + blk * (B * 8);
      __m256i acc = _mm256_setzero_si256();
      static_for<32>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 32, off = bit % 32;
        __m256i v = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + k * 8)), vmask);
        if constexpr (off == 0) acc = v;
        else acc = _mm256_or_si256(acc, _mm256_slli_epi32(v, int(off)));
        if constexpr (off + B >= 32) {
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + w * 8), acc);
          if constexpr (off + B > 32) acc = _mm256_srli_epi32(v, int(32 - off));
          else acc = _mm256_setzero_si256();
        }
      });
    }
#else
    for (size_t blk = 0; blk < 4; ++blk)
      pack_vert256_scalar<uint32_t, B>(in + blk * 256, out32 + blk * (B * 8));
#endif
  }
}

template <unsigned B, bool HasBase>
inline void unpack_u32_1024_impl(const uint8_t* __restrict in, uint32_t* __restrict out, uint32_t base) {
  if constexpr (B == 0) {
    (void)in;
    const uint32_t fill = HasBase ? base : 0u;
#if defined(QC_HAS_NEON)
    const uint32x4_t vf = vdupq_n_u32(fill);
    for (size_t i = 0; i < kVec; i += 16) {
      vst1q_u32(out + i + 0, vf); vst1q_u32(out + i + 4, vf);
      vst1q_u32(out + i + 8, vf); vst1q_u32(out + i + 12, vf);
    }
#elif defined(QC_HAS_AVX512)
    const __m512i vf = _mm512_set1_epi32(static_cast<int>(fill));
    for (size_t i = 0; i < kVec; i += 64) {
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i + 0), vf);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i + 16), vf);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i + 32), vf);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i + 48), vf);
    }
#elif defined(QC_HAS_AVX2)
    const __m256i vf = _mm256_set1_epi32(static_cast<int>(fill));
    for (size_t i = 0; i < kVec; i += 32) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 0), vf);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 8), vf);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 16), vf);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 24), vf);
    }
#elif defined(QC_HAS_SSE2)
    const __m128i vf = _mm_set1_epi32(static_cast<int>(fill));
    for (size_t i = 0; i < kVec; i += 16) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 0), vf);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 4), vf);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 8), vf);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 12), vf);
    }
#else
    for (size_t i = 0; i < kVec; ++i) out[i] = fill;
#endif
    return;
  } else if constexpr (B == 32) {
    const auto* in32 = reinterpret_cast<const uint32_t*>(in);
#if defined(QC_HAS_NEON)
    const uint32x4_t vb = vdupq_n_u32(base);
    for (size_t i = 0; i < kVec; i += 16) {
      uint32x4_t a = vld1q_u32(in32 + i + 0), b = vld1q_u32(in32 + i + 4);
      uint32x4_t c = vld1q_u32(in32 + i + 8), d = vld1q_u32(in32 + i + 12);
      if constexpr (HasBase) {
        a = vaddq_u32(a, vb); b = vaddq_u32(b, vb);
        c = vaddq_u32(c, vb); d = vaddq_u32(d, vb);
      }
      vst1q_u32(out + i + 0, a); vst1q_u32(out + i + 4, b);
      vst1q_u32(out + i + 8, c); vst1q_u32(out + i + 12, d);
    }
#elif defined(QC_HAS_AVX512)
    const __m512i vb = _mm512_set1_epi32(static_cast<int>(base));
    for (size_t i = 0; i < kVec; i += 64) {
      __m512i a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(in32 + i + 0));
      __m512i b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(in32 + i + 16));
      __m512i c = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(in32 + i + 32));
      __m512i d = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(in32 + i + 48));
      if constexpr (HasBase) {
        a = _mm512_add_epi32(a, vb); b = _mm512_add_epi32(b, vb);
        c = _mm512_add_epi32(c, vb); d = _mm512_add_epi32(d, vb);
      }
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i + 0), a);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i + 16), b);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i + 32), c);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i + 48), d);
    }
#elif defined(QC_HAS_AVX2)
    const __m256i vb = _mm256_set1_epi32(static_cast<int>(base));
    for (size_t i = 0; i < kVec; i += 32) {
      __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in32 + i + 0));
      __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in32 + i + 8));
      __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in32 + i + 16));
      __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in32 + i + 24));
      if constexpr (HasBase) {
        a = _mm256_add_epi32(a, vb); b = _mm256_add_epi32(b, vb);
        c = _mm256_add_epi32(c, vb); d = _mm256_add_epi32(d, vb);
      }
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 0), a);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 8), b);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 16), c);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 24), d);
    }
#elif defined(QC_HAS_SSE2)
    const __m128i vb = _mm_set1_epi32(static_cast<int>(base));
    for (size_t i = 0; i < kVec; i += 16) {
      __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in32 + i + 0));
      __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in32 + i + 4));
      __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in32 + i + 8));
      __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in32 + i + 12));
      if constexpr (HasBase) {
        a = _mm_add_epi32(a, vb); b = _mm_add_epi32(b, vb);
        c = _mm_add_epi32(c, vb); d = _mm_add_epi32(d, vb);
      }
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 0), a);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 4), b);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 8), c);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i + 12), d);
    }
#else
    if constexpr (!HasBase) std::memcpy(out, in, kVec * 4);
    else { for (size_t i = 0; i < kVec; ++i) out[i] = in32[i] + base; }
#endif
    return;
  } else {
    const auto* in32 = reinterpret_cast<const uint32_t*>(in);
    constexpr uint32_t kMask = bit_mask<uint32_t, B>();
#if defined(QC_HAS_NEON)
    const uint32x4_t vmask = vdupq_n_u32(kMask);
    const uint32x4_t vbase = vdupq_n_u32(base);
    // Clean single-block 8-lane loop (2x NEON = ldp/stp pairs, compact loop body fits L1I/loop-buffer
    // on both Apple P-core & E-core, zero spills, 100% contiguous 32B stores!)
    for (size_t blk = 0; blk < 4; ++blk) {
      const uint32_t* __restrict pin = in32 + blk * (B * 8);
      uint32_t* __restrict pout = out + blk * 256;
      uint32x4_t w0a = vld1q_u32(pin), w0b = vld1q_u32(pin + 4);
      static_for<32>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 32, off = bit % 32;
        uint32x4_t ra, rb;
        if constexpr (off == 0) {
          if constexpr (k > 0) {
            w0a = vld1q_u32(pin + w * 8); w0b = vld1q_u32(pin + w * 8 + 4);
          }
          ra = vandq_u32(w0a, vmask); rb = vandq_u32(w0b, vmask);
        } else if constexpr (off + B < 32) {
          ra = vandq_u32(vshrq_n_u32(w0a, off), vmask);
          rb = vandq_u32(vshrq_n_u32(w0b, off), vmask);
        } else if constexpr (off + B == 32) {
          ra = vshrq_n_u32(w0a, off);
          rb = vshrq_n_u32(w0b, off);
        } else {
          uint32x4_t w1a = vld1q_u32(pin + (w + 1) * 8);
          uint32x4_t w1b = vld1q_u32(pin + (w + 1) * 8 + 4);
          ra = vsraq_n_u32(vandq_u32(vshlq_n_u32(w1a, 32 - off), vmask), w0a, off);
          rb = vsraq_n_u32(vandq_u32(vshlq_n_u32(w1b, 32 - off), vmask), w0b, off);
          w0a = w1a; w0b = w1b;
        }
        if constexpr (HasBase) {
          ra = vaddq_u32(ra, vbase); rb = vaddq_u32(rb, vbase);
        }
        vst1q_u32(pout + k * 8, ra); vst1q_u32(pout + k * 8 + 4, rb);
      });
    }
#elif defined(QC_HAS_AVX512)
    // AVX-512 (F+BW+VL): 100% contiguous single-block 32B stream (zero 1KB L1D/LFB stride aliasing!)
    // + 32 YMM registers + 1-cycle vpternlogd (0xA8 = (lo|hi)&mask)!
    const __m256i vmask = _mm256_set1_epi32(static_cast<int>(kMask));
    const __m256i vbase = _mm256_set1_epi32(static_cast<int>(base));
    auto run_blk = [&](size_t blk) __attribute__((always_inline)) {
      const uint32_t* __restrict pin = in32 + blk * (B * 8);
      uint32_t* __restrict pout = out + blk * 256;
      __m256i w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin)));
      static_for<32>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 32, off = bit % 32;
        __m256i r;
        if constexpr (off == 0) {
          if constexpr (k > 0)
            w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + w * 8)));
          r = _mm256_and_si256(w0, vmask);
        } else if constexpr (off + B < 32) {
          r = _mm256_and_si256(_mm256_srli_epi32(w0, int(off)), vmask);
        } else if constexpr (off + B == 32) {
          r = _mm256_srli_epi32(w0, int(off));
        } else {
          __m256i w1 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + (w + 1) * 8)));
          r = _mm256_ternarylogic_epi32(_mm256_srli_epi32(w0, int(off)), _mm256_slli_epi32(w1, int(32 - off)), vmask, 0xA8);
          w0 = w1;
        }
        if constexpr (HasBase) r = _mm256_add_epi32(r, vbase);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + k * 8), r);
      });
    };
    if constexpr (B <= 8) {
      static_for<4>([&](auto BLK) { run_blk(BLK); });
    } else {
      for (size_t blk = 0; blk < 4; ++blk) run_blk(blk);
    }
#elif defined(QC_HAS_AVX2)
    const __m256i vmask = _mm256_set1_epi32(static_cast<int>(kMask));
    const __m256i vbase = _mm256_set1_epi32(static_cast<int>(base));
    auto run_blk = [&](size_t blk) __attribute__((always_inline)) {
      const uint32_t* __restrict pin = in32 + blk * (B * 8);
      uint32_t* __restrict pout = out + blk * 256;
      __m256i w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin)));
      static_for<32>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 32, off = bit % 32;
        __m256i r;
        if constexpr (off == 0) {
          if constexpr (k > 0)
            w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + w * 8)));
          r = _mm256_and_si256(w0, vmask);
        } else if constexpr (off + B < 32) {
          r = _mm256_and_si256(_mm256_srli_epi32(w0, int(off)), vmask);
        } else if constexpr (off + B == 32) {
          r = _mm256_srli_epi32(w0, int(off));
        } else {
          __m256i w1 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + (w + 1) * 8)));
          r = _mm256_or_si256(_mm256_srli_epi32(w0, int(off)), _mm256_slli_epi32(w1, int(32 - off)));
          r = _mm256_and_si256(r, vmask);
          w0 = w1;
        }
        if constexpr (HasBase) r = _mm256_add_epi32(r, vbase);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + k * 8), r);
      });
    };
    if constexpr (B <= 8) {
      static_for<4>([&](auto BLK) { run_blk(BLK); });
    } else {
      for (size_t blk = 0; blk < 4; ++blk) run_blk(blk);
    }
#elif defined(QC_HAS_SSE2)
    const __m128i vmask = _mm_set1_epi32(static_cast<int>(kMask));
    const __m128i vbase = _mm_set1_epi32(static_cast<int>(base));
    for (size_t blk = 0; blk < 4; ++blk) {
      const uint32_t* __restrict pin = in32 + blk * (B * 8);
      uint32_t* __restrict pout = out + blk * 256;
      __m128i w0a = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin)));
      __m128i w0b = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + 4)));
      static_for<32>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 32, off = bit % 32;
        __m128i ra, rb;
        if constexpr (off == 0) {
          if constexpr (k > 0) {
            w0a = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + w * 8)));
            w0b = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + w * 8 + 4)));
          }
          ra = _mm_and_si128(w0a, vmask); rb = _mm_and_si128(w0b, vmask);
        } else if constexpr (off + B < 32) {
          ra = _mm_and_si128(_mm_srli_epi32(w0a, int(off)), vmask);
          rb = _mm_and_si128(_mm_srli_epi32(w0b, int(off)), vmask);
        } else if constexpr (off + B == 32) {
          ra = _mm_srli_epi32(w0a, int(off)); rb = _mm_srli_epi32(w0b, int(off));
        } else {
          __m128i w1a = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + (w + 1) * 8)));
          __m128i w1b = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + (w + 1) * 8 + 4)));
          ra = _mm_and_si128(_mm_or_si128(_mm_srli_epi32(w0a, int(off)), _mm_slli_epi32(w1a, int(32 - off))), vmask);
          rb = _mm_and_si128(_mm_or_si128(_mm_srli_epi32(w0b, int(off)), _mm_slli_epi32(w1b, int(32 - off))), vmask);
          w0a = w1a; w0b = w1b;
        }
        if constexpr (HasBase) { ra = _mm_add_epi32(ra, vbase); rb = _mm_add_epi32(rb, vbase); }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + k * 8), ra);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + k * 8 + 4), rb);
      });
    }
#else
    for (size_t blk = 0; blk < 4; ++blk)
      unpack_vert256_scalar<uint32_t, B, HasBase>(in32 + blk * (B * 8), out + blk * 256, base);
#endif
  }
}

// ============================================================================
// UINT8_T (W=8, L=32 lanes, S=8 slots), UINT16_T (W=16, L=16, S=16), UINT64_T (W=64, L=4, S=64)
// Pure Unified Vertical-256 Layout across ALL bit-widths!
// ============================================================================
template <unsigned B>
inline void pack_u8_1024_impl(const uint8_t* __restrict in, uint8_t* __restrict out) {
  if constexpr (B == 0) { (void)in; (void)out; return; }
  else if constexpr (B == 8) { std::memcpy(out, in, kVec); return; }
  else {
    for (size_t blk = 0; blk < 4; ++blk)
      pack_vert256_scalar<uint8_t, B>(in + blk * 256, out + blk * (B * 32));
  }
}

template <unsigned B, bool HasBase>
inline __attribute__((always_inline)) void unpack_u8_1024_impl(const uint8_t* __restrict in, uint8_t* __restrict out, uint8_t base) {
  if constexpr (B == 0) {
    (void)in;
    const uint8_t fill = HasBase ? base : uint8_t(0);
#if defined(QC_HAS_NEON)
    const uint8x16_t vf = vdupq_n_u8(fill);
    for (size_t i = 0; i < kVec; i += 64) {
      vst1q_u8(out + i + 0, vf); vst1q_u8(out + i + 16, vf);
      vst1q_u8(out + i + 32, vf); vst1q_u8(out + i + 48, vf);
    }
#elif defined(QC_HAS_AVX512)
    const __m512i vf = _mm512_set1_epi8(static_cast<char>(fill));
    for (size_t i = 0; i < kVec; i += 64) _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i), vf);
#else
    std::memset(out, fill, kVec);
#endif
    return;
  } else if constexpr (B == 8) {
#if defined(QC_HAS_NEON)
    const uint8x16_t vb = vdupq_n_u8(base);
    for (size_t i = 0; i < kVec; i += 64) {
      uint8x16_t a = vld1q_u8(in + i + 0), b = vld1q_u8(in + i + 16);
      uint8x16_t c = vld1q_u8(in + i + 32), d = vld1q_u8(in + i + 48);
      if constexpr (HasBase) {
        a = vaddq_u8(a, vb); b = vaddq_u8(b, vb);
        c = vaddq_u8(c, vb); d = vaddq_u8(d, vb);
      }
      vst1q_u8(out + i + 0, a); vst1q_u8(out + i + 16, b);
      vst1q_u8(out + i + 32, c); vst1q_u8(out + i + 48, d);
    }
#elif defined(QC_HAS_AVX512)
    const __m512i vb = _mm512_set1_epi8(static_cast<char>(base));
    for (size_t i = 0; i < kVec; i += 64) {
      __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(in + i));
      if constexpr (HasBase) v = _mm512_add_epi8(v, vb);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i), v);
    }
#else
    if constexpr (!HasBase) std::memcpy(out, in, kVec);
    else { for (size_t i = 0; i < kVec; ++i) out[i] = static_cast<uint8_t>(in[i] + base); }
#endif
    return;
  } else {
    constexpr uint8_t kMask = bit_mask<uint8_t, B>();
#if defined(QC_HAS_NEON)
    // 2-block parallel NEON + vbslq_u8: stays strictly in caller-saved NEON regs (v0..v7, v16..v31 -> ZERO d8..d15 stack spills!)
    const uint8x16_t vmask = vdupq_n_u8(kMask);
    const uint8x16_t vbase = vdupq_n_u8(base);
    static_for<2>([&](auto PAIR) {
      constexpr size_t b0 = PAIR * 2, b1 = PAIR * 2 + 1;
      const uint8_t* __restrict p0 = in + b0 * (B * 32);
      const uint8_t* __restrict p1 = in + b1 * (B * 32);
      uint8_t* __restrict o0 = out + b0 * 256;
      uint8_t* __restrict o1 = out + b1 * 256;
      uint8x16_t w0a = vld1q_u8(p0), w0b = vld1q_u8(p0 + 16);
      uint8x16_t w0c = vld1q_u8(p1), w0d = vld1q_u8(p1 + 16);
      static_for<8>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 8, off = bit % 8;
        uint8x16_t ra, rb, rc, rd;
        if constexpr (off == 0) {
          if constexpr (k > 0) {
            w0a = vld1q_u8(p0 + w * 32); w0b = vld1q_u8(p0 + w * 32 + 16);
            w0c = vld1q_u8(p1 + w * 32); w0d = vld1q_u8(p1 + w * 32 + 16);
          }
          ra = vandq_u8(w0a, vmask); rb = vandq_u8(w0b, vmask);
          rc = vandq_u8(w0c, vmask); rd = vandq_u8(w0d, vmask);
        } else if constexpr (off + B < 8) {
          ra = vandq_u8(vshrq_n_u8(w0a, off), vmask); rb = vandq_u8(vshrq_n_u8(w0b, off), vmask);
          rc = vandq_u8(vshrq_n_u8(w0c, off), vmask); rd = vandq_u8(vshrq_n_u8(w0d, off), vmask);
        } else if constexpr (off + B == 8) {
          ra = vshrq_n_u8(w0a, off); rb = vshrq_n_u8(w0b, off);
          rc = vshrq_n_u8(w0c, off); rd = vshrq_n_u8(w0d, off);
        } else {
          constexpr uint8_t kHiMask = static_cast<uint8_t>(kMask & ~((1u << (8 - off)) - 1u));
          const uint8x16_t vhi = vdupq_n_u8(kHiMask);
          uint8x16_t w1a = vld1q_u8(p0 + (w + 1) * 32), w1b = vld1q_u8(p0 + (w + 1) * 32 + 16);
          uint8x16_t w1c = vld1q_u8(p1 + (w + 1) * 32), w1d = vld1q_u8(p1 + (w + 1) * 32 + 16);
          ra = vbslq_u8(vhi, vshlq_n_u8(w1a, 8 - off), vshrq_n_u8(w0a, off));
          rb = vbslq_u8(vhi, vshlq_n_u8(w1b, 8 - off), vshrq_n_u8(w0b, off));
          rc = vbslq_u8(vhi, vshlq_n_u8(w1c, 8 - off), vshrq_n_u8(w0c, off));
          rd = vbslq_u8(vhi, vshlq_n_u8(w1d, 8 - off), vshrq_n_u8(w0d, off));
          w0a = w1a; w0b = w1b; w0c = w1c; w0d = w1d;
        }
        if constexpr (HasBase) {
          ra = vaddq_u8(ra, vbase); rb = vaddq_u8(rb, vbase);
          rc = vaddq_u8(rc, vbase); rd = vaddq_u8(rd, vbase);
        }
        vst1q_u8(o0 + k * 32, ra); vst1q_u8(o0 + k * 32 + 16, rb);
        vst1q_u8(o1 + k * 32, rc); vst1q_u8(o1 + k * 32 + 16, rd);
      });
    });
#elif defined(QC_HAS_AVX512)
    // AVX-512 EVEX-256 2-block parallel + vpternlogd (0xEA = (lo_shift & vlo_m) | hi_masked)!
    const __m256i vmask = _mm256_set1_epi8(static_cast<char>(kMask));
    const __m256i vbase = _mm256_set1_epi8(static_cast<char>(base));
    static_for<2>([&](auto PAIR) {
      constexpr size_t b0 = PAIR * 2, b1 = PAIR * 2 + 1;
      const uint8_t* __restrict p0 = in + b0 * (B * 32);
      const uint8_t* __restrict p1 = in + b1 * (B * 32);
      uint8_t* __restrict o0 = out + b0 * 256;
      uint8_t* __restrict o1 = out + b1 * 256;
      __m256i w0a = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)));
      __m256i w0b = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)));
      static_for<8>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 8, off = bit % 8;
        __m256i ra, rb;
        if constexpr (off == 0) {
          if constexpr (k > 0) {
            w0a = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + w * 32)));
            w0b = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + w * 32)));
          }
          ra = _mm256_and_si256(w0a, vmask);
          rb = _mm256_and_si256(w0b, vmask);
        } else if constexpr (off + B <= 8) {
          ra = _mm256_and_si256(_mm256_srli_epi16(w0a, int(off)), vmask);
          rb = _mm256_and_si256(_mm256_srli_epi16(w0b, int(off)), vmask);
        } else {
          constexpr uint8_t lo_m = static_cast<uint8_t>((1u << (8 - off)) - 1u);
          constexpr uint8_t hi_m = static_cast<uint8_t>((0xFFu << (8 - off)) & kMask);
          const __m256i vlo_m = _mm256_set1_epi8(static_cast<char>(lo_m));
          const __m256i vhi_m = _mm256_set1_epi8(static_cast<char>(hi_m));
          __m256i w1a = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + (w + 1) * 32)));
          __m256i w1b = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + (w + 1) * 32)));
          __m256i hia = _mm256_and_si256(_mm256_slli_epi16(w1a, int(8 - off)), vhi_m);
          __m256i hib = _mm256_and_si256(_mm256_slli_epi16(w1b, int(8 - off)), vhi_m);
          ra = _mm256_ternarylogic_epi32(_mm256_srli_epi16(w0a, int(off)), vlo_m, hia, 0xEA);
          rb = _mm256_ternarylogic_epi32(_mm256_srli_epi16(w0b, int(off)), vlo_m, hib, 0xEA);
          w0a = w1a; w0b = w1b;
        }
        if constexpr (HasBase) {
          ra = _mm256_add_epi8(ra, vbase);
          rb = _mm256_add_epi8(rb, vbase);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o0 + k * 32), ra);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o1 + k * 32), rb);
      });
    });
#elif defined(QC_HAS_AVX2)
    // AVX2 has no native 8-bit shift: use 16-bit shifts + exact byte masks (zero cross-byte bleed!)
    const __m256i vmask = _mm256_set1_epi8(static_cast<char>(kMask));
    const __m256i vbase = _mm256_set1_epi8(static_cast<char>(base));
    static_for<4>([&](auto BLK) {
      constexpr size_t blk = BLK;
      const uint8_t* __restrict pin = in + blk * (B * 32);
      uint8_t* __restrict pout = out + blk * 256;
      __m256i w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin)));
      static_for<8>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 8, off = bit % 8;
        __m256i r;
        if constexpr (off == 0) {
          if constexpr (k > 0) w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + w * 32)));
          r = _mm256_and_si256(w0, vmask);
        } else if constexpr (off + B <= 8) {
          r = _mm256_and_si256(_mm256_srli_epi16(w0, int(off)), vmask);
        } else {
          constexpr uint8_t lo_m = static_cast<uint8_t>((1u << (8 - off)) - 1u);
          constexpr uint8_t hi_m = static_cast<uint8_t>((0xFFu << (8 - off)) & kMask);
          __m256i w1 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + (w + 1) * 32)));
          __m256i lo = _mm256_and_si256(_mm256_srli_epi16(w0, int(off)), _mm256_set1_epi8(static_cast<char>(lo_m)));
          __m256i hi = _mm256_and_si256(_mm256_slli_epi16(w1, int(8 - off)), _mm256_set1_epi8(static_cast<char>(hi_m)));
          r = _mm256_or_si256(lo, hi);
          w0 = w1;
        }
        if constexpr (HasBase) r = _mm256_add_epi8(r, vbase);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + k * 32), r);
      });
    });
#elif defined(QC_HAS_SSE2)
    const __m128i vmask = _mm_set1_epi8(static_cast<char>(kMask));
    const __m128i vbase = _mm_set1_epi8(static_cast<char>(base));
    for (size_t blk = 0; blk < 4; ++blk) {
      const uint8_t* __restrict pin = in + blk * (B * 32);
      uint8_t* __restrict pout = out + blk * 256;
      __m128i w0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin));
      __m128i w0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + 16));
      static_for<8>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 8, off = bit % 8;
        __m128i ra, rb;
        if constexpr (off == 0) {
          if constexpr (k > 0) {
            w0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + w * 32));
            w0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + w * 32 + 16));
          }
          ra = _mm_and_si128(w0a, vmask); rb = _mm_and_si128(w0b, vmask);
        } else if constexpr (off + B <= 8) {
          ra = _mm_and_si128(_mm_srli_epi16(w0a, int(off)), vmask);
          rb = _mm_and_si128(_mm_srli_epi16(w0b, int(off)), vmask);
        } else {
          constexpr uint8_t lo_m = static_cast<uint8_t>((1u << (8 - off)) - 1u);
          constexpr uint8_t hi_m = static_cast<uint8_t>((0xFFu << (8 - off)) & kMask);
          const __m128i vlo_m = _mm_set1_epi8(static_cast<char>(lo_m));
          const __m128i vhi_m = _mm_set1_epi8(static_cast<char>(hi_m));
          __m128i w1a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + (w + 1) * 32));
          __m128i w1b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + (w + 1) * 32 + 16));
          ra = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(w0a, int(off)), vlo_m),
                            _mm_and_si128(_mm_slli_epi16(w1a, int(8 - off)), vhi_m));
          rb = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(w0b, int(off)), vlo_m),
                            _mm_and_si128(_mm_slli_epi16(w1b, int(8 - off)), vhi_m));
          w0a = w1a; w0b = w1b;
        }
        if constexpr (HasBase) { ra = _mm_add_epi8(ra, vbase); rb = _mm_add_epi8(rb, vbase); }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + k * 32), ra);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + k * 32 + 16), rb);
      });
    }
#else
    for (size_t blk = 0; blk < 4; ++blk)
      unpack_vert256_scalar<uint8_t, B, HasBase>(in + blk * (B * 32), out + blk * 256, base);
#endif
  }
}

template <unsigned B>
inline void pack_u16_1024_impl(const uint16_t* __restrict in, uint8_t* __restrict out) {
  if constexpr (B == 0) { (void)in; (void)out; return; }
  else if constexpr (B == 16) { std::memcpy(out, in, kVec * 2); return; }
  else {
    auto* out16 = reinterpret_cast<uint16_t*>(out);
    for (size_t blk = 0; blk < 4; ++blk)
      pack_vert256_scalar<uint16_t, B>(in + blk * 256, out16 + blk * (B * 16));
  }
}

template <unsigned B, bool HasBase>
inline __attribute__((always_inline)) void unpack_u16_1024_impl(const uint8_t* __restrict in, uint16_t* __restrict out, uint16_t base) {
  if constexpr (B == 0) {
    (void)in;
    const uint16_t fill = HasBase ? base : uint16_t(0);
#if defined(QC_HAS_NEON)
    const uint16x8_t vf = vdupq_n_u16(fill);
    for (size_t i = 0; i < kVec; i += 32) {
      vst1q_u16(out + i + 0, vf); vst1q_u16(out + i + 8, vf);
      vst1q_u16(out + i + 16, vf); vst1q_u16(out + i + 24, vf);
    }
#elif defined(QC_HAS_AVX512)
    const __m512i vf = _mm512_set1_epi16(static_cast<short>(fill));
    for (size_t i = 0; i < kVec; i += 32) _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i), vf);
#else
    if constexpr (!HasBase) { std::memset(out, 0, kVec * 2); }
    else { for (size_t i = 0; i < kVec; ++i) out[i] = base; }
#endif
    return;
  } else if constexpr (B == 16) {
    const auto* in16 = reinterpret_cast<const uint16_t*>(in);
#if defined(QC_HAS_NEON)
    const uint16x8_t vb = vdupq_n_u16(base);
    for (size_t i = 0; i < kVec; i += 32) {
      uint16x8_t a = vld1q_u16(in16 + i + 0), b = vld1q_u16(in16 + i + 8);
      uint16x8_t c = vld1q_u16(in16 + i + 16), d = vld1q_u16(in16 + i + 24);
      if constexpr (HasBase) {
        a = vaddq_u16(a, vb); b = vaddq_u16(b, vb);
        c = vaddq_u16(c, vb); d = vaddq_u16(d, vb);
      }
      vst1q_u16(out + i + 0, a); vst1q_u16(out + i + 8, b);
      vst1q_u16(out + i + 16, c); vst1q_u16(out + i + 24, d);
    }
#elif defined(QC_HAS_AVX512)
    const __m512i vb = _mm512_set1_epi16(static_cast<short>(base));
    for (size_t i = 0; i < kVec; i += 32) {
      __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(in16 + i));
      if constexpr (HasBase) v = _mm512_add_epi16(v, vb);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i), v);
    }
#else
    if constexpr (!HasBase) std::memcpy(out, in, kVec * 2);
    else { for (size_t i = 0; i < kVec; ++i) out[i] = static_cast<uint16_t>(in16[i] + base); }
#endif
    return;
  } else {
    const auto* in16 = reinterpret_cast<const uint16_t*>(in);
    constexpr uint16_t kMask = bit_mask<uint16_t, B>();
#if defined(QC_HAS_NEON)
    const uint16x8_t vmask = vdupq_n_u16(kMask);
    const uint16x8_t vbase = vdupq_n_u16(base);
    // 2-block parallel NEON + vbslq_u16 (zero callee-saved d8..d15 spills, compact L1I footprint!)
    for (size_t pair = 0; pair < 2; ++pair) {
      const uint16_t* __restrict p0 = in16 + (pair * 2) * (B * 16);
      const uint16_t* __restrict p1 = in16 + (pair * 2 + 1) * (B * 16);
      uint16_t* __restrict o0 = out + (pair * 2) * 256;
      uint16_t* __restrict o1 = out + (pair * 2 + 1) * 256;
      uint16x8_t w0a = vld1q_u16(p0), w0b = vld1q_u16(p0 + 8);
      uint16x8_t w0c = vld1q_u16(p1), w0d = vld1q_u16(p1 + 8);
      static_for<16>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 16, off = bit % 16;
        uint16x8_t ra, rb, rc, rd;
        if constexpr (off == 0) {
          if constexpr (k > 0) {
            w0a = vld1q_u16(p0 + w * 16); w0b = vld1q_u16(p0 + w * 16 + 8);
            w0c = vld1q_u16(p1 + w * 16); w0d = vld1q_u16(p1 + w * 16 + 8);
          }
          ra = vandq_u16(w0a, vmask); rb = vandq_u16(w0b, vmask);
          rc = vandq_u16(w0c, vmask); rd = vandq_u16(w0d, vmask);
        } else if constexpr (off + B < 16) {
          ra = vandq_u16(vshrq_n_u16(w0a, off), vmask); rb = vandq_u16(vshrq_n_u16(w0b, off), vmask);
          rc = vandq_u16(vshrq_n_u16(w0c, off), vmask); rd = vandq_u16(vshrq_n_u16(w0d, off), vmask);
        } else if constexpr (off + B == 16) {
          ra = vshrq_n_u16(w0a, off); rb = vshrq_n_u16(w0b, off);
          rc = vshrq_n_u16(w0c, off); rd = vshrq_n_u16(w0d, off);
        } else {
          constexpr uint16_t kHiMask = static_cast<uint16_t>(kMask & ~((1u << (16 - off)) - 1u));
          const uint16x8_t vhi = vdupq_n_u16(kHiMask);
          uint16x8_t w1a = vld1q_u16(p0 + (w + 1) * 16), w1b = vld1q_u16(p0 + (w + 1) * 16 + 8);
          uint16x8_t w1c = vld1q_u16(p1 + (w + 1) * 16), w1d = vld1q_u16(p1 + (w + 1) * 16 + 8);
          ra = vbslq_u16(vhi, vshlq_n_u16(w1a, 16 - off), vshrq_n_u16(w0a, off));
          rb = vbslq_u16(vhi, vshlq_n_u16(w1b, 16 - off), vshrq_n_u16(w0b, off));
          rc = vbslq_u16(vhi, vshlq_n_u16(w1c, 16 - off), vshrq_n_u16(w0c, off));
          rd = vbslq_u16(vhi, vshlq_n_u16(w1d, 16 - off), vshrq_n_u16(w0d, off));
          w0a = w1a; w0b = w1b; w0c = w1c; w0d = w1d;
        }
        if constexpr (HasBase) {
          ra = vaddq_u16(ra, vbase); rb = vaddq_u16(rb, vbase);
          rc = vaddq_u16(rc, vbase); rd = vaddq_u16(rd, vbase);
        }
        vst1q_u16(o0 + k * 16, ra); vst1q_u16(o0 + k * 16 + 8, rb);
        vst1q_u16(o1 + k * 16, rc); vst1q_u16(o1 + k * 16 + 8, rd);
      });
    }
#elif defined(QC_HAS_AVX512)
    // AVX-512 EVEX-256 2-block parallel + 1-cycle vpternlogd (0xA8 = (lo|hi)&mask)!
    const __m256i vmask = _mm256_set1_epi16(static_cast<short>(kMask));
    const __m256i vbase = _mm256_set1_epi16(static_cast<short>(base));
    for (size_t pair = 0; pair < 2; ++pair) {
      const uint16_t* __restrict p0 = in16 + (pair * 2) * (B * 16);
      const uint16_t* __restrict p1 = in16 + (pair * 2 + 1) * (B * 16);
      uint16_t* __restrict o0 = out + (pair * 2) * 256;
      uint16_t* __restrict o1 = out + (pair * 2 + 1) * 256;
      __m256i w0a = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)));
      __m256i w0b = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)));
      static_for<16>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 16, off = bit % 16;
        __m256i ra, rb;
        if constexpr (off == 0) {
          if constexpr (k > 0) {
            w0a = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + w * 16)));
            w0b = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + w * 16)));
          }
          ra = _mm256_and_si256(w0a, vmask);
          rb = _mm256_and_si256(w0b, vmask);
        } else if constexpr (off + B < 16) {
          ra = _mm256_and_si256(_mm256_srli_epi16(w0a, int(off)), vmask);
          rb = _mm256_and_si256(_mm256_srli_epi16(w0b, int(off)), vmask);
        } else if constexpr (off + B == 16) {
          ra = _mm256_srli_epi16(w0a, int(off));
          rb = _mm256_srli_epi16(w0b, int(off));
        } else {
          __m256i w1a = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + (w + 1) * 16)));
          __m256i w1b = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + (w + 1) * 16)));
          ra = _mm256_ternarylogic_epi32(_mm256_srli_epi16(w0a, int(off)), _mm256_slli_epi16(w1a, int(16 - off)), vmask, 0xA8);
          rb = _mm256_ternarylogic_epi32(_mm256_srli_epi16(w0b, int(off)), _mm256_slli_epi16(w1b, int(16 - off)), vmask, 0xA8);
          w0a = w1a; w0b = w1b;
        }
        if constexpr (HasBase) {
          ra = _mm256_add_epi16(ra, vbase);
          rb = _mm256_add_epi16(rb, vbase);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o0 + k * 16), ra);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o1 + k * 16), rb);
      });
    }
#elif defined(QC_HAS_AVX2)
    const __m256i vmask = _mm256_set1_epi16(static_cast<short>(kMask));
    const __m256i vbase = _mm256_set1_epi16(static_cast<short>(base));
    for (size_t blk = 0; blk < 4; ++blk) {
      const uint16_t* __restrict pin = in16 + blk * (B * 16);
      uint16_t* __restrict pout = out + blk * 256;
      __m256i w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin)));
      static_for<16>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 16, off = bit % 16;
        __m256i r;
        if constexpr (off == 0) {
          if constexpr (k > 0) w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + w * 16)));
          r = _mm256_and_si256(w0, vmask);
        } else if constexpr (off + B < 16) {
          r = _mm256_and_si256(_mm256_srli_epi16(w0, int(off)), vmask);
        } else if constexpr (off + B == 16) {
          r = _mm256_srli_epi16(w0, int(off));
        } else {
          __m256i w1 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + (w + 1) * 16)));
          r = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi16(w0, int(off)), _mm256_slli_epi16(w1, int(16 - off))), vmask);
          w0 = w1;
        }
        if constexpr (HasBase) r = _mm256_add_epi16(r, vbase);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + k * 16), r);
      });
    }
#elif defined(QC_HAS_SSE2)
    const __m128i vmask = _mm_set1_epi16(static_cast<short>(kMask));
    const __m128i vbase = _mm_set1_epi16(static_cast<short>(base));
    for (size_t blk = 0; blk < 4; ++blk) {
      const uint16_t* __restrict pin = in16 + blk * (B * 16);
      uint16_t* __restrict pout = out + blk * 256;
      __m128i w0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin));
      __m128i w0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + 8));
      static_for<16>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 16, off = bit % 16;
        __m128i ra, rb;
        if constexpr (off == 0) {
          if constexpr (k > 0) {
            w0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + w * 16));
            w0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + w * 16 + 8));
          }
          ra = _mm_and_si128(w0a, vmask); rb = _mm_and_si128(w0b, vmask);
        } else if constexpr (off + B < 16) {
          ra = _mm_and_si128(_mm_srli_epi16(w0a, int(off)), vmask);
          rb = _mm_and_si128(_mm_srli_epi16(w0b, int(off)), vmask);
        } else if constexpr (off + B == 16) {
          ra = _mm_srli_epi16(w0a, int(off)); rb = _mm_srli_epi16(w0b, int(off));
        } else {
          __m128i w1a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + (w + 1) * 16));
          __m128i w1b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + (w + 1) * 16 + 8));
          ra = _mm_and_si128(_mm_or_si128(_mm_srli_epi16(w0a, int(off)), _mm_slli_epi16(w1a, int(16 - off))), vmask);
          rb = _mm_and_si128(_mm_or_si128(_mm_srli_epi16(w0b, int(off)), _mm_slli_epi16(w1b, int(16 - off))), vmask);
          w0a = w1a; w0b = w1b;
        }
        if constexpr (HasBase) { ra = _mm_add_epi16(ra, vbase); rb = _mm_add_epi16(rb, vbase); }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + k * 16), ra);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + k * 16 + 8), rb);
      });
    }
#else
    for (size_t blk = 0; blk < 4; ++blk)
      unpack_vert256_scalar<uint16_t, B, HasBase>(in16 + blk * (B * 16), out + blk * 256, base);
#endif
  }
}

template <unsigned B>
inline void pack_u64_1024_impl(const uint64_t* __restrict in, uint8_t* __restrict out) {
  if constexpr (B == 0) { (void)in; (void)out; return; }
  else if constexpr (B == 64) { std::memcpy(out, in, kVec * 8); return; }
  else {
    auto* out64 = reinterpret_cast<uint64_t*>(out);
    for (size_t blk = 0; blk < 4; ++blk)
      pack_vert256_scalar<uint64_t, B>(in + blk * 256, out64 + blk * (B * 4));
  }
}

template <unsigned B, bool HasBase>
inline void unpack_u64_1024_impl(const uint8_t* __restrict in, uint64_t* __restrict out, uint64_t base) {
  if constexpr (B == 0) {
    (void)in;
    const uint64_t fill = HasBase ? base : 0ull;
#if defined(QC_HAS_AVX512)
    const __m512i vf = _mm512_set1_epi64(static_cast<long long>(fill));
    for (size_t i = 0; i < kVec; i += 8) _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i), vf);
#else
    if constexpr (!HasBase) { std::memset(out, 0, kVec * 8); }
    else { for (size_t i = 0; i < kVec; ++i) out[i] = base; }
#endif
    return;
  } else if constexpr (B == 64) {
    const auto* in64 = reinterpret_cast<const uint64_t*>(in);
#if defined(QC_HAS_AVX512)
    const __m512i vb = _mm512_set1_epi64(static_cast<long long>(base));
    for (size_t i = 0; i < kVec; i += 8) {
      __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(in64 + i));
      if constexpr (HasBase) v = _mm512_add_epi64(v, vb);
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + i), v);
    }
#else
    if constexpr (!HasBase) std::memcpy(out, in, kVec * 8);
    else { for (size_t i = 0; i < kVec; ++i) out[i] = in64[i] + base; }
#endif
    return;
  } else {
    const auto* in64 = reinterpret_cast<const uint64_t*>(in);
    constexpr uint64_t kMask = bit_mask<uint64_t, B>();
#if defined(QC_HAS_NEON)
    const uint64x2_t vmask = vdupq_n_u64(kMask);
    const uint64x2_t vbase = vdupq_n_u64(base);
    for (size_t blk = 0; blk < 4; ++blk) {
      const uint64_t* __restrict pin = in64 + blk * (B * 4);
      uint64_t* __restrict pout = out + blk * 256;
      uint64x2_t w0a = vld1q_u64(pin), w0b = vld1q_u64(pin + 2);
      static_for<64>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 64, off = bit % 64;
        uint64x2_t ra, rb;
        if constexpr (off == 0) {
          if constexpr (k > 0) { w0a = vld1q_u64(pin + w * 4); w0b = vld1q_u64(pin + w * 4 + 2); }
          ra = vandq_u64(w0a, vmask); rb = vandq_u64(w0b, vmask);
        } else if constexpr (off + B < 64) {
          ra = vandq_u64(vshrq_n_u64(w0a, off), vmask); rb = vandq_u64(vshrq_n_u64(w0b, off), vmask);
        } else if constexpr (off + B == 64) {
          ra = vshrq_n_u64(w0a, off); rb = vshrq_n_u64(w0b, off);
        } else {
          uint64x2_t w1a = vld1q_u64(pin + (w + 1) * 4), w1b = vld1q_u64(pin + (w + 1) * 4 + 2);
          ra = vsraq_n_u64(vandq_u64(vshlq_n_u64(w1a, 64 - off), vmask), w0a, off);
          rb = vsraq_n_u64(vandq_u64(vshlq_n_u64(w1b, 64 - off), vmask), w0b, off);
          w0a = w1a; w0b = w1b;
        }
        if constexpr (HasBase) { ra = vaddq_u64(ra, vbase); rb = vaddq_u64(rb, vbase); }
        vst1q_u64(pout + k * 4, ra); vst1q_u64(pout + k * 4 + 2, rb);
      });
    }
#elif defined(QC_HAS_AVX512)
    // AVX-512 EVEX-256 single-block contiguous stream (zero 2KB L1D set aliasing!) + 1-cycle vpternlogq (0xA8)!
    const __m256i vmask = _mm256_set1_epi64x(static_cast<long long>(kMask));
    const __m256i vbase = _mm256_set1_epi64x(static_cast<long long>(base));
    for (size_t blk = 0; blk < 4; ++blk) {
      const uint64_t* __restrict pin = in64 + blk * (B * 4);
      uint64_t* __restrict pout = out + blk * 256;
      __m256i w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin)));
      static_for<64>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 64, off = bit % 64;
        __m256i r;
        if constexpr (off == 0) {
          if constexpr (k > 0) w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + w * 4)));
          r = _mm256_and_si256(w0, vmask);
        } else if constexpr (off + B < 64) {
          r = _mm256_and_si256(_mm256_srli_epi64(w0, int(off)), vmask);
        } else if constexpr (off + B == 64) {
          r = _mm256_srli_epi64(w0, int(off));
        } else {
          __m256i w1 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + (w + 1) * 4)));
          r = _mm256_ternarylogic_epi64(_mm256_srli_epi64(w0, int(off)), _mm256_slli_epi64(w1, int(64 - off)), vmask, 0xA8);
          w0 = w1;
        }
        if constexpr (HasBase) r = _mm256_add_epi64(r, vbase);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + k * 4), r);
      });
    }
#elif defined(QC_HAS_AVX2)
    const __m256i vmask = _mm256_set1_epi64x(static_cast<long long>(kMask));
    const __m256i vbase = _mm256_set1_epi64x(static_cast<long long>(base));
    for (size_t blk = 0; blk < 4; ++blk) {
      const uint64_t* __restrict pin = in64 + blk * (B * 4);
      uint64_t* __restrict pout = out + blk * 256;
      __m256i w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin)));
      static_for<64>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 64, off = bit % 64;
        __m256i r;
        if constexpr (off == 0) {
          if constexpr (k > 0) w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + w * 4)));
          r = _mm256_and_si256(w0, vmask);
        } else if constexpr (off + B < 64) {
          r = _mm256_and_si256(_mm256_srli_epi64(w0, int(off)), vmask);
        } else if constexpr (off + B == 64) {
          r = _mm256_srli_epi64(w0, int(off));
        } else {
          __m256i w1 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + (w + 1) * 4)));
          r = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi64(w0, int(off)), _mm256_slli_epi64(w1, int(64 - off))), vmask);
          w0 = w1;
        }
        if constexpr (HasBase) r = _mm256_add_epi64(r, vbase);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + k * 4), r);
      });
    }
#elif defined(QC_HAS_SSE2)
    const __m128i vmask = _mm_set1_epi64x(static_cast<long long>(kMask));
    const __m128i vbase = _mm_set1_epi64x(static_cast<long long>(base));
    for (size_t blk = 0; blk < 4; ++blk) {
      const uint64_t* __restrict pin = in64 + blk * (B * 4);
      uint64_t* __restrict pout = out + blk * 256;
      __m128i w0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin));
      __m128i w0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + 2));
      static_for<64>([&](auto K) {
        constexpr unsigned k = K, bit = k * B, w = bit / 64, off = bit % 64;
        __m128i ra, rb;
        if constexpr (off == 0) {
          if constexpr (k > 0) {
            w0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + w * 4));
            w0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + w * 4 + 2));
          }
          ra = _mm_and_si128(w0a, vmask); rb = _mm_and_si128(w0b, vmask);
        } else if constexpr (off + B < 64) {
          ra = _mm_and_si128(_mm_srli_epi64(w0a, int(off)), vmask);
          rb = _mm_and_si128(_mm_srli_epi64(w0b, int(off)), vmask);
        } else if constexpr (off + B == 64) {
          ra = _mm_srli_epi64(w0a, int(off)); rb = _mm_srli_epi64(w0b, int(off));
        } else {
          __m128i w1a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + (w + 1) * 4));
          __m128i w1b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + (w + 1) * 4 + 2));
          ra = _mm_and_si128(_mm_or_si128(_mm_srli_epi64(w0a, int(off)), _mm_slli_epi64(w1a, int(64 - off))), vmask);
          rb = _mm_and_si128(_mm_or_si128(_mm_srli_epi64(w0b, int(off)), _mm_slli_epi64(w1b, int(64 - off))), vmask);
          w0a = w1a; w0b = w1b;
        }
        if constexpr (HasBase) { ra = _mm_add_epi64(ra, vbase); rb = _mm_add_epi64(rb, vbase); }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + k * 4), ra);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + k * 4 + 2), rb);
      });
    }
#else
    for (size_t blk = 0; blk < 4; ++blk)
      unpack_vert256_scalar<uint64_t, B, HasBase>(in64 + blk * (B * 4), out + blk * 256, base);
#endif
  }
}

// ============================================================================
// FUSED REGISTER-RESIDENT DELTA (UINT32_T, 1024 values = 4 blocks x 8 lanes x 32 runs)
//   - Transposed decode: 1-pass register-resident unpack + prefix-sum (zero temp buffer)
//   - Sequential decode: 1-pass unpack + prefix-sum + FULL 8x8 AVX2 / 2x4x4 NEON
//     in-register transpose -> 32-byte contiguous SIMD stores (half the store traffic!)
// ============================================================================
inline unsigned delta_prepare_u32_1024(const uint32_t* __restrict orig,
                                       uint32_t* __restrict deltas_tr,
                                       uint32_t* __restrict bases32) {
  uint32_t max_d = 0;
  for (size_t blk = 0; blk < 4; ++blk) {
    const uint32_t* p = orig + blk * 256;
    uint32_t* dst = deltas_tr + blk * 256;
    for (size_t l = 0; l < 8; ++l) {
      bases32[blk * 8 + l] = p[l * 32];
      dst[0 * 8 + l] = 0u;
      for (size_t s = 1; s < 32; ++s) {
        uint32_t d = p[l * 32 + s] - p[l * 32 + s - 1];
        dst[s * 8 + l] = d;
        if (d > max_d) max_d = d;
      }
    }
  }
  return bits_needed(max_d);
}

template <unsigned B>
inline void delta_pack_u32_1024_impl(const uint32_t* __restrict orig,
                                     uint8_t* __restrict out_packed,
                                     uint32_t* __restrict bases32) {
  alignas(64) uint32_t deltas_tr[kVec];
  delta_prepare_u32_1024(orig, deltas_tr, bases32);
  pack_u32_1024_impl<B>(deltas_tr, out_packed);
}

#if defined(QC_HAS_NEON)
inline __attribute__((always_inline)) void transpose4x4_neon(
    uint32x4_t r0, uint32x4_t r1, uint32x4_t r2, uint32x4_t r3,
    uint32x4_t& c0, uint32x4_t& c1, uint32x4_t& c2, uint32x4_t& c3) {
  uint32x4_t t0 = vtrn1q_u32(r0, r1);
  uint32x4_t t1 = vtrn2q_u32(r0, r1);
  uint32x4_t t2 = vtrn1q_u32(r2, r3);
  uint32x4_t t3 = vtrn2q_u32(r2, r3);
  c0 = vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
  c1 = vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
  c2 = vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
  c3 = vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
}
// 8-slot x 4-lane transpose -> emits 4 x stp q, q (32B contiguous stores per lane!)
inline __attribute__((always_inline)) void transpose8x4_store_neon(
    const uint32x4_t b[8], uint32_t* __restrict pout, unsigned s) {
  uint32x4_t a0, a1, a2, a3, c0, c1, c2, c3;
  transpose4x4_neon(b[0], b[1], b[2], b[3], a0, a1, a2, a3);
  transpose4x4_neon(b[4], b[5], b[6], b[7], c0, c1, c2, c3);
  vst1q_u32(pout + 0 * 32 + s, a0); vst1q_u32(pout + 0 * 32 + s + 4, c0);
  vst1q_u32(pout + 1 * 32 + s, a1); vst1q_u32(pout + 1 * 32 + s + 4, c1);
  vst1q_u32(pout + 2 * 32 + s, a2); vst1q_u32(pout + 2 * 32 + s + 4, c2);
  vst1q_u32(pout + 3 * 32 + s, a3); vst1q_u32(pout + 3 * 32 + s + 4, c3);
}
#endif

#if defined(QC_HAS_AVX2)
// Full 8x8 AVX2 in-register transpose: 8 x 256-bit rows -> 8 x FULL 256-bit contiguous stores!
inline __attribute__((always_inline)) void transpose8x8_store_avx2(
    const __m256i r[8], uint32_t* __restrict pout, unsigned s) {
  __m256i t0 = _mm256_unpacklo_epi32(r[0], r[1]);
  __m256i t1 = _mm256_unpackhi_epi32(r[0], r[1]);
  __m256i t2 = _mm256_unpacklo_epi32(r[2], r[3]);
  __m256i t3 = _mm256_unpackhi_epi32(r[2], r[3]);
  __m256i t4 = _mm256_unpacklo_epi32(r[4], r[5]);
  __m256i t5 = _mm256_unpackhi_epi32(r[4], r[5]);
  __m256i t6 = _mm256_unpacklo_epi32(r[6], r[7]);
  __m256i t7 = _mm256_unpackhi_epi32(r[6], r[7]);

  __m256i q0 = _mm256_unpacklo_epi64(t0, t2);
  __m256i q1 = _mm256_unpackhi_epi64(t0, t2);
  __m256i q2 = _mm256_unpacklo_epi64(t1, t3);
  __m256i q3 = _mm256_unpackhi_epi64(t1, t3);
  __m256i q4 = _mm256_unpacklo_epi64(t4, t6);
  __m256i q5 = _mm256_unpackhi_epi64(t4, t6);
  __m256i q6 = _mm256_unpacklo_epi64(t5, t7);
  __m256i q7 = _mm256_unpackhi_epi64(t5, t7);

  _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + 0 * 32 + s), _mm256_permute2x128_si256(q0, q4, 0x20));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + 1 * 32 + s), _mm256_permute2x128_si256(q1, q5, 0x20));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + 2 * 32 + s), _mm256_permute2x128_si256(q2, q6, 0x20));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + 3 * 32 + s), _mm256_permute2x128_si256(q3, q7, 0x20));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + 4 * 32 + s), _mm256_permute2x128_si256(q0, q4, 0x31));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + 5 * 32 + s), _mm256_permute2x128_si256(q1, q5, 0x31));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + 6 * 32 + s), _mm256_permute2x128_si256(q2, q6, 0x31));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + 7 * 32 + s), _mm256_permute2x128_si256(q3, q7, 0x31));
}
#endif

#if defined(QC_HAS_SSE2)
inline __attribute__((always_inline)) void transpose4x4_store_sse2(
    __m128i r0, __m128i r1, __m128i r2, __m128i r3, uint32_t* __restrict pout, unsigned s) {
  __m128i t0 = _mm_unpacklo_epi32(r0, r1);
  __m128i t1 = _mm_unpackhi_epi32(r0, r1);
  __m128i t2 = _mm_unpacklo_epi32(r2, r3);
  __m128i t3 = _mm_unpackhi_epi32(r2, r3);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + 0 * 32 + s), _mm_unpacklo_epi64(t0, t2));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + 1 * 32 + s), _mm_unpackhi_epi64(t0, t2));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + 2 * 32 + s), _mm_unpacklo_epi64(t1, t3));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + 3 * 32 + s), _mm_unpackhi_epi64(t1, t3));
}
#endif

template <unsigned B, bool Sequential>
inline void delta_unpack_u32_1024_impl(const uint8_t* __restrict in,
                                       uint32_t* __restrict out,
                                       const uint32_t* __restrict bases32) {
#if defined(QC_HAS_NEON)
  const uint32x4_t vmask = vdupq_n_u32(bit_mask<uint32_t, B>());
  for (size_t blk = 0; blk < 4; ++blk) {
    uint32_t* __restrict pout = out + blk * 256;
    uint32x4_t acc_a = vld1q_u32(bases32 + blk * 8);
    uint32x4_t acc_b = vld1q_u32(bases32 + blk * 8 + 4);
    uint32x4_t buf_a[8], buf_b[8];
    const auto* pin32 = reinterpret_cast<const uint32_t*>(in) + blk * (B * 8);
    uint32x4_t w0a{}, w0b{};
    if constexpr (B > 0 && B < 32) {
      w0a = vld1q_u32(pin32); w0b = vld1q_u32(pin32 + 4);
    }
    static_for<32>([&](auto K) {
      constexpr unsigned k = K;
      uint32x4_t da{}, db{};
      if constexpr (k == 0 || B == 0) {
      } else if constexpr (B == 32) {
        const auto* p32 = reinterpret_cast<const uint32_t*>(in) + blk * 256 + k * 8;
        da = vld1q_u32(p32); db = vld1q_u32(p32 + 4);
      } else {
        constexpr unsigned bit = k * B, w = bit / 32, off = bit % 32;
        if constexpr (off == 0) {
          w0a = vld1q_u32(pin32 + w * 8); w0b = vld1q_u32(pin32 + w * 8 + 4);
          da = vandq_u32(w0a, vmask); db = vandq_u32(w0b, vmask);
        } else if constexpr (off + B < 32) {
          da = vandq_u32(vshrq_n_u32(w0a, off), vmask); db = vandq_u32(vshrq_n_u32(w0b, off), vmask);
        } else if constexpr (off + B == 32) {
          da = vshrq_n_u32(w0a, off); db = vshrq_n_u32(w0b, off);
        } else {
          uint32x4_t w1a = vld1q_u32(pin32 + (w + 1) * 8);
          uint32x4_t w1b = vld1q_u32(pin32 + (w + 1) * 8 + 4);
          da = vsraq_n_u32(vandq_u32(vshlq_n_u32(w1a, 32 - off), vmask), w0a, off);
          db = vsraq_n_u32(vandq_u32(vshlq_n_u32(w1b, 32 - off), vmask), w0b, off);
          w0a = w1a; w0b = w1b;
        }
      }
      if constexpr (k > 0 && B > 0) {
        acc_a = vaddq_u32(acc_a, da);
        acc_b = vaddq_u32(acc_b, db);
      }
      if constexpr (!Sequential) {
        vst1q_u32(pout + k * 8, acc_a);
        vst1q_u32(pout + k * 8 + 4, acc_b);
      } else {
        buf_a[k & 7] = acc_a;
        buf_b[k & 7] = acc_b;
        if constexpr ((k & 7) == 7) {
          constexpr unsigned s = k - 7;
          transpose8x4_store_neon(buf_a, pout, s);
          transpose8x4_store_neon(buf_b, pout + 4 * 32, s);
        }
      }
    });
  }
#elif defined(QC_HAS_AVX512)
  // AVX-512 (F+VL): 32 YMM registers (zero transpose spills!) + 1-cycle vpternlogd (0xA8)!
  const __m256i vmask = _mm256_set1_epi32(static_cast<int>(bit_mask<uint32_t, B>()));
  for (size_t blk = 0; blk < 4; ++blk) {
    uint32_t* __restrict pout = out + blk * 256;
    __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bases32 + blk * 8));
    __m256i buf[8];
    const auto* pin32 = reinterpret_cast<const uint32_t*>(in) + blk * (B * 8);
    __m256i w0{};
    if constexpr (B > 0 && B < 32) {
      w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin32)));
    }
    static_for<32>([&](auto K) {
      constexpr unsigned k = K;
      __m256i d{};
      if constexpr (k == 0 || B == 0) {
      } else if constexpr (B == 32) {
        d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + (blk * 256 + k * 8) * 4));
      } else {
        constexpr unsigned bit = k * B, w = bit / 32, off = bit % 32;
        if constexpr (off == 0) {
          w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin32 + w * 8)));
          d = _mm256_and_si256(w0, vmask);
        } else if constexpr (off + B < 32) {
          d = _mm256_and_si256(_mm256_srli_epi32(w0, int(off)), vmask);
        } else if constexpr (off + B == 32) {
          d = _mm256_srli_epi32(w0, int(off));
        } else {
          __m256i w1 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin32 + (w + 1) * 8)));
          d = _mm256_ternarylogic_epi32(_mm256_srli_epi32(w0, int(off)), _mm256_slli_epi32(w1, int(32 - off)), vmask, 0xA8);
          w0 = w1;
        }
      }
      if constexpr (k > 0 && B > 0) acc = _mm256_add_epi32(acc, d);
      if constexpr (!Sequential) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + k * 8), acc);
      } else {
        buf[k & 7] = acc;
        if constexpr ((k & 7) == 7) {
          transpose8x8_store_avx2(buf, pout, k - 7);
        }
      }
    });
  }
#elif defined(QC_HAS_AVX2)
  const __m256i vmask = _mm256_set1_epi32(static_cast<int>(bit_mask<uint32_t, B>()));
  for (size_t blk = 0; blk < 4; ++blk) {
    uint32_t* __restrict pout = out + blk * 256;
    __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bases32 + blk * 8));
    __m256i buf[8];
    const auto* pin32 = reinterpret_cast<const uint32_t*>(in) + blk * (B * 8);
    __m256i w0{};
    if constexpr (B > 0 && B < 32) {
      w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin32)));
    }
    static_for<32>([&](auto K) {
      constexpr unsigned k = K;
      __m256i d{};
      if constexpr (k == 0 || B == 0) {
      } else if constexpr (B == 32) {
        d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + (blk * 256 + k * 8) * 4));
      } else {
        constexpr unsigned bit = k * B, w = bit / 32, off = bit % 32;
        if constexpr (off == 0) {
          w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin32 + w * 8)));
          d = _mm256_and_si256(w0, vmask);
        } else if constexpr (off + B < 32) {
          d = _mm256_and_si256(_mm256_srli_epi32(w0, int(off)), vmask);
        } else if constexpr (off + B == 32) {
          d = _mm256_srli_epi32(w0, int(off));
        } else {
          __m256i w1 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin32 + (w + 1) * 8)));
          d = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(w0, int(off)), _mm256_slli_epi32(w1, int(32 - off))), vmask);
          w0 = w1;
        }
      }
      if constexpr (k > 0 && B > 0) acc = _mm256_add_epi32(acc, d);
      if constexpr (!Sequential) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(pout + k * 8), acc);
      } else {
        buf[k & 7] = acc;
        if constexpr ((k & 7) == 7) {
          transpose8x8_store_avx2(buf, pout, k - 7);
        }
      }
    });
  }
#elif defined(QC_HAS_SSE2)
  const __m128i vmask = _mm_set1_epi32(static_cast<int>(bit_mask<uint32_t, B>()));
  for (size_t blk = 0; blk < 4; ++blk) {
    uint32_t* __restrict pout = out + blk * 256;
    __m128i acc_a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bases32 + blk * 8));
    __m128i acc_b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bases32 + blk * 8 + 4));
    __m128i buf_a[4], buf_b[4];
    const auto* pin32 = reinterpret_cast<const uint32_t*>(in) + blk * (B * 8);
    __m128i w0a{}, w0b{};
    if constexpr (B > 0 && B < 32) {
      w0a = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin32)));
      w0b = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin32 + 4)));
    }
    static_for<32>([&](auto K) {
      constexpr unsigned k = K;
      __m128i da{}, db{};
      if constexpr (k == 0 || B == 0) {
      } else if constexpr (B == 32) {
        da = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + (blk * 256 + k * 8) * 4));
        db = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + (blk * 256 + k * 8 + 4) * 4));
      } else {
        constexpr unsigned bit = k * B, w = bit / 32, off = bit % 32;
        if constexpr (off == 0) {
          w0a = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin32 + w * 8)));
          w0b = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin32 + w * 8 + 4)));
          da = _mm_and_si128(w0a, vmask); db = _mm_and_si128(w0b, vmask);
        } else if constexpr (off + B < 32) {
          da = _mm_and_si128(_mm_srli_epi32(w0a, int(off)), vmask);
          db = _mm_and_si128(_mm_srli_epi32(w0b, int(off)), vmask);
        } else if constexpr (off + B == 32) {
          da = _mm_srli_epi32(w0a, int(off)); db = _mm_srli_epi32(w0b, int(off));
        } else {
          __m128i w1a = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin32 + (w + 1) * 8)));
          __m128i w1b = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin32 + (w + 1) * 8 + 4)));
          da = _mm_and_si128(_mm_or_si128(_mm_srli_epi32(w0a, int(off)), _mm_slli_epi32(w1a, int(32 - off))), vmask);
          db = _mm_and_si128(_mm_or_si128(_mm_srli_epi32(w0b, int(off)), _mm_slli_epi32(w1b, int(32 - off))), vmask);
          w0a = w1a; w0b = w1b;
        }
      }
      if constexpr (k > 0 && B > 0) { acc_a = _mm_add_epi32(acc_a, da); acc_b = _mm_add_epi32(acc_b, db); }
      if constexpr (!Sequential) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + k * 8), acc_a);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(pout + k * 8 + 4), acc_b);
      } else {
        buf_a[k & 3] = acc_a; buf_b[k & 3] = acc_b;
        if constexpr ((k & 3) == 3) {
          transpose4x4_store_sse2(buf_a[0], buf_a[1], buf_a[2], buf_a[3], pout, k - 3);
          transpose4x4_store_sse2(buf_b[0], buf_b[1], buf_b[2], buf_b[3], pout + 4 * 32, k - 3);
        }
      }
    });
  }
#else
  alignas(64) uint32_t deltas[kBlk];
  for (size_t blk = 0; blk < 4; ++blk) {
    const auto* pin32 = reinterpret_cast<const uint32_t*>(in) + blk * (B * 8);
    unpack_vert256_scalar<uint32_t, B, false>(pin32, deltas, 0u);
    uint32_t acc[8];
    for (size_t l = 0; l < 8; ++l) acc[l] = bases32[blk * 8 + l];
    uint32_t* pout = out + blk * 256;
    for (size_t s = 0; s < 32; ++s) {
      for (size_t l = 0; l < 8; ++l) {
        if (s > 0) acc[l] += deltas[s * 8 + l];
        if constexpr (Sequential) pout[l * 32 + s] = acc[l];
        else pout[s * 8 + l] = acc[l];
      }
    }
  }
#endif
}

// ============================================================================
// FUSED REGISTER-RESIDENT ANALYTICAL SCANS ON 1024-VALUE PACKED VECTORS (UINT32)
//   - Compile-time slot index K (100% zero runtime branches inside unrolled blocks!)
//   - ARM64 NEON: uzp1+vpaddq_u8 64-row parallel bitmask pack (0.33 insns/row, zero vaddvq!)
//   - x86-64 AVX2: vmovmskps 8-row bitmask pack (1 insn per 8 rows!)
// ============================================================================
template <unsigned B, class SlotOp>
inline __attribute__((always_inline)) void unpack_apply_blk256_u32(const uint32_t* __restrict pin, SlotOp&& op) {
#if defined(QC_HAS_NEON)
  if constexpr (B == 0) {
    (void)pin;
    const uint32x4_t z = vdupq_n_u32(0);
    static_for<32>([&](auto K) { op(K, z, z); });
  } else if constexpr (B == 32) {
    static_for<32>([&](auto K) { op(K, vld1q_u32(pin + K * 8), vld1q_u32(pin + K * 8 + 4)); });
  } else {
    const uint32x4_t vmask = vdupq_n_u32(bit_mask<uint32_t, B>());
    uint32x4_t w0a = vld1q_u32(pin), w0b = vld1q_u32(pin + 4);
    static_for<32>([&](auto K) {
      constexpr unsigned k = K, bit = k * B, w = bit / 32, off = bit % 32;
      uint32x4_t ra, rb;
      if constexpr (off == 0) {
        if constexpr (k > 0) { w0a = vld1q_u32(pin + w * 8); w0b = vld1q_u32(pin + w * 8 + 4); }
        ra = vandq_u32(w0a, vmask); rb = vandq_u32(w0b, vmask);
      } else if constexpr (off + B < 32) {
        ra = vandq_u32(vshrq_n_u32(w0a, off), vmask); rb = vandq_u32(vshrq_n_u32(w0b, off), vmask);
      } else if constexpr (off + B == 32) {
        ra = vshrq_n_u32(w0a, off); rb = vshrq_n_u32(w0b, off);
      } else {
        uint32x4_t w1a = vld1q_u32(pin + (w + 1) * 8), w1b = vld1q_u32(pin + (w + 1) * 8 + 4);
        ra = vsraq_n_u32(vandq_u32(vshlq_n_u32(w1a, 32 - off), vmask), w0a, off);
        rb = vsraq_n_u32(vandq_u32(vshlq_n_u32(w1b, 32 - off), vmask), w0b, off);
        w0a = w1a; w0b = w1b;
      }
      op(K, ra, rb);
    });
  }
#elif defined(QC_HAS_AVX512)
  if constexpr (B == 0) {
    (void)pin;
    const __m256i z = _mm256_setzero_si256();
    static_for<32>([&](auto K) { op(K, z); });
  } else if constexpr (B == 32) {
    static_for<32>([&](auto K) { op(K, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + K * 8))); });
  } else {
    const __m256i vmask = _mm256_set1_epi32(static_cast<int>(bit_mask<uint32_t, B>()));
    __m256i w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin)));
    static_for<32>([&](auto K) {
      constexpr unsigned k = K, bit = k * B, w = bit / 32, off = bit % 32;
      __m256i r;
      if constexpr (off == 0) {
        if constexpr (k > 0) w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + w * 8)));
        r = _mm256_and_si256(w0, vmask);
      } else if constexpr (off + B < 32) {
        r = _mm256_and_si256(_mm256_srli_epi32(w0, int(off)), vmask);
      } else if constexpr (off + B == 32) {
        r = _mm256_srli_epi32(w0, int(off));
      } else {
        __m256i w1 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + (w + 1) * 8)));
        r = _mm256_ternarylogic_epi32(_mm256_srli_epi32(w0, int(off)), _mm256_slli_epi32(w1, int(32 - off)), vmask, 0xA8);
        w0 = w1;
      }
      op(K, r);
    });
  }
#elif defined(QC_HAS_AVX2)
  if constexpr (B == 0) {
    (void)pin;
    const __m256i z = _mm256_setzero_si256();
    static_for<32>([&](auto K) { op(K, z); });
  } else if constexpr (B == 32) {
    static_for<32>([&](auto K) { op(K, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + K * 8))); });
  } else {
    const __m256i vmask = _mm256_set1_epi32(static_cast<int>(bit_mask<uint32_t, B>()));
    __m256i w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin)));
    static_for<32>([&](auto K) {
      constexpr unsigned k = K, bit = k * B, w = bit / 32, off = bit % 32;
      __m256i r;
      if constexpr (off == 0) {
        if constexpr (k > 0) w0 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + w * 8)));
        r = _mm256_and_si256(w0, vmask);
      } else if constexpr (off + B < 32) {
        r = _mm256_and_si256(_mm256_srli_epi32(w0, int(off)), vmask);
      } else if constexpr (off + B == 32) {
        r = _mm256_srli_epi32(w0, int(off));
      } else {
        __m256i w1 = pin_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pin + (w + 1) * 8)));
        r = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(w0, int(off)), _mm256_slli_epi32(w1, int(32 - off))), vmask);
        w0 = w1;
      }
      op(K, r);
    });
  }
#elif defined(QC_HAS_SSE2)
  if constexpr (B == 0) {
    (void)pin;
    const __m128i z = _mm_setzero_si128();
    static_for<32>([&](auto K) { op(K, z, z); });
  } else if constexpr (B == 32) {
    static_for<32>([&](auto K) {
      op(K, _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + K * 8)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + K * 8 + 4)));
    });
  } else {
    const __m128i vmask = _mm_set1_epi32(static_cast<int>(bit_mask<uint32_t, B>()));
    __m128i w0a = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin)));
    __m128i w0b = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + 4)));
    static_for<32>([&](auto K) {
      constexpr unsigned k = K, bit = k * B, w = bit / 32, off = bit % 32;
      __m128i ra, rb;
      if constexpr (off == 0) {
        if constexpr (k > 0) {
          w0a = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + w * 8)));
          w0b = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + w * 8 + 4)));
        }
        ra = _mm_and_si128(w0a, vmask); rb = _mm_and_si128(w0b, vmask);
      } else if constexpr (off + B < 32) {
        ra = _mm_and_si128(_mm_srli_epi32(w0a, int(off)), vmask);
        rb = _mm_and_si128(_mm_srli_epi32(w0b, int(off)), vmask);
      } else if constexpr (off + B == 32) {
        ra = _mm_srli_epi32(w0a, int(off)); rb = _mm_srli_epi32(w0b, int(off));
      } else {
        __m128i w1a = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + (w + 1) * 8)));
        __m128i w1b = pin_xmm(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pin + (w + 1) * 8 + 4)));
        ra = _mm_and_si128(_mm_or_si128(_mm_srli_epi32(w0a, int(off)), _mm_slli_epi32(w1a, int(32 - off))), vmask);
        rb = _mm_and_si128(_mm_or_si128(_mm_srli_epi32(w0b, int(off)), _mm_slli_epi32(w1b, int(32 - off))), vmask);
        w0a = w1a; w0b = w1b;
      }
      op(K, ra, rb);
    });
  }
#else
  alignas(64) uint32_t tmp[kBlk];
  unpack_vert256_scalar<uint32_t, B, false>(pin, tmp, 0u);
  static_for<32>([&](auto K) { op(K, tmp + K * 8); });
#endif
}

template <unsigned B>
inline void filter_u32_1024_impl(const uint8_t* __restrict in, uint32_t lo, uint32_t span, uint64_t* __restrict out16) {
  const auto* in32 = reinterpret_cast<const uint32_t*>(in);
#if defined(QC_HAS_NEON)
  const uint32x4_t vlo = vdupq_n_u32(lo), vspan = vdupq_n_u32(span);
  static constexpr uint8_t kBitM[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t bitm = vld1q_u8(kBitM);
  for (size_t blk = 0; blk < 4; ++blk) {
    uint16x8_t prev16{};
    uint8x16_t b8[4];
    unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto K, uint32x4_t va, uint32x4_t vb) {
      constexpr unsigned k = K;
      uint32x4_t ma = vcleq_u32(vsubq_u32(va, vlo), vspan);
      uint32x4_t mb = vcleq_u32(vsubq_u32(vb, vlo), vspan);
      uint16x8_t m16 = vuzp1q_u16(vreinterpretq_u16_u32(ma), vreinterpretq_u16_u32(mb));
      if constexpr ((k & 1) == 0) {
        prev16 = m16;
      } else {
        b8[(k >> 1) & 3] = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(prev16), vreinterpretq_u8_u16(m16)), bitm);
        if constexpr ((k & 7) == 7) {
          uint8x16_t p01 = vpaddq_u8(b8[0], b8[1]);
          uint8x16_t p23 = vpaddq_u8(b8[2], b8[3]);
          uint8x16_t q01 = vpaddq_u8(p01, p23);
          uint8x16_t fin = vpaddq_u8(q01, q01);
          out16[blk * 4 + (k >> 3)] = vgetq_lane_u64(vreinterpretq_u64_u8(fin), 0);
        }
      }
    });
  }
#elif defined(QC_HAS_AVX512)
  // AVX-512 (F+VL): native unsigned range compare directly to __mmask8 (2 insns per 8 rows!)
  const __m256i vlo = _mm256_set1_epi32(static_cast<int>(lo));
  const __m256i vspan = _mm256_set1_epi32(static_cast<int>(span));
  for (size_t blk = 0; blk < 4; ++blk) {
    uint64_t cur64 = 0;
    unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto K, __m256i v) {
      constexpr unsigned k = K;
      uint64_t m8 = static_cast<uint64_t>(_mm256_cmple_epu32_mask(_mm256_sub_epi32(v, vlo), vspan));
      constexpr unsigned idx = k & 7;
      if constexpr (idx == 0) cur64 = m8;
      else cur64 |= (m8 << (idx * 8));
      if constexpr (idx == 7) out16[blk * 4 + (k >> 3)] = cur64;
    });
  }
#elif defined(QC_HAS_AVX2)
  const __m256i vlo = _mm256_set1_epi32(static_cast<int>(lo));
  const __m256i sign = _mm256_set1_epi32(static_cast<int>(0x80000000u));
  const __m256i vspan_s = _mm256_xor_si256(_mm256_set1_epi32(static_cast<int>(span)), sign);
  for (size_t blk = 0; blk < 4; ++blk) {
    uint64_t cur64 = 0;
    unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto K, __m256i v) {
      constexpr unsigned k = K;
      __m256i gt = _mm256_cmpgt_epi32(_mm256_xor_si256(_mm256_sub_epi32(v, vlo), sign), vspan_s);
      uint64_t m8 = static_cast<uint64_t>(~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(gt))) & 0xFFu);
      constexpr unsigned idx = k & 7;
      if constexpr (idx == 0) cur64 = m8;
      else cur64 |= (m8 << (idx * 8));
      if constexpr (idx == 7) out16[blk * 4 + (k >> 3)] = cur64;
    });
  }
#elif defined(QC_HAS_SSE2)
  const __m128i vlo = _mm_set1_epi32(static_cast<int>(lo));
  const __m128i sign = _mm_set1_epi32(static_cast<int>(0x80000000u));
  const __m128i vspan_s = _mm_xor_si128(_mm_set1_epi32(static_cast<int>(span)), sign);
  for (size_t blk = 0; blk < 4; ++blk) {
    uint64_t cur64 = 0;
    unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto K, __m128i va, __m128i vb) {
      constexpr unsigned k = K;
      __m128i gta = _mm_cmpgt_epi32(_mm_xor_si128(_mm_sub_epi32(va, vlo), sign), vspan_s);
      __m128i gtb = _mm_cmpgt_epi32(_mm_xor_si128(_mm_sub_epi32(vb, vlo), sign), vspan_s);
      uint64_t m4a = static_cast<uint64_t>(~static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(gta))) & 0xFu);
      uint64_t m4b = static_cast<uint64_t>(~static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(gtb))) & 0xFu);
      uint64_t m8 = m4a | (m4b << 4);
      constexpr unsigned idx = k & 7;
      if constexpr (idx == 0) cur64 = m8;
      else cur64 |= (m8 << (idx * 8));
      if constexpr (idx == 7) out16[blk * 4 + (k >> 3)] = cur64;
    });
  }
#else
  std::memset(out16, 0, 16 * sizeof(uint64_t));
  for (size_t blk = 0; blk < 4; ++blk) {
    unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto K, const uint32_t* v8) {
      constexpr unsigned k = K;
      uint64_t m8 = 0;
      for (unsigned j = 0; j < 8; ++j)
        if (static_cast<uint32_t>(v8[j] - lo) <= span) m8 |= (1ull << j);
      out16[blk * 4 + (k >> 3)] |= (m8 << ((k & 7) * 8));
    });
  }
#endif
}

template <unsigned B>
inline void sumcount_u32_1024_impl(const uint8_t* __restrict in, uint32_t lo, uint32_t span,
                                   uint64_t& out_cnt, uint64_t& out_sum) {
  const auto* in32 = reinterpret_cast<const uint32_t*>(in);
#if defined(QC_HAS_NEON)
  const uint32x4_t vlo = vdupq_n_u32(lo), vspan = vdupq_n_u32(span);
  uint32x4_t ca = vdupq_n_u32(0), cb = vdupq_n_u32(0);
  if constexpr (B <= 24) {
    uint32x4_t sa = vdupq_n_u32(0), sb = vdupq_n_u32(0);
    for (size_t blk = 0; blk < 4; ++blk) {
      unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto, uint32x4_t va, uint32x4_t vb) {
        const uint32x4_t ma = vcleq_u32(vsubq_u32(va, vlo), vspan);
        const uint32x4_t mb = vcleq_u32(vsubq_u32(vb, vlo), vspan);
        ca = vsubq_u32(ca, ma); cb = vsubq_u32(cb, mb);
        sa = vaddq_u32(sa, vandq_u32(va, ma));
        sb = vaddq_u32(sb, vandq_u32(vb, mb));
      });
    }
    uint64x2_t sum64 = vpadalq_u32(vpaddlq_u32(sa), sb);
    out_sum = vgetq_lane_u64(sum64, 0) + vgetq_lane_u64(sum64, 1);
  } else {
    uint64x2_t sa = vdupq_n_u64(0), sb = vdupq_n_u64(0);
    for (size_t blk = 0; blk < 4; ++blk) {
      unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto, uint32x4_t va, uint32x4_t vb) {
        const uint32x4_t ma = vcleq_u32(vsubq_u32(va, vlo), vspan);
        const uint32x4_t mb = vcleq_u32(vsubq_u32(vb, vlo), vspan);
        ca = vsubq_u32(ca, ma); cb = vsubq_u32(cb, mb);
        sa = vpadalq_u32(sa, vandq_u32(va, ma));
        sb = vpadalq_u32(sb, vandq_u32(vb, mb));
      });
    }
    uint64x2_t sum64 = vaddq_u64(sa, sb);
    out_sum = vgetq_lane_u64(sum64, 0) + vgetq_lane_u64(sum64, 1);
  }
  out_cnt = static_cast<uint64_t>(vaddvq_u32(vaddq_u32(ca, cb)));
#elif defined(QC_HAS_AVX512)
  // AVX-512 (F+VL): native __mmask8 range compare + 100% SIMD-domain predicated mask_add
  // (zero k->GPR domain crossings, zero k-reg stack spills; 512-bit ZMM widening for B=25..32!)
  const __m256i vlo = _mm256_set1_epi32(static_cast<int>(lo));
  const __m256i vspan = _mm256_set1_epi32(static_cast<int>(span));
  const __m256i vones = _mm256_set1_epi32(1);
  __m256i vc = _mm256_setzero_si256();
  if constexpr (B <= 24) {
    __m256i vs = _mm256_setzero_si256();
    for (size_t blk = 0; blk < 4; ++blk) {
      unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto, __m256i v) {
        __mmask8 m = _mm256_cmple_epu32_mask(_mm256_sub_epi32(v, vlo), vspan);
        vc = _mm256_mask_add_epi32(vc, m, vc, vones);
        vs = _mm256_mask_add_epi32(vs, m, vs, v);
      });
    }
    alignas(32) uint32_t sc[8], ss[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sc), vc);
    _mm256_store_si256(reinterpret_cast<__m256i*>(ss), vs);
    uint64_t c = 0, s = 0;
    for (int i = 0; i < 8; ++i) { c += sc[i]; s += ss[i]; }
    out_cnt = c; out_sum = s;
  } else {
    __m512i vs64 = _mm512_setzero_si512();
    for (size_t blk = 0; blk < 4; ++blk) {
      unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto, __m256i v) {
        __mmask8 m = _mm256_cmple_epu32_mask(_mm256_sub_epi32(v, vlo), vspan);
        vc = _mm256_mask_add_epi32(vc, m, vc, vones);
        vs64 = _mm512_mask_add_epi64(vs64, m, vs64, _mm512_cvtepu32_epi64(v));
      });
    }
    alignas(32) uint32_t sc[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sc), vc);
    uint64_t c = 0;
    for (int i = 0; i < 8; ++i) c += sc[i];
    out_cnt = c;
    out_sum = static_cast<uint64_t>(_mm512_reduce_add_epi64(vs64));
  }
#elif defined(QC_HAS_AVX2)
  const __m256i vlo = _mm256_set1_epi32(static_cast<int>(lo));
  const __m256i sign = _mm256_set1_epi32(static_cast<int>(0x80000000u));
  const __m256i vspan_s = _mm256_xor_si256(_mm256_set1_epi32(static_cast<int>(span)), sign);
  const __m256i all1 = _mm256_set1_epi32(-1);
  __m256i vc = _mm256_setzero_si256();
  if constexpr (B <= 24) {
    __m256i vs = _mm256_setzero_si256();
    for (size_t blk = 0; blk < 4; ++blk) {
      unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto, __m256i v) {
        __m256i m = _mm256_andnot_si256(_mm256_cmpgt_epi32(_mm256_xor_si256(_mm256_sub_epi32(v, vlo), sign), vspan_s), all1);
        vc = _mm256_sub_epi32(vc, m);
        vs = _mm256_add_epi32(vs, _mm256_and_si256(v, m));
      });
    }
    alignas(32) uint32_t sc[8], ss[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sc), vc);
    _mm256_store_si256(reinterpret_cast<__m256i*>(ss), vs);
    uint64_t c = 0, s = 0;
    for (int i = 0; i < 8; ++i) { c += sc[i]; s += ss[i]; }
    out_cnt = c; out_sum = s;
  } else {
    const __m256i zero = _mm256_setzero_si256();
    __m256i vs0 = zero, vs1 = zero;
    for (size_t blk = 0; blk < 4; ++blk) {
      unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto, __m256i v) {
        __m256i m = _mm256_andnot_si256(_mm256_cmpgt_epi32(_mm256_xor_si256(_mm256_sub_epi32(v, vlo), sign), vspan_s), all1);
        vc = _mm256_sub_epi32(vc, m);
        __m256i keep = _mm256_and_si256(v, m);
        vs0 = _mm256_add_epi64(vs0, _mm256_unpacklo_epi32(keep, zero));
        vs1 = _mm256_add_epi64(vs1, _mm256_unpackhi_epi32(keep, zero));
      });
    }
    alignas(32) uint32_t sc[8];
    alignas(32) uint64_t ss[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sc), vc);
    _mm256_store_si256(reinterpret_cast<__m256i*>(ss), _mm256_add_epi64(vs0, vs1));
    uint64_t c = 0;
    for (int i = 0; i < 8; ++i) c += sc[i];
    out_cnt = c;
    out_sum = ss[0] + ss[1] + ss[2] + ss[3];
  }
#elif defined(QC_HAS_SSE2)
  const __m128i vlo = _mm_set1_epi32(static_cast<int>(lo));
  const __m128i sign = _mm_set1_epi32(static_cast<int>(0x80000000u));
  const __m128i vspan_s = _mm_xor_si128(_mm_set1_epi32(static_cast<int>(span)), sign);
  const __m128i zero = _mm_setzero_si128();
  __m128i vc = zero;
  if constexpr (B <= 24) {
    __m128i vs = zero;
    for (size_t blk = 0; blk < 4; ++blk) {
      unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto, __m128i va, __m128i vb) {
        __m128i gta = _mm_cmpgt_epi32(_mm_xor_si128(_mm_sub_epi32(va, vlo), sign), vspan_s);
        vc = _mm_add_epi32(vc, gta);
        vs = _mm_add_epi32(vs, _mm_andnot_si128(gta, va));
        __m128i gtb = _mm_cmpgt_epi32(_mm_xor_si128(_mm_sub_epi32(vb, vlo), sign), vspan_s);
        vc = _mm_add_epi32(vc, gtb);
        vs = _mm_add_epi32(vs, _mm_andnot_si128(gtb, vb));
      });
    }
    alignas(16) int32_t sc[4];
    alignas(16) uint32_t ss[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(sc), vc);
    _mm_store_si128(reinterpret_cast<__m128i*>(ss), vs);
    out_cnt = static_cast<uint64_t>(int64_t(1024) + sc[0] + sc[1] + sc[2] + sc[3]);
    out_sum = uint64_t(ss[0]) + ss[1] + ss[2] + ss[3];
  } else {
    __m128i vs0 = zero, vs1 = zero;
    for (size_t blk = 0; blk < 4; ++blk) {
      unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto, __m128i va, __m128i vb) {
        __m128i gta = _mm_cmpgt_epi32(_mm_xor_si128(_mm_sub_epi32(va, vlo), sign), vspan_s);
        vc = _mm_add_epi32(vc, gta);
        __m128i ka = _mm_andnot_si128(gta, va);
        vs0 = _mm_add_epi64(vs0, _mm_unpacklo_epi32(ka, zero));
        vs1 = _mm_add_epi64(vs1, _mm_unpackhi_epi32(ka, zero));
        __m128i gtb = _mm_cmpgt_epi32(_mm_xor_si128(_mm_sub_epi32(vb, vlo), sign), vspan_s);
        vc = _mm_add_epi32(vc, gtb);
        __m128i kb = _mm_andnot_si128(gtb, vb);
        vs0 = _mm_add_epi64(vs0, _mm_unpacklo_epi32(kb, zero));
        vs1 = _mm_add_epi64(vs1, _mm_unpackhi_epi32(kb, zero));
      });
    }
    alignas(16) int32_t sc[4];
    alignas(16) uint64_t ss[2];
    _mm_store_si128(reinterpret_cast<__m128i*>(sc), vc);
    _mm_store_si128(reinterpret_cast<__m128i*>(ss), _mm_add_epi64(vs0, vs1));
    out_cnt = static_cast<uint64_t>(int64_t(1024) + sc[0] + sc[1] + sc[2] + sc[3]);
    out_sum = ss[0] + ss[1];
  }
#else
  uint64_t c = 0, s = 0;
  for (size_t blk = 0; blk < 4; ++blk) {
    unpack_apply_blk256_u32<B>(in32 + blk * (B * 8), [&](auto, const uint32_t* v8) {
      for (unsigned j = 0; j < 8; ++j)
        if (static_cast<uint32_t>(v8[j] - lo) <= span) { ++c; s += v8[j]; }
    });
  }
  out_cnt = c; out_sum = s;
#endif
}

// ============================================================================
// Runtime Dispatch Jump Tables (Single Indirect Call per 1024 Values!)
// ============================================================================
template <size_t... B> constexpr std::array<void(*)(const uint32_t*, uint8_t*), 33> mk_pack32(std::index_sequence<B...>) { return {&pack_u32_1024_impl<B>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint32_t*, uint32_t), 33> mk_unpack32(std::index_sequence<B...>) { return {&unpack_u32_1024_impl<B, false>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint32_t*, uint32_t), 33> mk_unffor32(std::index_sequence<B...>) { return {&unpack_u32_1024_impl<B, true>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint32_t*, uint8_t*, uint32_t*), 33> mk_dpack32(std::index_sequence<B...>) { return {&delta_pack_u32_1024_impl<B>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint32_t*, const uint32_t*), 33> mk_dseq32(std::index_sequence<B...>) { return {&delta_unpack_u32_1024_impl<B, true>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint32_t*, const uint32_t*), 33> mk_dtr32(std::index_sequence<B...>) { return {&delta_unpack_u32_1024_impl<B, false>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint32_t, uint32_t, uint64_t*), 33> mk_flt32(std::index_sequence<B...>) { return {&filter_u32_1024_impl<B>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint32_t, uint32_t, uint64_t&, uint64_t&), 33> mk_sum32(std::index_sequence<B...>) { return {&sumcount_u32_1024_impl<B>...}; }

template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint8_t*), 9> mk_pack8(std::index_sequence<B...>) { return {&pack_u8_1024_impl<B>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint8_t*, uint8_t), 9> mk_unpack8(std::index_sequence<B...>) { return {&unpack_u8_1024_impl<B, false>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint8_t*, uint8_t), 9> mk_unffor8(std::index_sequence<B...>) { return {&unpack_u8_1024_impl<B, true>...}; }

template <size_t... B> constexpr std::array<void(*)(const uint16_t*, uint8_t*), 17> mk_pack16(std::index_sequence<B...>) { return {&pack_u16_1024_impl<B>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint16_t*, uint16_t), 17> mk_unpack16(std::index_sequence<B...>) { return {&unpack_u16_1024_impl<B, false>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint16_t*, uint16_t), 17> mk_unffor16(std::index_sequence<B...>) { return {&unpack_u16_1024_impl<B, true>...}; }

template <size_t... B> constexpr std::array<void(*)(const uint64_t*, uint8_t*), 65> mk_pack64(std::index_sequence<B...>) { return {&pack_u64_1024_impl<B>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint64_t*, uint64_t), 65> mk_unpack64(std::index_sequence<B...>) { return {&unpack_u64_1024_impl<B, false>...}; }
template <size_t... B> constexpr std::array<void(*)(const uint8_t*, uint64_t*, uint64_t), 65> mk_unffor64(std::index_sequence<B...>) { return {&unpack_u64_1024_impl<B, true>...}; }

inline constexpr auto kPack32   = mk_pack32(std::make_index_sequence<33>{});
inline constexpr auto kUnpack32 = mk_unpack32(std::make_index_sequence<33>{});
inline constexpr auto kUnffor32 = mk_unffor32(std::make_index_sequence<33>{});
inline constexpr auto kDPack32  = mk_dpack32(std::make_index_sequence<33>{});
inline constexpr auto kDSeq32   = mk_dseq32(std::make_index_sequence<33>{});
inline constexpr auto kDTr32    = mk_dtr32(std::make_index_sequence<33>{});
inline constexpr auto kFlt32    = mk_flt32(std::make_index_sequence<33>{});
inline constexpr auto kSum32    = mk_sum32(std::make_index_sequence<33>{});

inline constexpr auto kPack8    = mk_pack8(std::make_index_sequence<9>{});
inline constexpr auto kUnpack8  = mk_unpack8(std::make_index_sequence<9>{});
inline constexpr auto kUnffor8  = mk_unffor8(std::make_index_sequence<9>{});

inline constexpr auto kPack16   = mk_pack16(std::make_index_sequence<17>{});
inline constexpr auto kUnpack16 = mk_unpack16(std::make_index_sequence<17>{});
inline constexpr auto kUnffor16 = mk_unffor16(std::make_index_sequence<17>{});

inline constexpr auto kPack64   = mk_pack64(std::make_index_sequence<65>{});
inline constexpr auto kUnpack64 = mk_unpack64(std::make_index_sequence<65>{});
inline constexpr auto kUnffor64 = mk_unffor64(std::make_index_sequence<65>{});

}  // namespace detail

// ============================================================================
// Public Core 21 vNext 1024-Value API (Fail-Closed Runtime Bit-Width Bounds)
// Out-of-line cold throw keeps hot dispatch paths 100% stack-frame-free!
// ============================================================================
namespace detail {
[[noreturn]] __attribute__((noinline, cold)) inline void throw_bw_oob(const char* msg) {
  throw std::out_of_range(msg);
}
}  // namespace detail

inline void pack_1024(const uint32_t* in, uint8_t* out, unsigned bw) {
  if (__builtin_expect(bw > 32u, 0)) detail::throw_bw_oob("bitpack_vnext: u32 bw > 32");
  detail::kPack32[bw](in, out);
}
inline void unpack_1024(const uint8_t* in, uint32_t* out, unsigned bw) {
  if (__builtin_expect(bw > 32u, 0)) detail::throw_bw_oob("bitpack_vnext: u32 bw > 32");
  detail::kUnpack32[bw](in, out, 0u);
}
inline void unffor_1024(const uint8_t* in, uint32_t* out, unsigned bw, uint32_t base) {
  if (__builtin_expect(bw > 32u, 0)) detail::throw_bw_oob("bitpack_vnext: u32 bw > 32");
  detail::kUnffor32[bw](in, out, base);
}
inline void delta_pack_1024(const uint32_t* orig, uint8_t* out, uint32_t* bases32, unsigned bw) {
  if (__builtin_expect(bw > 32u, 0)) detail::throw_bw_oob("bitpack_vnext: u32 delta bw > 32");
  detail::kDPack32[bw](orig, out, bases32);
}
inline void delta_unpack_seq_1024(const uint8_t* in, uint32_t* out, const uint32_t* bases32, unsigned bw) {
  if (__builtin_expect(bw > 32u, 0)) detail::throw_bw_oob("bitpack_vnext: u32 delta bw > 32");
  detail::kDSeq32[bw](in, out, bases32);
}
inline void delta_unpack_tr_1024(const uint8_t* in, uint32_t* out, const uint32_t* bases32, unsigned bw) {
  if (__builtin_expect(bw > 32u, 0)) detail::throw_bw_oob("bitpack_vnext: u32 delta bw > 32");
  detail::kDTr32[bw](in, out, bases32);
}
inline void filter_1024(const uint8_t* in, unsigned bw, uint32_t lo, uint32_t span, uint64_t* out16) {
  if (__builtin_expect(bw > 32u, 0)) detail::throw_bw_oob("bitpack_vnext: u32 filter bw > 32");
  detail::kFlt32[bw](in, lo, span, out16);
}
inline void sumcount_1024(const uint8_t* in, unsigned bw, uint32_t lo, uint32_t span,
                          uint64_t& out_cnt, uint64_t& out_sum) {
  if (__builtin_expect(bw > 32u, 0)) detail::throw_bw_oob("bitpack_vnext: u32 sumcount bw > 32");
  detail::kSum32[bw](in, lo, span, out_cnt, out_sum);
}

inline void pack_1024(const uint8_t* in, uint8_t* out, unsigned bw) {
  if (__builtin_expect(bw > 8u, 0)) detail::throw_bw_oob("bitpack_vnext: u8 bw > 8");
  detail::kPack8[bw](in, out);
}
__attribute__((noinline)) inline void unpack_1024(const uint8_t* in, uint8_t* out, unsigned bw) {
  switch (bw) {
    case 0: detail::unpack_u8_1024_impl<0, false>(in, out, 0u); return;
    case 1: detail::unpack_u8_1024_impl<1, false>(in, out, 0u); return;
    case 2: detail::unpack_u8_1024_impl<2, false>(in, out, 0u); return;
    case 3: detail::unpack_u8_1024_impl<3, false>(in, out, 0u); return;
    case 4: detail::unpack_u8_1024_impl<4, false>(in, out, 0u); return;
    case 5: detail::unpack_u8_1024_impl<5, false>(in, out, 0u); return;
    case 6: detail::unpack_u8_1024_impl<6, false>(in, out, 0u); return;
    case 7: detail::unpack_u8_1024_impl<7, false>(in, out, 0u); return;
    case 8: detail::unpack_u8_1024_impl<8, false>(in, out, 0u); return;
    default: detail::throw_bw_oob("bitpack_vnext: u8 bw > 8");
  }
}
__attribute__((noinline)) inline void unffor_1024(const uint8_t* in, uint8_t* out, unsigned bw, uint8_t base) {
  switch (bw) {
    case 0: detail::unpack_u8_1024_impl<0, true>(in, out, base); return;
    case 1: detail::unpack_u8_1024_impl<1, true>(in, out, base); return;
    case 2: detail::unpack_u8_1024_impl<2, true>(in, out, base); return;
    case 3: detail::unpack_u8_1024_impl<3, true>(in, out, base); return;
    case 4: detail::unpack_u8_1024_impl<4, true>(in, out, base); return;
    case 5: detail::unpack_u8_1024_impl<5, true>(in, out, base); return;
    case 6: detail::unpack_u8_1024_impl<6, true>(in, out, base); return;
    case 7: detail::unpack_u8_1024_impl<7, true>(in, out, base); return;
    case 8: detail::unpack_u8_1024_impl<8, true>(in, out, base); return;
    default: detail::throw_bw_oob("bitpack_vnext: u8 bw > 8");
  }
}

inline void pack_1024(const uint16_t* in, uint8_t* out, unsigned bw) {
  if (__builtin_expect(bw > 16u, 0)) detail::throw_bw_oob("bitpack_vnext: u16 bw > 16");
  detail::kPack16[bw](in, out);
}
__attribute__((noinline)) inline void unpack_1024(const uint8_t* in, uint16_t* out, unsigned bw) {
  switch (bw) {
    case 0:  detail::unpack_u16_1024_impl<0, false>(in, out, 0u); return;
    case 1:  detail::unpack_u16_1024_impl<1, false>(in, out, 0u); return;
    case 2:  detail::unpack_u16_1024_impl<2, false>(in, out, 0u); return;
    case 3:  detail::unpack_u16_1024_impl<3, false>(in, out, 0u); return;
    case 4:  detail::unpack_u16_1024_impl<4, false>(in, out, 0u); return;
    case 5:  detail::unpack_u16_1024_impl<5, false>(in, out, 0u); return;
    case 6:  detail::unpack_u16_1024_impl<6, false>(in, out, 0u); return;
    case 7:  detail::unpack_u16_1024_impl<7, false>(in, out, 0u); return;
    case 8:  detail::unpack_u16_1024_impl<8, false>(in, out, 0u); return;
    case 9:  detail::unpack_u16_1024_impl<9, false>(in, out, 0u); return;
    case 10: detail::unpack_u16_1024_impl<10, false>(in, out, 0u); return;
    case 11: detail::unpack_u16_1024_impl<11, false>(in, out, 0u); return;
    case 12: detail::unpack_u16_1024_impl<12, false>(in, out, 0u); return;
    case 13: detail::unpack_u16_1024_impl<13, false>(in, out, 0u); return;
    case 14: detail::unpack_u16_1024_impl<14, false>(in, out, 0u); return;
    case 15: detail::unpack_u16_1024_impl<15, false>(in, out, 0u); return;
    case 16: detail::unpack_u16_1024_impl<16, false>(in, out, 0u); return;
    default: detail::throw_bw_oob("bitpack_vnext: u16 bw > 16");
  }
}
__attribute__((noinline)) inline void unffor_1024(const uint8_t* in, uint16_t* out, unsigned bw, uint16_t base) {
  switch (bw) {
    case 0:  detail::unpack_u16_1024_impl<0, true>(in, out, base); return;
    case 1:  detail::unpack_u16_1024_impl<1, true>(in, out, base); return;
    case 2:  detail::unpack_u16_1024_impl<2, true>(in, out, base); return;
    case 3:  detail::unpack_u16_1024_impl<3, true>(in, out, base); return;
    case 4:  detail::unpack_u16_1024_impl<4, true>(in, out, base); return;
    case 5:  detail::unpack_u16_1024_impl<5, true>(in, out, base); return;
    case 6:  detail::unpack_u16_1024_impl<6, true>(in, out, base); return;
    case 7:  detail::unpack_u16_1024_impl<7, true>(in, out, base); return;
    case 8:  detail::unpack_u16_1024_impl<8, true>(in, out, base); return;
    case 9:  detail::unpack_u16_1024_impl<9, true>(in, out, base); return;
    case 10: detail::unpack_u16_1024_impl<10, true>(in, out, base); return;
    case 11: detail::unpack_u16_1024_impl<11, true>(in, out, base); return;
    case 12: detail::unpack_u16_1024_impl<12, true>(in, out, base); return;
    case 13: detail::unpack_u16_1024_impl<13, true>(in, out, base); return;
    case 14: detail::unpack_u16_1024_impl<14, true>(in, out, base); return;
    case 15: detail::unpack_u16_1024_impl<15, true>(in, out, base); return;
    case 16: detail::unpack_u16_1024_impl<16, true>(in, out, base); return;
    default: detail::throw_bw_oob("bitpack_vnext: u16 bw > 16");
  }
}

inline void pack_1024(const uint64_t* in, uint8_t* out, unsigned bw) {
  if (__builtin_expect(bw > 64u, 0)) detail::throw_bw_oob("bitpack_vnext: u64 bw > 64");
  detail::kPack64[bw](in, out);
}
inline void unpack_1024(const uint8_t* in, uint64_t* out, unsigned bw) {
  if (__builtin_expect(bw > 64u, 0)) detail::throw_bw_oob("bitpack_vnext: u64 bw > 64");
  detail::kUnpack64[bw](in, out, 0ull);
}
inline void unffor_1024(const uint8_t* in, uint64_t* out, unsigned bw, uint64_t base) {
  if (__builtin_expect(bw > 64u, 0)) detail::throw_bw_oob("bitpack_vnext: u64 bw > 64");
  detail::kUnffor64[bw](in, out, base);
}

}  // namespace qc::vnext
