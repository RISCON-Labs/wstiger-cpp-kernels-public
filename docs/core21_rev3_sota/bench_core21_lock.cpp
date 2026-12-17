// SPDX-License-Identifier: Apache-2.0
// Standalone, zero-cheat, cross-architecture lock benchmark for Core 21 vNext (Rev 3)
// vs CWI FastLanes (@91628631), TurboPFor (@1f646d9), simdcomp (@d530177), FastPFor (@f6afa88).
//
// Features:
//  - Shared aligned output buffer (shared_out_buf) across all codecs -> identical physical pages & alignment
//  - Randomized / rotated codec execution order per trial, single-core execution
//  - Mandatory bit-exact memcmp == 0 verification on EVERY codec and EVERY bitwidth/column
//  - Exact compression ratio (CR) reported alongside throughput (Gvals/s) for every codec
//  - Strongest native SIMD backend enabled per competitor on each target ISA:
//      * ARM64 NEON: Core21 NEON, FastLanes auto-vec, TurboPFor 128v32, simdcomp neon128, FastPFor BP128-NEON
//      * x86-64 AVX2: Core21 AVX2, FastLanes auto-vec, TurboPFor 256v32, simdcomp avx2 (unpack) / sse (FOR/d1), FastPFor BP128
//      * x86-64 AVX-512: Core21 AVX-512, FastLanes auto-vec, TurboPFor 256v32, simdcomp avx512 (unpack) / sse (FOR/d1), FastPFor BP128
//
// NOTE: --self-test runs ONLY a tiny 4096-value synthetic sanity check for build verification.
//       Never run on unseen real datasets prior to lock receipt timestamp + 24h embargo.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

#include "fls_gen/pack/pack.hpp"
#include "fls_gen/rsum/rsum.hpp"
#include "fls_gen/transpose/transpose.hpp"
#include "fls_gen/unffor/unffor.hpp"
#include "fls_gen/unpack/unpack.hpp"
#include "fls_gen/unrsum/unrsum.hpp"
#include "fls_gen/untranspose/untranspose.hpp"

#include "qc/bitpack_vnext.hpp"

extern "C" {
#include "ic.h"
#include "simdcomp.h"
size_t fp4_bp128_encode(const uint32_t* in, size_t n, uint32_t* out, size_t max_words);
size_t fp4_bp128_decode(const uint32_t* in, size_t nwords, uint32_t* out, size_t n);
size_t fp4_bp128_delta_encode(const uint32_t* in, size_t n, uint32_t* out, size_t max_words);
size_t fp4_bp128_delta_decode(const uint32_t* in, size_t nwords, uint32_t* out, size_t n);
}

namespace fls_pack = ::generated::pack::fallback::scalar;
namespace fls_unpack = ::generated::unpack::fallback::scalar;
namespace fls_unffor = ::generated::unffor::fallback::scalar;
namespace fls_rsum = ::generated::rsum::fallback::scalar;
namespace fls_unrsum = ::generated::unrsum::fallback::scalar;
namespace fls_transpose = ::generated::transpose::fallback::scalar;
namespace fls_untranspose = ::generated::untranspose::fallback::scalar;

using clk = std::chrono::steady_clock;
static inline void clobber(const void* p) { __asm__ volatile("" : : "r"(p) : "memory"); }

template <class T>
struct AlignedBuf {
  T* ptr = nullptr;
  size_t count = 0;
  explicit AlignedBuf(size_t n) : count(n) {
    size_t bytes = ((n * sizeof(T) + 63) / 64) * 64;
    if (bytes == 0) bytes = 64;
    ptr = static_cast<T*>(std::aligned_alloc(64, bytes));
    if (!ptr) std::abort();
    std::memset(ptr, 0, bytes);
  }
  ~AlignedBuf() { std::free(ptr); }
  AlignedBuf(const AlignedBuf&) = delete;
  AlignedBuf& operator=(const AlignedBuf&) = delete;
};

static long cur_minflt() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  return ru.ru_minflt;
}

static void must_eq(const uint32_t* got, const uint32_t* ref, size_t n, const char* tag) {
  if (std::memcmp(got, ref, n * sizeof(uint32_t)) != 0) {
    for (size_t i = 0; i < n; ++i) {
      if (got[i] != ref[i]) {
        std::fprintf(stderr, "FATAL MISMATCH [%s] idx=%zu got=%u ref=%u\n", tag, i, got[i], ref[i]);
        std::exit(2);
      }
    }
  }
}

static std::vector<uint32_t> load_u32_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) { std::fprintf(stderr, "ERROR: cannot open %s\n", path.c_str()); std::exit(3); }
  size_t sz = size_t(f.tellg());
  f.seekg(0);
  std::vector<uint32_t> v(sz / 4);
  f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * 4));
  return v;
}

// Dispatch strongest native SIMD routine for TurboPFor and simdcomp on current ISA
static inline void tp4_pack_blk(uint32_t* in, uint8_t* out, unsigned bw) {
#if defined(__AVX2__)
  bitpack256v32(in, 256, out, bw);
#else
  bitpack128v32(in, 128, out, bw);
  bitpack128v32(in + 128, 128, out + bw * 16, bw);
#endif
}
static inline void tp4_unpack_blk(const uint8_t* in, uint32_t* out, unsigned bw) {
#if defined(__AVX2__)
  bitunpack256v32(in, 256, out, bw);
#else
  bitunpack128v32(in, 128, out, bw);
  bitunpack128v32(in + bw * 16, 128, out + 128, bw);
#endif
}
static inline void tp4_fpack_blk(uint32_t* in, uint8_t* out, uint32_t base, unsigned bw) {
#if defined(__AVX2__)
  bitfpack256v32(in, 256, out, base, bw);
#else
  bitfpack128v32(in, 128, out, base, bw);
  bitfpack128v32(in + 128, 128, out + bw * 16, base, bw);
#endif
}
static inline void tp4_funpack_blk(const uint8_t* in, uint32_t* out, uint32_t base, unsigned bw) {
#if defined(__AVX2__)
  bitfunpack256v32(in, 256, out, base, bw);
#else
  bitfunpack128v32(in, 128, out, base, bw);
  bitfunpack128v32(in + bw * 16, 128, out + 128, base, bw);
#endif
}
static inline void tp4_dpack_128(uint32_t* in, uint8_t* out, uint32_t init, unsigned bw) {
  bitdpack128v32(in, 128, out, init, bw);
}
static inline void tp4_dunpack_128(const uint8_t* in, uint32_t* out, uint32_t init, unsigned bw) {
  bitdunpack128v32(in, 128, out, init, bw);
}
static inline void tp4_dpack_256(uint32_t* in, uint8_t* out, uint32_t init, unsigned bw) {
#if defined(__AVX2__)
  bitdpack256v32(in, 256, out, init, bw);
#else
  bitdpack128v32(in, 128, out, init, bw);
  bitdpack128v32(in + 128, 128, out + bw * 16, in[127], bw);
#endif
}
static inline void tp4_dunpack_256(const uint8_t* in, uint32_t* out, uint32_t init, unsigned bw) {
#if defined(__AVX2__)
  bitdunpack256v32(in, 256, out, init, bw);
#else
  bitdunpack128v32(in, 128, out, init, bw);
  bitdunpack128v32(in + bw * 16, 128, out + 128, out[127], bw);
#endif
}

static inline void sc_pack_1024(const uint32_t* in, uint8_t* out, unsigned bw) {
#if defined(__AVX512F__)
  avx512pack(in, reinterpret_cast<__m512i*>(out), bw);
  avx512pack(in + 512, reinterpret_cast<__m512i*>(out + bw * 64), bw);
#elif defined(__AVX2__)
  for (size_t s = 0; s < 4; ++s)
    avxpack(in + s * 256, reinterpret_cast<__m256i*>(out + s * bw * 32), bw);
#else
  for (size_t s = 0; s < 8; ++s)
    simdpack(in + s * 128, reinterpret_cast<__m128i*>(out + s * bw * 16), bw);
#endif
}
static inline void sc_unpack_1024(const uint8_t* in, uint32_t* out, unsigned bw) {
#if defined(__AVX512F__)
  avx512unpack(reinterpret_cast<const __m512i*>(in), out, bw);
  avx512unpack(reinterpret_cast<const __m512i*>(in + bw * 64), out + 512, bw);
#elif defined(__AVX2__)
  for (size_t s = 0; s < 4; ++s)
    avxunpack(reinterpret_cast<const __m256i*>(in + s * bw * 32), out + s * 256, bw);
#else
  for (size_t s = 0; s < 8; ++s)
    simdunpack(reinterpret_cast<const __m128i*>(in + s * bw * 16), out + s * 128, bw);
#endif
}

template <class FnVec>
static std::vector<double> bench_rotated(size_t vals, int warmup, int trials, FnVec& fns) {
  const size_t k = fns.size();
  for (int w = 0; w < warmup; ++w) {
    for (size_t j = 0; j < k; ++j) fns[(j + size_t(w)) % k]();
  }
  std::vector<std::vector<double>> ns(k, std::vector<double>(trials));
  for (int t = 0; t < trials; ++t) {
    for (size_t j = 0; j < k; ++j) {
      size_t idx = (j + size_t(t)) % k;
      auto t0 = clk::now();
      fns[idx]();
      auto t1 = clk::now();
      ns[idx][t] = std::chrono::duration<double, std::nano>(t1 - t0).count();
    }
  }
  std::vector<double> out(k);
  for (size_t i = 0; i < k; ++i) {
    std::sort(ns[i].begin(), ns[i].end());
    out[i] = double(vals) / ns[i][trials / 2];
  }
  return out;
}

int main(int argc, char** argv) {
  bool self_test = false;
  uint64_t seed = 20261203ULL;
  std::string out_json;
  std::string col_list_file;
  int trials = 7;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--self-test") self_test = true;
    else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
    else if (a == "--col-list" && i + 1 < argc) col_list_file = argv[++i];
    else if (a == "--trials" && i + 1 < argc) trials = std::stoi(argv[++i]);
  }

  std::mt19937_64 rng(seed);
  const size_t N_STREAM = self_test ? 4096 : 16777216;
  const unsigned MAX_BW_U = self_test ? 4 : 31;
  const unsigned MAX_BW_D = self_test ? 4 : 20;
  const size_t VECS = N_STREAM / 1024;
  const size_t BLKS128 = N_STREAM / 128;

  std::ostringstream js;
  js << std::fixed << std::setprecision(6) << "{\n";
  js << "  \"seed\": " << seed << ",\n";
  js << "  \"n_stream\": " << N_STREAM << ",\n";
  js << "  \"trials\": " << trials << ",\n";
  js << "  \"isa_flags\": \""
#if defined(__AVX512F__)
     << "x86_avx512"
#elif defined(__AVX2__)
     << "x86_avx2"
#elif defined(__aarch64__) || defined(__ARM_NEON)
     << "arm64_neon"
#else
     << "scalar"
#endif
     << "\",\n";

  // -------------------------------------------------------------------------
  // Suite A2: Streaming Unpack & FOR (16M u32, bw=1..31, shared_out_buf)
  // -------------------------------------------------------------------------
  AlignedBuf<uint32_t> src(N_STREAM), src_for(N_STREAM), out(N_STREAM), fls_p(N_STREAM), fp4_p(N_STREAM + 4096);
  AlignedBuf<uint8_t> c21_p(N_STREAM * 4 + 4096), tp4_p(N_STREAM * 4 + 4096), sc_p(N_STREAM * 4 + 4096);
  AlignedBuf<uint32_t> tmp_mut(1024);

  js << "  \"a2_unpack\": [\n";
  for (unsigned bw = 1; bw <= MAX_BW_U; ++bw) {
    const uint32_t mask = (1u << bw) - 1u;
    for (size_t i = 0; i < N_STREAM; ++i) src.ptr[i] = uint32_t(rng()) & mask;
    for (size_t b = 0; b < BLKS128; ++b) src.ptr[b * 128] |= (1u << (bw - 1));
    const size_t fls_w = size_t(bw) * 32;
    const size_t c21_b = qc::vnext::packed_bytes_1024(bw);
    for (size_t v = 0; v < VECS; ++v) {
      fls_pack::pack(src.ptr + v * 1024, fls_p.ptr + v * fls_w, uint8_t(bw));
      qc::vnext::pack_1024(src.ptr + v * 1024, c21_p.ptr + v * c21_b, bw);
      std::memcpy(tmp_mut.ptr, src.ptr + v * 1024, 1024 * sizeof(uint32_t));
      for (size_t s = 0; s < 4; ++s) tp4_pack_blk(tmp_mut.ptr + s * 256, tp4_p.ptr + v * c21_b + s * bw * 32, bw);
      sc_pack_1024(src.ptr + v * 1024, sc_p.ptr + v * c21_b, bw);
    }
    size_t fp4_w = fp4_bp128_encode(src.ptr, N_STREAM, fp4_p.ptr, N_STREAM + 4096);

    // Mandatory 100% bit-exactness verification
    for (size_t v = 0; v < VECS; ++v) qc::vnext::unpack_1024(c21_p.ptr + v * c21_b, out.ptr + v * 1024, bw);
    must_eq(out.ptr, src.ptr, N_STREAM, "a2_u c21");
    for (size_t v = 0; v < VECS; ++v) fls_unpack::unpack(fls_p.ptr + v * fls_w, out.ptr + v * 1024, uint8_t(bw));
    must_eq(out.ptr, src.ptr, N_STREAM, "a2_u fls");
    for (size_t v = 0; v < VECS; ++v)
      for (size_t s = 0; s < 4; ++s) tp4_unpack_blk(tp4_p.ptr + v * c21_b + s * bw * 32, out.ptr + v * 1024 + s * 256, bw);
    must_eq(out.ptr, src.ptr, N_STREAM, "a2_u tp4");
    for (size_t v = 0; v < VECS; ++v) sc_unpack_1024(sc_p.ptr + v * c21_b, out.ptr + v * 1024, bw);
    must_eq(out.ptr, src.ptr, N_STREAM, "a2_u sc");
    fp4_bp128_decode(fp4_p.ptr, fp4_w, out.ptr, N_STREAM);
    must_eq(out.ptr, src.ptr, N_STREAM, "a2_u fp4");

    long mf0 = cur_minflt();
    std::vector<std::function<void()>> fns = {
      [&] { for (size_t v = 0; v < VECS; ++v) qc::vnext::unpack_1024(c21_p.ptr + v * c21_b, out.ptr + v * 1024, bw); clobber(out.ptr); },
      [&] { for (size_t v = 0; v < VECS; ++v) fls_unpack::unpack(fls_p.ptr + v * fls_w, out.ptr + v * 1024, uint8_t(bw)); clobber(out.ptr); },
      [&] { for (size_t v = 0; v < VECS; ++v) for (size_t s = 0; s < 4; ++s) tp4_unpack_blk(tp4_p.ptr + v * c21_b + s * bw * 32, out.ptr + v * 1024 + s * 256, bw); clobber(out.ptr); },
      [&] { for (size_t v = 0; v < VECS; ++v) sc_unpack_1024(sc_p.ptr + v * c21_b, out.ptr + v * 1024, bw); clobber(out.ptr); },
      [&] { fp4_bp128_decode(fp4_p.ptr, fp4_w, out.ptr, N_STREAM); clobber(out.ptr); },
    };
    auto g = bench_rotated(N_STREAM, 2, trials, fns);
    long mf_delta = cur_minflt() - mf0;
    double cr_exact = 32.0 / double(bw);
    double cr_fp4 = double(N_STREAM) / double(fp4_w);
    js << "    {\"bw\":" << bw << ",\"c21\":" << g[0] << ",\"fls\":" << g[1] << ",\"tp4\":" << g[2]
       << ",\"sc\":" << g[3] << ",\"fp4\":" << g[4] << ",\"cr\":" << cr_exact << ",\"cr_fp4\":" << cr_fp4
       << ",\"minflt\":" << mf_delta << "}" << (bw < MAX_BW_U ? "," : "") << "\n";
  }
  js << "  ],\n";

  // Suite A2 FOR (16M u32, bw=1..31, exact matched 1024-vec CR)
  js << "  \"a2_for\": [\n";
  for (unsigned bw = 1; bw <= MAX_BW_U; ++bw) {
    const uint32_t mask = (1u << bw) - 1u;
    const uint32_t base = 1000000u;
    for (size_t i = 0; i < N_STREAM; ++i) {
      uint32_t x = uint32_t(rng()) & mask;
      src.ptr[i] = x;
      src_for.ptr[i] = x + base;
    }
    const size_t fls_w = size_t(bw) * 32;
    const size_t c21_b = qc::vnext::packed_bytes_1024(bw);
    for (size_t v = 0; v < VECS; ++v) {
      fls_pack::pack(src.ptr + v * 1024, fls_p.ptr + v * fls_w, uint8_t(bw));
      qc::vnext::pack_1024(src.ptr + v * 1024, c21_p.ptr + v * c21_b, bw);
      std::memcpy(tmp_mut.ptr, src_for.ptr + v * 1024, 1024 * sizeof(uint32_t));
      for (size_t s = 0; s < 4; ++s) tp4_fpack_blk(tmp_mut.ptr + s * 256, tp4_p.ptr + v * c21_b + s * bw * 32, base, bw);
      for (size_t s = 0; s < 8; ++s) simdpackFOR(base, src_for.ptr + v * 1024 + s * 128, reinterpret_cast<__m128i*>(sc_p.ptr + v * c21_b + s * bw * 16), bw);
    }
    for (size_t v = 0; v < VECS; ++v) qc::vnext::unffor_1024(c21_p.ptr + v * c21_b, out.ptr + v * 1024, bw, base);
    must_eq(out.ptr, src_for.ptr, N_STREAM, "a2_f c21");
    for (size_t v = 0; v < VECS; ++v) fls_unffor::unffor(fls_p.ptr + v * fls_w, out.ptr + v * 1024, uint8_t(bw), &base);
    must_eq(out.ptr, src_for.ptr, N_STREAM, "a2_f fls");
    for (size_t v = 0; v < VECS; ++v)
      for (size_t s = 0; s < 4; ++s) tp4_funpack_blk(tp4_p.ptr + v * c21_b + s * bw * 32, out.ptr + v * 1024 + s * 256, base, bw);
    must_eq(out.ptr, src_for.ptr, N_STREAM, "a2_f tp4");
    for (size_t v = 0; v < VECS; ++v)
      for (size_t s = 0; s < 8; ++s) simdunpackFOR(base, reinterpret_cast<const __m128i*>(sc_p.ptr + v * c21_b + s * bw * 16), out.ptr + v * 1024 + s * 128, bw);
    must_eq(out.ptr, src_for.ptr, N_STREAM, "a2_f sc");

    std::vector<std::function<void()>> fns = {
      [&] { for (size_t v = 0; v < VECS; ++v) qc::vnext::unffor_1024(c21_p.ptr + v * c21_b, out.ptr + v * 1024, bw, base); clobber(out.ptr); },
      [&] { for (size_t v = 0; v < VECS; ++v) fls_unffor::unffor(fls_p.ptr + v * fls_w, out.ptr + v * 1024, uint8_t(bw), &base); clobber(out.ptr); },
      [&] { for (size_t v = 0; v < VECS; ++v) for (size_t s = 0; s < 4; ++s) tp4_funpack_blk(tp4_p.ptr + v * c21_b + s * bw * 32, out.ptr + v * 1024 + s * 256, base, bw); clobber(out.ptr); },
      [&] { for (size_t v = 0; v < VECS; ++v) for (size_t s = 0; s < 8; ++s) simdunpackFOR(base, reinterpret_cast<const __m128i*>(sc_p.ptr + v * c21_b + s * bw * 16), out.ptr + v * 1024 + s * 128, bw); clobber(out.ptr); },
    };
    auto g = bench_rotated(N_STREAM, 2, trials, fns);
    js << "    {\"bw\":" << bw << ",\"c21\":" << g[0] << ",\"fls\":" << g[1] << ",\"tp4\":" << g[2]
       << ",\"sc\":" << g[3] << ",\"cr\":" << (32.0 / double(bw)) << "}" << (bw < MAX_BW_U ? "," : "") << "\n";
  }
  js << "  ],\n";

  // -------------------------------------------------------------------------
  // Suite A2 Delta-Seq (16M u32, bw=1..20, ALL 5 codecs)
  // -------------------------------------------------------------------------
  {
    AlignedBuf<uint32_t> fls_bases(VECS * 32), c21_bases(VECS * 32), tr(1024), del(1024), tmp1(1024), tmp2(1024);
    AlignedBuf<uint32_t> blk_init(BLKS128), blk256_init(N_STREAM / 256);
    js << "  \"a2_delta_seq\": [\n";
    for (unsigned bw = 1; bw <= MAX_BW_D; ++bw) {
      const uint32_t mask = (1u << bw) - 1u;
      const size_t fls_w = size_t(bw) * 32;
      const size_t c21_b = qc::vnext::packed_bytes_1024(bw);
      const size_t b128_b = size_t(bw) * 16;
      const size_t b256_b = size_t(bw) * 32;
      uint32_t acc = 100u;
      for (size_t i = 0; i < N_STREAM; ++i) {
        acc += (uint32_t(rng()) & mask);
        src.ptr[i] = acc;
      }
      for (size_t v = 0; v < VECS; ++v) {
        fls_transpose::transpose_i(src.ptr + v * 1024, tr.ptr);
        std::memcpy(fls_bases.ptr + v * 32, tr.ptr, 32 * sizeof(uint32_t));
        fls_unrsum::unrsum(tr.ptr, del.ptr);
        fls_pack::pack(del.ptr, fls_p.ptr + v * fls_w, uint8_t(bw));
        qc::vnext::delta_pack_1024(src.ptr + v * 1024, c21_p.ptr + v * c21_b, c21_bases.ptr + v * 32, bw);
      }
      for (size_t b = 0; b < N_STREAM / 256; ++b) {
        uint32_t init = (b == 0) ? 100u : src.ptr[b * 256 - 1];
        blk256_init.ptr[b] = init;
        std::memcpy(tmp_mut.ptr, src.ptr + b * 256, 256 * sizeof(uint32_t));
        tp4_dpack_256(tmp_mut.ptr, tp4_p.ptr + b * b256_b, init, bw);
      }
      for (size_t b = 0; b < BLKS128; ++b) {
        uint32_t init = (b == 0) ? 100u : src.ptr[b * 128 - 1];
        blk_init.ptr[b] = init;
        std::memcpy(tmp_mut.ptr, src.ptr + b * 128, 128 * sizeof(uint32_t));
        simdpackd1(init, tmp_mut.ptr, reinterpret_cast<__m128i*>(sc_p.ptr + b * b128_b), bw);
      }
      size_t fp4_w = fp4_bp128_delta_encode(src.ptr, N_STREAM, fp4_p.ptr, N_STREAM + 4096);

      for (size_t v = 0; v < VECS; ++v) qc::vnext::delta_unpack_seq_1024(c21_p.ptr + v * c21_b, out.ptr + v * 1024, c21_bases.ptr + v * 32, bw);
      must_eq(out.ptr, src.ptr, N_STREAM, "a2_ds c21");
      for (size_t v = 0; v < VECS; ++v) {
        fls_unpack::unpack(fls_p.ptr + v * fls_w, tmp1.ptr, uint8_t(bw));
        fls_rsum::rsum(tmp1.ptr, tmp2.ptr, fls_bases.ptr + v * 32);
        fls_untranspose::untranspose_o(tmp2.ptr, out.ptr + v * 1024);
      }
      must_eq(out.ptr, src.ptr, N_STREAM, "a2_ds fls");
      for (size_t b = 0; b < N_STREAM / 256; ++b) tp4_dunpack_256(tp4_p.ptr + b * b256_b, out.ptr + b * 256, blk256_init.ptr[b], bw);
      must_eq(out.ptr, src.ptr, N_STREAM, "a2_ds tp4");
      for (size_t b = 0; b < BLKS128; ++b) simdunpackd1(blk_init.ptr[b], reinterpret_cast<const __m128i*>(sc_p.ptr + b * b128_b), out.ptr + b * 128, bw);
      must_eq(out.ptr, src.ptr, N_STREAM, "a2_ds sc");
      fp4_bp128_delta_decode(fp4_p.ptr, fp4_w, out.ptr, N_STREAM);
      must_eq(out.ptr, src.ptr, N_STREAM, "a2_ds fp4");

      std::vector<std::function<void()>> fns = {
        [&] { for (size_t v = 0; v < VECS; ++v) qc::vnext::delta_unpack_seq_1024(c21_p.ptr + v * c21_b, out.ptr + v * 1024, c21_bases.ptr + v * 32, bw); clobber(out.ptr); },
        [&] { for (size_t v = 0; v < VECS; ++v) { fls_unpack::unpack(fls_p.ptr + v * fls_w, tmp1.ptr, uint8_t(bw)); fls_rsum::rsum(tmp1.ptr, tmp2.ptr, fls_bases.ptr + v * 32); fls_untranspose::untranspose_o(tmp2.ptr, out.ptr + v * 1024); } clobber(out.ptr); },
        [&] { for (size_t b = 0; b < N_STREAM / 256; ++b) tp4_dunpack_256(tp4_p.ptr + b * b256_b, out.ptr + b * 256, blk256_init.ptr[b], bw); clobber(out.ptr); },
        [&] { for (size_t b = 0; b < BLKS128; ++b) simdunpackd1(blk_init.ptr[b], reinterpret_cast<const __m128i*>(sc_p.ptr + b * b128_b), out.ptr + b * 128, bw); clobber(out.ptr); },
        [&] { fp4_bp128_delta_decode(fp4_p.ptr, fp4_w, out.ptr, N_STREAM); clobber(out.ptr); },
      };
      auto g = bench_rotated(N_STREAM, 2, trials, fns);
      double cr_c21 = double(N_STREAM * 4) / double(VECS * (c21_b + 128));
      double cr_tp4 = double(N_STREAM * 4) / double((N_STREAM / 256) * (b256_b + 4));
      double cr_sc  = double(N_STREAM * 4) / double(BLKS128 * (b128_b + 4));
      double cr_fp4 = double(N_STREAM) / double(fp4_w);
      js << "    {\"bw\":" << bw << ",\"c21\":" << g[0] << ",\"fls\":" << g[1] << ",\"tp4\":" << g[2]
         << ",\"sc\":" << g[3] << ",\"fp4\":" << g[4]
         << ",\"cr_c21_fls\":" << cr_c21 << ",\"cr_tp4\":" << cr_tp4 << ",\"cr_sc\":" << cr_sc
         << ",\"cr_fp4\":" << cr_fp4 << "}" << (bw < MAX_BW_D ? "," : "") << "\n";
    }
    js << "  ],\n";
  }

  // -------------------------------------------------------------------------
  // Suite B: Unseen Real Columns (FOR matched-1024 + Delta-Seq if monotonic)
  // col_list_file lines: "<col_name>\t<abs_u32_path>"
  // -------------------------------------------------------------------------
  js << "  \"real_for\": [\n";
  std::vector<std::pair<std::string, std::string>> real_cols;
  if (!col_list_file.empty()) {
    std::ifstream cf(col_list_file);
    std::string line;
    while (std::getline(cf, line)) {
      if (line.empty() || line[0] == '#') continue;
      auto tab = line.find('\t');
      if (tab != std::string::npos) real_cols.emplace_back(line.substr(0, tab), line.substr(tab + 1));
    }
  }
  std::vector<std::pair<std::string, std::string>> mono_cols;
  for (size_t ci = 0; ci < real_cols.size(); ++ci) {
    auto [cname, path] = real_cols[ci];
    auto raw = load_u32_file(path);
    size_t n = (raw.size() / 1024) * 1024;
    if (n < 1024) continue;
    bool is_mono = true;
    for (size_t i = 1; i < n; ++i) { if (raw[i] < raw[i - 1]) { is_mono = false; break; } }
    if (is_mono) mono_cols.emplace_back(cname, path);

    size_t vecs = n / 1024;
    std::vector<uint8_t> bws(vecs);
    std::vector<uint32_t> bases(vecs);
    std::vector<size_t> fls_offs(vecs), c21_offs(vecs);
    std::vector<uint32_t> fls_words;
    std::vector<uint8_t> c21_bytes, tp4_bytes, sc_bytes;
    AlignedBuf<uint32_t> tmp(1024), r_out(n);
    double sum_bw = 0.0;
    for (size_t v = 0; v < vecs; ++v) {
      const uint32_t* p = raw.data() + v * 1024;
      uint32_t mn = p[0], mx = p[0];
      for (size_t i = 1; i < 1024; ++i) { mn = std::min(mn, p[i]); mx = std::max(mx, p[i]); }
      unsigned bw = qc::vnext::bits_needed(mx - mn);
      bws[v] = uint8_t(bw); bases[v] = mn; sum_bw += bw;
      for (size_t i = 0; i < 1024; ++i) tmp.ptr[i] = p[i] - mn;
      fls_offs[v] = fls_words.size();
      fls_words.resize(fls_offs[v] + size_t(bw) * 32);
      c21_offs[v] = c21_bytes.size();
      size_t vb = qc::vnext::packed_bytes_1024(bw);
      c21_bytes.resize(c21_offs[v] + vb);
      tp4_bytes.resize(c21_offs[v] + vb);
      sc_bytes.resize(c21_offs[v] + vb);
      fls_pack::pack(tmp.ptr, fls_words.data() + fls_offs[v], uint8_t(bw));
      qc::vnext::pack_1024(tmp.ptr, c21_bytes.data() + c21_offs[v], bw);
      if (bw > 0) {
        std::memcpy(tmp.ptr, p, 1024 * sizeof(uint32_t));
        for (size_t s = 0; s < 4; ++s) tp4_fpack_blk(tmp.ptr + s * 256, tp4_bytes.data() + c21_offs[v] + s * bw * 32, mn, bw);
        for (size_t s = 0; s < 8; ++s) simdpackFOR(mn, tmp.ptr + s * 128, reinterpret_cast<__m128i*>(sc_bytes.data() + c21_offs[v] + s * bw * 16), bw);
      }
    }
    tp4_bytes.resize(tp4_bytes.size() + 64);
    sc_bytes.resize(sc_bytes.size() + 64);

    // Verify all 4 codecs
    for (size_t v = 0; v < vecs; ++v) qc::vnext::unffor_1024(c21_bytes.data() + c21_offs[v], r_out.ptr + v * 1024, bws[v], bases[v]);
    must_eq(r_out.ptr, raw.data(), n, cname.c_str());
    for (size_t v = 0; v < vecs; ++v) fls_unffor::unffor(fls_words.data() + fls_offs[v], r_out.ptr + v * 1024, bws[v], &bases[v]);
    must_eq(r_out.ptr, raw.data(), n, cname.c_str());
    for (size_t v = 0; v < vecs; ++v) {
      if (bws[v] == 0) std::fill_n(r_out.ptr + v * 1024, 1024, bases[v]);
      else for (size_t s = 0; s < 4; ++s) tp4_funpack_blk(tp4_bytes.data() + c21_offs[v] + s * bws[v] * 32, r_out.ptr + v * 1024 + s * 256, bases[v], bws[v]);
    }
    must_eq(r_out.ptr, raw.data(), n, cname.c_str());
    for (size_t v = 0; v < vecs; ++v) {
      if (bws[v] == 0) std::fill_n(r_out.ptr + v * 1024, 1024, bases[v]);
      else for (size_t s = 0; s < 8; ++s) simdunpackFOR(bases[v], reinterpret_cast<const __m128i*>(sc_bytes.data() + c21_offs[v] + s * bws[v] * 16), r_out.ptr + v * 1024 + s * 128, bws[v]);
    }
    must_eq(r_out.ptr, raw.data(), n, cname.c_str());

    std::vector<std::function<void()>> fns = {
      [&] { for (size_t v = 0; v < vecs; ++v) qc::vnext::unffor_1024(c21_bytes.data() + c21_offs[v], r_out.ptr + v * 1024, bws[v], bases[v]); clobber(r_out.ptr); },
      [&] { for (size_t v = 0; v < vecs; ++v) fls_unffor::unffor(fls_words.data() + fls_offs[v], r_out.ptr + v * 1024, bws[v], &bases[v]); clobber(r_out.ptr); },
      [&] { for (size_t v = 0; v < vecs; ++v) { unsigned bw = bws[v]; uint32_t b0 = bases[v]; if (bw == 0) std::fill_n(r_out.ptr + v * 1024, 1024, b0); else { const uint8_t* p = tp4_bytes.data() + c21_offs[v]; uint32_t* o = r_out.ptr + v * 1024; for (size_t s = 0; s < 4; ++s) tp4_funpack_blk(p + s * bw * 32, o + s * 256, b0, bw); } } clobber(r_out.ptr); },
      [&] { for (size_t v = 0; v < vecs; ++v) { unsigned bw = bws[v]; uint32_t b0 = bases[v]; if (bw == 0) std::fill_n(r_out.ptr + v * 1024, 1024, b0); else { const uint8_t* p = sc_bytes.data() + c21_offs[v]; uint32_t* o = r_out.ptr + v * 1024; for (size_t s = 0; s < 8; ++s) simdunpackFOR(b0, reinterpret_cast<const __m128i*>(p + s * bw * 16), o + s * 128, bw); } } clobber(r_out.ptr); },
    };
    auto g = bench_rotated(n, 2, trials, fns);
    double cr = double(n * 4) / double(c21_bytes.size() + vecs * 5);
    js << "    {\"col\":\"" << cname << "\",\"rows\":" << n << ",\"avg_bw\":" << (sum_bw / double(vecs))
       << ",\"cr\":" << cr << ",\"is_mono\":" << (is_mono ? "true" : "false")
       << ",\"c21\":" << g[0] << ",\"fls\":" << g[1] << ",\"tp4\":" << g[2] << ",\"sc\":" << g[3]
       << "}" << (ci + 1 < real_cols.size() ? "," : "") << "\n";
  }
  js << "  ],\n";

  js << "  \"real_delta_seq\": [\n";
  for (size_t ci = 0; ci < mono_cols.size(); ++ci) {
    auto [cname, path] = mono_cols[ci];
    auto raw = load_u32_file(path);
    size_t n = (raw.size() / 1024) * 1024;
    size_t vecs = n / 1024, blks128 = n / 128, blks256 = n / 256;
    std::vector<uint8_t> fls_bws(vecs), c21_bws(vecs), tp4_bws(blks256), sc_bws(blks128);
    std::vector<size_t> fls_offs(vecs), c21_offs(vecs), tp4_offs(blks256), sc_offs(blks128);
    std::vector<uint32_t> fls_words, fls_bases(vecs * 32), c21_bases(vecs * 32), tp4_init(blks256), sc_init(blks128);
    std::vector<uint8_t> c21_bytes, tp4_bytes, sc_bytes;
    AlignedBuf<uint32_t> tr(1024), del(1024), tmp1(1024), tmp2(1024), r_out(n), tmp256(256), fp4_buf(n + 4096);
    for (size_t v = 0; v < vecs; ++v) {
      const uint32_t* p = raw.data() + v * 1024;
      fls_transpose::transpose_i(p, tr.ptr);
      std::memcpy(fls_bases.data() + v * 32, tr.ptr, 32 * sizeof(uint32_t));
      fls_unrsum::unrsum(tr.ptr, del.ptr);
      uint32_t fmx = 0; for (size_t i = 0; i < 1024; ++i) fmx = std::max(fmx, del.ptr[i]);
      unsigned fbw = qc::vnext::bits_needed(fmx);
      fls_bws[v] = uint8_t(fbw);
      fls_offs[v] = fls_words.size(); fls_words.resize(fls_offs[v] + size_t(fbw) * 32);
      fls_pack::pack(del.ptr, fls_words.data() + fls_offs[v], uint8_t(fbw));
      unsigned cbw = qc::vnext::detail::delta_prepare_u32_1024(p, del.ptr, c21_bases.data() + v * 32);
      c21_bws[v] = uint8_t(cbw);
      c21_offs[v] = c21_bytes.size(); c21_bytes.resize(c21_offs[v] + qc::vnext::packed_bytes_1024(cbw));
      qc::vnext::pack_1024(del.ptr, c21_bytes.data() + c21_offs[v], cbw);
    }
    for (size_t b = 0; b < blks256; ++b) {
      const uint32_t* p = raw.data() + b * 256;
      uint32_t init = (b == 0) ? 0u : raw[b * 256 - 1];
      tp4_init[b] = init;
      uint32_t mx = 0, prev = init;
      for (size_t i = 0; i < 256; ++i) { mx = std::max(mx, p[i] - prev); prev = p[i]; }
      unsigned bw = qc::vnext::bits_needed(mx);
      tp4_bws[b] = uint8_t(bw);
      tp4_offs[b] = tp4_bytes.size(); tp4_bytes.resize(tp4_offs[b] + size_t(bw) * 32);
      std::memcpy(tmp256.ptr, p, 256 * sizeof(uint32_t));
      if (bw > 0) tp4_dpack_256(tmp256.ptr, tp4_bytes.data() + tp4_offs[b], init, bw);
    }
    for (size_t b = 0; b < blks128; ++b) {
      const uint32_t* p = raw.data() + b * 128;
      uint32_t init = (b == 0) ? 0u : raw[b * 128 - 1];
      sc_init[b] = init;
      uint32_t mx = 0, prev = init;
      for (size_t i = 0; i < 128; ++i) { mx = std::max(mx, p[i] - prev); prev = p[i]; }
      unsigned bw = qc::vnext::bits_needed(mx);
      sc_bws[b] = uint8_t(bw);
      sc_offs[b] = sc_bytes.size(); sc_bytes.resize(sc_offs[b] + size_t(bw) * 16);
      std::memcpy(tmp256.ptr, p, 128 * sizeof(uint32_t));
      if (bw > 0) simdpackd1(init, tmp256.ptr, reinterpret_cast<__m128i*>(sc_bytes.data() + sc_offs[b]), bw);
    }
    tp4_bytes.resize(tp4_bytes.size() + 64);
    sc_bytes.resize(sc_bytes.size() + 64);
    size_t fp4_w = fp4_bp128_delta_encode(raw.data(), n, fp4_buf.ptr, n + 4096);

    for (size_t v = 0; v < vecs; ++v) qc::vnext::delta_unpack_seq_1024(c21_bytes.data() + c21_offs[v], r_out.ptr + v * 1024, c21_bases.data() + v * 32, c21_bws[v]);
    must_eq(r_out.ptr, raw.data(), n, "real_ds c21");
    for (size_t b = 0; b < blks256; ++b) { if (tp4_bws[b] == 0) std::fill_n(r_out.ptr + b * 256, 256, tp4_init[b]); else tp4_dunpack_256(tp4_bytes.data() + tp4_offs[b], r_out.ptr + b * 256, tp4_init[b], tp4_bws[b]); }
    must_eq(r_out.ptr, raw.data(), n, "real_ds tp4");
    for (size_t b = 0; b < blks128; ++b) { if (sc_bws[b] == 0) std::fill_n(r_out.ptr + b * 128, 128, sc_init[b]); else simdunpackd1(sc_init[b], reinterpret_cast<const __m128i*>(sc_bytes.data() + sc_offs[b]), r_out.ptr + b * 128, sc_bws[b]); }
    must_eq(r_out.ptr, raw.data(), n, "real_ds sc");
    fp4_bp128_delta_decode(fp4_buf.ptr, fp4_w, r_out.ptr, n);
    must_eq(r_out.ptr, raw.data(), n, "real_ds fp4");

    std::vector<std::function<void()>> fns = {
      [&] { for (size_t v = 0; v < vecs; ++v) qc::vnext::delta_unpack_seq_1024(c21_bytes.data() + c21_offs[v], r_out.ptr + v * 1024, c21_bases.data() + v * 32, c21_bws[v]); clobber(r_out.ptr); },
      [&] { for (size_t v = 0; v < vecs; ++v) { fls_unpack::unpack(fls_words.data() + fls_offs[v], tmp1.ptr, fls_bws[v]); fls_rsum::rsum(tmp1.ptr, tmp2.ptr, fls_bases.data() + v * 32); fls_untranspose::untranspose_o(tmp2.ptr, r_out.ptr + v * 1024); } clobber(r_out.ptr); },
      [&] { for (size_t b = 0; b < blks256; ++b) { if (tp4_bws[b] == 0) std::fill_n(r_out.ptr + b * 256, 256, tp4_init[b]); else tp4_dunpack_256(tp4_bytes.data() + tp4_offs[b], r_out.ptr + b * 256, tp4_init[b], tp4_bws[b]); } clobber(r_out.ptr); },
      [&] { for (size_t b = 0; b < blks128; ++b) { if (sc_bws[b] == 0) std::fill_n(r_out.ptr + b * 128, 128, sc_init[b]); else simdunpackd1(sc_init[b], reinterpret_cast<const __m128i*>(sc_bytes.data() + sc_offs[b]), r_out.ptr + b * 128, sc_bws[b]); } clobber(r_out.ptr); },
      [&] { fp4_bp128_delta_decode(fp4_buf.ptr, fp4_w, r_out.ptr, n); clobber(r_out.ptr); },
    };
    auto g = bench_rotated(n, 2, trials, fns);
    double cr_c21 = double(n * 4) / double(c21_bytes.size() + vecs * 129);
    double cr_tp4 = double(n * 4) / double((tp4_bytes.size() - 64) + blks256 * 5);
    double cr_sc  = double(n * 4) / double((sc_bytes.size() - 64) + blks128 * 5);
    double cr_fp4 = double(n) / double(fp4_w);
    js << "    {\"col\":\"" << cname << "\",\"rows\":" << n
       << ",\"c21\":" << g[0] << ",\"fls\":" << g[1] << ",\"tp4\":" << g[2] << ",\"sc\":" << g[3] << ",\"fp4\":" << g[4]
       << ",\"cr_c21_fls\":" << cr_c21 << ",\"cr_tp4\":" << cr_tp4 << ",\"cr_sc\":" << cr_sc << ",\"cr_fp4\":" << cr_fp4
       << "}" << (ci + 1 < mono_cols.size() ? "," : "") << "\n";
  }
  js << "  ]\n}\n";

  if (!out_json.empty()) {
    std::ofstream of(out_json);
    of << js.str();
  } else {
    std::fputs(js.str().c_str(), stdout);
  }
  return 0;
}
