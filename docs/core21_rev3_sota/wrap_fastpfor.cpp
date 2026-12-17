#include <cstddef>
#include <cstdint>
#include <vector>
#include "deltautil.h"
#include "simdbinarypacking.h"

extern "C" {
size_t fp4_bp128_encode(const uint32_t* in, size_t n, uint32_t* out, size_t max_words) {
  FastPForLib::SIMDBinaryPacking codec;
  size_t nw = max_words;
  codec.encodeArray(in, n, out, nw);
  return nw;
}

size_t fp4_bp128_decode(const uint32_t* in, size_t nwords, uint32_t* out, size_t n) {
  FastPForLib::SIMDBinaryPacking codec;
  size_t out_n = n;
  codec.decodeArray(in, nwords, out, out_n);
  return out_n;
}

size_t fp4_bp128_delta_encode(const uint32_t* in, size_t n, uint32_t* out, size_t max_words) {
  std::vector<uint32_t> tmp(in, in + n);
  FastPForLib::Delta::fastDelta(tmp.data(), n);
  FastPForLib::SIMDBinaryPacking codec;
  size_t nw = max_words;
  codec.encodeArray(tmp.data(), n, out, nw);
  return nw;
}

size_t fp4_bp128_delta_decode(const uint32_t* in, size_t nwords, uint32_t* out, size_t n) {
  FastPForLib::SIMDBinaryPacking codec;
  size_t out_n = n;
  codec.decodeArray(in, nwords, out, out_n);
  FastPForLib::Delta::fastinverseDelta(out, out_n);
  return out_n;
}
}
