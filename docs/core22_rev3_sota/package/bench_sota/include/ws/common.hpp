// SPDX-License-Identifier: MIT OR Apache-2.0
// wstiger-cpp-kernels bench_sota: shared, library-neutral plumbing.
//   * strict key=value command line (unknown / duplicate / malformed keys are errors, rc 2)
//   * counter-based RNG (identical stream in every executable)
//   * monotonic timer, FNV-1a digests, raw little-endian double dumps, a volatile sink
// Nothing in this header knows about any AD library.
#pragma once
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ws {

using std::size_t;
using std::uint64_t;

struct ArgError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class Args {
 public:
  Args(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      const size_t eq = a.find('=');
      if (eq == std::string::npos || eq == 0) throw ArgError("argument is not key=value: '" + a + "'");
      const std::string k = a.substr(0, eq);
      if (kv_.count(k)) throw ArgError("duplicate key: '" + k + "'");
      kv_[k] = a.substr(eq + 1);
    }
  }
  bool has(const std::string& k) const { return kv_.count(k) != 0; }
  std::string str(const std::string& k, const std::string& dflt) {
    used_.insert(k);
    const auto it = kv_.find(k);
    return it == kv_.end() ? dflt : it->second;
  }
  uint64_t u64(const std::string& k, uint64_t dflt, uint64_t lo, uint64_t hi) {
    used_.insert(k);
    const auto it = kv_.find(k);
    if (it == kv_.end()) return dflt;
    const std::string& s = it->second;
    if (s.empty() || s.size() > 19) throw ArgError("bad unsigned integer for '" + k + "': '" + s + "'");
    uint64_t v = 0;
    for (const char c : s) {
      if (c < '0' || c > '9') throw ArgError("bad unsigned integer for '" + k + "': '" + s + "'");
      v = v * 10u + uint64_t(c - '0');
    }
    if (v < lo || v > hi)
      throw ArgError("'" + k + "'=" + s + " outside [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return v;
  }
  double f64(const std::string& k, double dflt, double lo, double hi) {
    used_.insert(k);
    const auto it = kv_.find(k);
    if (it == kv_.end()) return dflt;
    const std::string& s = it->second;
    char* endp = nullptr;
    const double v = std::strtod(s.c_str(), &endp);
    if (s.empty() || endp != s.c_str() + s.size() || !std::isfinite(v))
      throw ArgError("bad real for '" + k + "': '" + s + "'");
    if (!(v >= lo && v <= hi)) throw ArgError("'" + k + "'=" + s + " outside allowed range");
    return v;
  }
  void require_all_used() const {
    for (const auto& [k, v] : kv_)
      if (!used_.count(k)) throw ArgError("unknown key: '" + k + "'");
  }

 private:
  std::map<std::string, std::string> kv_;
  std::set<std::string> used_;
};

// ---- counter-based RNG ------------------------------------------------------------------------
inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// Uniform in the open interval (0, 1), a pure function of (seed, stream, index).
inline double u01(uint64_t seed, uint64_t stream, uint64_t idx) {
  const uint64_t h = splitmix64(splitmix64(seed ^ (stream * 0xD1B54A32D192ED03ull)) + idx * 0x2545F4914F6CDD1Dull);
  return (double(h >> 11) + 0.5) * 0x1.0p-53;
}
// Standard normal by Box-Muller on two counter-indexed uniforms.
inline double normal(uint64_t seed, uint64_t stream, uint64_t idx) {
  const double u1 = u01(seed, stream, 2 * idx);
  const double u2 = u01(seed, stream, 2 * idx + 1);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586476925286766559 * u2);
}

// ---- timing / digests / dumps -----------------------------------------------------------------
inline uint64_t now_ns() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

inline uint64_t fnv1a(const void* data, size_t bytes, uint64_t h = 0xcbf29ce484222325ull) {
  const unsigned char* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 0x100000001b3ull;
  }
  return h;
}
inline uint64_t fnv1a_doubles(const std::vector<double>& v, uint64_t h = 0xcbf29ce484222325ull) {
  return v.empty() ? h : fnv1a(v.data(), v.size() * sizeof(double), h);
}

// Results are folded into a volatile sink so no timed computation can be discarded.
inline volatile double g_sink = 0.0;
inline void sink(double v) { g_sink = g_sink + v; }

inline void write_doubles(const std::string& path, const std::vector<double>& v) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot open for writing: " + path);
  const size_t w = v.empty() ? 0 : std::fwrite(v.data(), sizeof(double), v.size(), f);
  const int rc = std::fclose(f);
  if (w != v.size() || rc != 0) throw std::runtime_error("short write: " + path);
}

inline std::string hex_u64(uint64_t v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
  return buf;
}
inline std::string json_num(double v) {
  if (!std::isfinite(v)) return "null";
  char buf[48];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  return buf;
}

// ---- value access trait ------------------------------------------------------------------------
// Val<T>::get returns the primal value of a number type. Library adapters specialize it for
// their active type before including workloads.hpp.
template <class T>
struct Val;
template <>
struct Val<double> {
  static double get(double x) { return x; }
};
template <>
struct Val<std::complex<double>> {
  static double get(const std::complex<double>& x) { return x.real(); }
};

// Ops<T>::pos_part(x) = max(x, 0) with the kink resolved on the primal value. The default
// returns the operand itself when positive and a passive zero otherwise (identical semantics
// for every operator-overloading library). An adapter may specialize it when its recording
// model needs a branch-free form (e.g. a re-playable tape).
template <class T>
struct Ops {
  static T pos_part(const T& x) { return Val<T>::get(x) > 0.0 ? x : T(0.0); }
};

}  // namespace ws
