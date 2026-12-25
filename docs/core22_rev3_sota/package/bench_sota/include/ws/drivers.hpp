// SPDX-License-Identifier: MIT OR Apache-2.0
// wstiger-cpp-kernels bench_sota: library-neutral gradient drivers and the shared command line.
//
// A library adapter `A` provides:
//   using Real = <active type>;
//   void begin();                                         start a fresh recording
//   void inputs(std::vector<Real>& X, const double* x);   X[i] = x[i], registered as independents
//   void seed(Real& y, double w);                         adjoint(y) += w (no-op for a passive y)
//   void reverse_all();                                   reverse sweep over the whole recording
//   void grads(std::vector<Real>& X, double* g, bool accumulate);
//   void stats(Result&);                                  tape statistics (max-merged into Result)
//   void end();
// and, for libraries with partial reverse sweeps and positional reset:
//   void mark();                 remember the position reached after setup
//   void reverse_to_mark(Real&); seed 1 on a sample value and sweep back to the mark
//   void rewind_to_mark();       discard everything recorded after the mark
//   void reverse_from_mark();    sweep the setup section once with the accumulated adjoints
//
// Three drivers compute the same gradient dF/dx of F(x) = (1/B) sum_j sample(setup(x), xi_j):
//   mono        record setup and all B samples, one reverse sweep
//   rewind      record setup once; per sample: record, sweep back to the mark, rewind
//   checkpoint  per sample: fresh recording with the q setup values as independents; then one
//               recording of setup seeded with the accumulated sample adjoints (for libraries
//               without partial sweeps)
// The timed region of a repeat is the complete driver call.
#pragma once
#include <algorithm>
#include <functional>
#include <string>
#include <vector>

#include "ws/workloads.hpp"

namespace ws {

// Optional phase split (phases=1): nanoseconds spent inside reverse sweeps of the last repeat.
// Disabled by default so the timed region contains no extra clock reads.
inline bool g_phases = false;
inline uint64_t g_reverse_ns = 0;
struct ReverseTimer {
  uint64_t t0 = 0;
  ReverseTimer() { if (g_phases) t0 = now_ns(); }
  ~ReverseTimer() { if (g_phases) g_reverse_ns += now_ns() - t0; }
};

struct Result {
  double value = 0.0;
  std::vector<double> grad;
  uint64_t tape_nodes = 0;    // peak statements/nodes on the tape (0 = not reported)
  uint64_t tape_entries = 0;  // peak dependencies on the tape
  uint64_t tape_bytes = 0;    // peak live tape payload in bytes
};

template <class A>
void run_mono(A& ad, const Problem& P, Result& R) {
  using T = typename A::Real;
  std::vector<T> X(P.n), S(P.q);
  ad.begin();
  ad.inputs(X, P.x.data());
  setup<T>(P, X.data(), S.data());
  {
    T total = 0.0;
    for (size_t j = 0; j < P.B; ++j) total = total + sample<T, double>(P, S.data(), P.sample_data(j));
    R.value = Val<T>::get(total) / double(P.B);
    ad.seed(total, 1.0);
    {
      ReverseTimer rt;
      ad.reverse_all();
    }
    ad.stats(R);
  }
  ad.grads(X, R.grad.data(), false);
  ad.end();
  const double inv_b = 1.0 / double(P.B);
  for (double& g : R.grad) g *= inv_b;
}

template <class A>
void run_rewind(A& ad, const Problem& P, Result& R) {
  using T = typename A::Real;
  std::vector<T> X(P.n), S(P.q);
  ad.begin();
  ad.inputs(X, P.x.data());
  setup<T>(P, X.data(), S.data());
  ad.mark();
  double acc = 0.0;
  for (size_t j = 0; j < P.B; ++j) {
    {
      T y = sample<T, double>(P, S.data(), P.sample_data(j));
      acc += Val<T>::get(y);
      {
        ReverseTimer rt;
        ad.reverse_to_mark(y);
      }
      if (j == 0 || g_phases) ad.stats(R);  // phases=1: true peak over every sample
    }
    ad.rewind_to_mark();
  }
  {
    ReverseTimer rt;
    ad.reverse_from_mark();
  }
  ad.grads(X, R.grad.data(), false);
  ad.end();
  const double inv_b = 1.0 / double(P.B);
  R.value = acc * inv_b;
  for (double& g : R.grad) g *= inv_b;
}

template <class A>
void run_checkpoint(A& ad, const Problem& P, Result& R) {
  using T = typename A::Real;
  std::vector<double> sv(P.q), gs(P.q, 0.0);
  setup<double>(P, P.x.data(), sv.data());
  double acc = 0.0;
  {
    std::vector<T> S(P.q);
    for (size_t j = 0; j < P.B; ++j) {
      ad.begin();
      ad.inputs(S, sv.data());
      {
        T y = sample<T, double>(P, S.data(), P.sample_data(j));
        acc += Val<T>::get(y);
        ad.seed(y, 1.0);
        {
          ReverseTimer rt;
          ad.reverse_all();
        }
        if (j == 0 || g_phases) ad.stats(R);
      }
      ad.grads(S, gs.data(), true);
      ad.end();
    }
  }
  {
    std::vector<T> X(P.n), S(P.q);
    ad.begin();
    ad.inputs(X, P.x.data());
    setup<T>(P, X.data(), S.data());
    for (size_t k = 0; k < P.q; ++k) ad.seed(S[k], gs[k]);
    {
      ReverseTimer rt;
      ad.reverse_all();
    }
    ad.grads(X, R.grad.data(), false);
    ad.end();
  }
  const double inv_b = 1.0 / double(P.B);
  R.value = acc * inv_b;
  for (double& g : R.grad) g *= inv_b;
}

// ---- shared command line -----------------------------------------------------------------------
struct ModeEntry {
  std::string name;
  std::function<void(const Problem&, Result&)> fn;
};

#ifndef WS_BUILD_FLAGS
#define WS_BUILD_FLAGS "unknown"
#endif

inline int run_cli(int argc, char** argv, const std::string& lib, const std::string& lib_version,
                   const std::vector<ModeEntry>& modes) {
  try {
    Args a(argc, argv);
    const uint64_t reps = a.u64("reps", 5, 1, 10000);
    const uint64_t warmup = a.u64("warmup", 1, 0, 1000);
    const std::string out = a.str("out", "");
    const std::string only = a.str("modes", "");
    g_phases = a.u64("phases", 0, 0, 1) != 0;
    const Problem P = make_problem(a);
    a.require_all_used();
    const std::string digest = hex_u64(problem_digest(P));
    bool any = false;
    for (const ModeEntry& m : modes) {
      if (!only.empty() && ("," + only + ",").find("," + m.name + ",") == std::string::npos) continue;
      any = true;
      Result R;
      R.grad.assign(P.n, 0.0);
      for (uint64_t w = 0; w < warmup; ++w) m.fn(P, R);
      std::vector<uint64_t> t(reps);
      for (uint64_t rep = 0; rep < reps; ++rep) {
        std::fill(R.grad.begin(), R.grad.end(), 0.0);
        g_reverse_ns = 0;
        const uint64_t t0 = now_ns();
        m.fn(P, R);
        t[rep] = now_ns() - t0;
        sink(R.value);
        sink(R.grad.front() + R.grad.back());
      }
      double gsum = 0.0, gabs = 0.0;
      bool finite = std::isfinite(R.value);
      for (double g : R.grad) {
        gsum += g;
        gabs += std::fabs(g);
        finite = finite && std::isfinite(g);
      }
      std::string grad_file;
      if (!out.empty()) {
        grad_file = out + "." + lib + "." + m.name + ".grad";
        write_doubles(grad_file, R.grad);
      }
      std::printf("{\"lib\":\"%s\",\"lib_version\":\"%s\",\"mode\":\"%s\",\"workload\":%d,\"kind\":%d,"
                  "\"n\":%zu,\"q\":%zu,\"r\":%zu,\"samples\":%zu,\"problem_digest\":\"%s\","
                  "\"value\":%s,\"grad_fnv\":\"%s\",\"grad_sum\":%s,\"grad_l1\":%s,\"finite\":%s,"
                  "\"tape_nodes\":%llu,\"tape_entries\":%llu,\"tape_bytes\":%llu,\"reverse_ns\":%llu,\"sink\":%s,"
                  "\"compiler\":\"%s\",\"flags\":\"%s\",\"grad_file\":\"%s\",\"times_ns\":[",
                  lib.c_str(), lib_version.c_str(), m.name.c_str(), P.workload, P.kind, P.n, P.q, P.r, P.B,
                  digest.c_str(), json_num(R.value).c_str(), hex_u64(fnv1a_doubles(R.grad)).c_str(),
                  json_num(gsum).c_str(), json_num(gabs).c_str(), finite ? "true" : "false",
                  static_cast<unsigned long long>(R.tape_nodes), static_cast<unsigned long long>(R.tape_entries),
                  static_cast<unsigned long long>(R.tape_bytes), static_cast<unsigned long long>(g_reverse_ns),
                  json_num(g_sink).c_str(), __VERSION__,
                  WS_BUILD_FLAGS, grad_file.c_str());
      for (uint64_t rep = 0; rep < reps; ++rep)
        std::printf("%s%llu", rep ? "," : "", static_cast<unsigned long long>(t[rep]));
      std::printf("]}\n");
      std::fflush(stdout);
    }
    if (!any) throw ArgError("no mode selected by modes='" + only + "'");
    return 0;
  } catch (const ArgError& e) {
    std::fprintf(stderr, "usage error: %s\n", e.what());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
}

}  // namespace ws
