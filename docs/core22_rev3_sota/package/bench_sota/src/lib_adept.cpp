// SPDX-License-Identifier: MIT OR Apache-2.0
// wstiger-cpp-kernels bench_sota adapter: Adept 2 (rjhogan/Adept-2), adept::adouble on adept::Stack.
// Adept has no partial reverse sweep or positional reset, so it runs the `mono` and `checkpoint`
// drivers. Independents are given their values with set_value() (which records nothing).
#include <adept.h>

#include "ws/common.hpp"

namespace ws {
template <>
struct Val<adept::adouble> {
  static double get(const adept::adouble& x) { return x.value(); }
};
}  // namespace ws

#include "ws/drivers.hpp"

namespace {

struct Adapter {
  using Real = adept::adouble;
  adept::Stack stack;  // must exist before any adouble is created

  void begin() { stack.new_recording(); }
  void inputs(std::vector<Real>& X, const double* x) {
    for (size_t i = 0; i < X.size(); ++i) X[i].set_value(x[i]);
  }
  void seed(Real& y, double w) { y.set_gradient(w); }
  void reverse_all() { stack.compute_adjoint(); }
  void grads(std::vector<Real>& X, double* g, bool accumulate) {
    for (size_t i = 0; i < X.size(); ++i) {
      const double d = X[i].get_gradient();
      g[i] = accumulate ? g[i] + d : d;
    }
  }
  void stats(ws::Result& R) {
    R.tape_nodes = std::max<uint64_t>(R.tape_nodes, uint64_t(stack.n_statements()));
    R.tape_entries = std::max<uint64_t>(R.tape_entries, uint64_t(stack.n_operations()));
  }
  void end() {}
};

}  // namespace

int main(int argc, char** argv) {
  static Adapter ad;
  const std::vector<ws::ModeEntry> modes = {
      {"mono", [](const ws::Problem& P, ws::Result& R) { ws::run_mono(ad, P, R); }},
      {"checkpoint", [](const ws::Problem& P, ws::Result& R) { ws::run_checkpoint(ad, P, R); }},
  };
  return ws::run_cli(argc, argv, "adept", adept::version(), modes);
}
