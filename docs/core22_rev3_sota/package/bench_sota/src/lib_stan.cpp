// SPDX-License-Identifier: MIT OR Apache-2.0
// wstiger-cpp-kernels bench_sota adapter: Stan Math (stan-dev/math), stan::math::var.
// `rewind` uses Stan's nested autodiff (start_nested / recover_memory_nested): each sample is
// recorded on the nested stack, chained with grad() (which, while nested, sweeps the nested
// part only) and recovered; the setup part is swept once at the end.
#include <stan/math/rev.hpp>

#include "ws/common.hpp"

namespace ws {
template <>
struct Val<stan::math::var> {
  static double get(const stan::math::var& x) { return x.val(); }
};
}  // namespace ws

#include "ws/drivers.hpp"

namespace {

struct Adapter {
  using Real = stan::math::var;
  bool nested = false;

  void begin() {
    if (nested) {
      stan::math::recover_memory_nested();
      nested = false;
    }
    stan::math::recover_memory();
  }
  void inputs(std::vector<Real>& X, const double* x) {
    for (size_t i = 0; i < X.size(); ++i) X[i] = x[i];
  }
  void seed(Real& y, double w) { y.adj() += w; }
  void reverse_all() { stan::math::grad(); }
  void grads(std::vector<Real>& X, double* g, bool accumulate) {
    for (size_t i = 0; i < X.size(); ++i) {
      const double d = X[i].adj();
      g[i] = accumulate ? g[i] + d : d;
    }
  }
  void mark() {
    stan::math::start_nested();
    nested = true;
  }
  void reverse_to_mark(Real& y) {
    y.adj() = 1.0;
    stan::math::grad();
  }
  void rewind_to_mark() {
    stan::math::recover_memory_nested();
    stan::math::start_nested();
  }
  void reverse_from_mark() {
    stan::math::recover_memory_nested();
    nested = false;
    stan::math::grad();
  }
  void stats(ws::Result& R) {
    R.tape_nodes = std::max<uint64_t>(R.tape_nodes, uint64_t(stan::math::ChainableStack::instance_->var_stack_.size()));
  }
  void end() {}
};

}  // namespace

int main(int argc, char** argv) {
  static Adapter ad;
  const std::vector<ws::ModeEntry> modes = {
      {"rewind", [](const ws::Problem& P, ws::Result& R) { ws::run_rewind(ad, P, R); }},
      {"mono", [](const ws::Problem& P, ws::Result& R) { ws::run_mono(ad, P, R); }},
  };
  const std::string ver = std::to_string(STAN_MATH_MAJOR) + "." + std::to_string(STAN_MATH_MINOR) + "." +
                          std::to_string(STAN_MATH_PATCH);
  return ws::run_cli(argc, argv, "stanmath", ver, modes);
}
