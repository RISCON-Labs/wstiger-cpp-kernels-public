// SPDX-License-Identifier: MIT OR Apache-2.0
// wstiger-cpp-kernels bench_sota adapter: XAD (auto-differentiation/xad), xad::adj<double>.
// Compiled against one of two upstream CMake configurations (WS_LIB_NAME selects the label):
//   xad       upstream default options
//   xad_fast  XAD_USE_STRONG_INLINE=ON and XAD_NO_THREADLOCAL=ON
#include <XAD/XAD.hpp>

#include "ws/common.hpp"

using XadMode = xad::adj<double>;
using XadReal = XadMode::active_type;

namespace ws {
template <>
struct Val<XadReal> {
  static double get(const XadReal& x) { return xad::value(x); }
};
}  // namespace ws

#include "ws/drivers.hpp"

#ifndef WS_LIB_NAME
#define WS_LIB_NAME "xad"
#endif

namespace {

struct Adapter {
  using Real = XadReal;
  using Tape = XadMode::tape_type;
  Tape tape;  // becomes the active tape of this thread
  Tape::position_type pos{};

  void begin() { tape.clearAll(); }
  void inputs(std::vector<Real>& X, const double* x) {
    for (size_t i = 0; i < X.size(); ++i) {
      X[i] = x[i];
      tape.registerInput(X[i]);
    }
    tape.newRecording();
  }
  void seed(Real& y, double w) {
    if (!y.shouldRecord()) return;
    tape.registerOutput(y);
    xad::derivative(y) += w;
  }
  void reverse_all() { tape.computeAdjoints(); }
  void grads(std::vector<Real>& X, double* g, bool accumulate) {
    for (size_t i = 0; i < X.size(); ++i) {
      const double d = xad::derivative(X[i]);
      g[i] = accumulate ? g[i] + d : d;
    }
  }
  void mark() { pos = tape.getPosition(); }
  void reverse_to_mark(Real& y) {
    if (!y.shouldRecord()) return;
    tape.registerOutput(y);
    xad::derivative(y) = 1.0;
    tape.computeAdjointsTo(pos);
  }
  void rewind_to_mark() {
    tape.clearDerivativesAfter(pos);
    tape.resetTo(pos);
  }
  void reverse_from_mark() { tape.computeAdjoints(); }
  void stats(ws::Result&) {}
  void end() {}
};

}  // namespace

int main(int argc, char** argv) {
  static Adapter ad;
  const std::vector<ws::ModeEntry> modes = {
      {"rewind", [](const ws::Problem& P, ws::Result& R) { ws::run_rewind(ad, P, R); }},
      {"mono", [](const ws::Problem& P, ws::Result& R) { ws::run_mono(ad, P, R); }},
  };
  return ws::run_cli(argc, argv, WS_LIB_NAME, XAD_VERSION_STRING, modes);
}
