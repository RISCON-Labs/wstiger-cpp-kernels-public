// SPDX-License-Identifier: MIT OR Apache-2.0
// wstiger-cpp-kernels bench_sota adapter: CoDiPack (SciCompKL/CoDiPack), four tape types.
//   jlin  codi::RealReverse             Jacobian tape, linear index management
//   jidx  codi::RealReverseIndex        Jacobian tape, reuse index management
//   plin  codi::RealReversePrimal       primal value tape, linear index management
//   pidx  codi::RealReversePrimalIndex  primal value tape, reuse index management
// WS_CODI_TAPE selects the tape; all CoDiPack configuration macros are left at their defaults.
#include <codi.hpp>

#include "ws/common.hpp"

#ifndef WS_CODI_TAPE
#define WS_CODI_TAPE 0
#endif
#if WS_CODI_TAPE == 0
using CodiReal = codi::RealReverse;
#define WS_LIB_NAME "codipack_jlin"
#elif WS_CODI_TAPE == 1
using CodiReal = codi::RealReverseIndex;
#define WS_LIB_NAME "codipack_jidx"
#elif WS_CODI_TAPE == 2
using CodiReal = codi::RealReversePrimal;
#define WS_LIB_NAME "codipack_plin"
#else
using CodiReal = codi::RealReversePrimalIndex;
#define WS_LIB_NAME "codipack_pidx"
#endif

namespace ws {
template <>
struct Val<CodiReal> {
  static double get(const CodiReal& x) { return x.getValue(); }
};
}  // namespace ws

#include "ws/drivers.hpp"

namespace {

struct Adapter {
  using Real = CodiReal;
  using Tape = Real::Tape;
  Tape& tape = Real::getTape();
  Tape::Position pos{};

  void begin() {
    tape.reset();
    tape.setActive();
  }
  void inputs(std::vector<Real>& X, const double* x) {
    for (size_t i = 0; i < X.size(); ++i) {
      X[i] = x[i];
      tape.registerInput(X[i]);
    }
  }
  void seed(Real& y, double w) {
    if (tape.isIdentifierActive(y.getIdentifier())) y.gradient() += w;
  }
  void reverse_all() { tape.evaluate(); }
  void grads(std::vector<Real>& X, double* g, bool accumulate) {
    for (size_t i = 0; i < X.size(); ++i) {
      const double d = X[i].getGradient();
      g[i] = accumulate ? g[i] + d : d;
    }
  }
  void mark() { pos = tape.getPosition(); }
  void reverse_to_mark(Real& y) {
    if (!tape.isIdentifierActive(y.getIdentifier())) return;
    y.setGradient(1.0);
    tape.evaluate(tape.getPosition(), pos);
  }
  void rewind_to_mark() { tape.resetTo(pos); }
  void reverse_from_mark() { tape.evaluate(pos, tape.getZeroPosition()); }
  void stats(ws::Result& R) {
#if WS_CODI_TAPE == 0 || WS_CODI_TAPE == 1
    const uint64_t st = uint64_t(tape.getParameter(codi::TapeParameters::StatementSize));
    const uint64_t jc = uint64_t(tape.getParameter(codi::TapeParameters::JacobianSize));
    R.tape_nodes = std::max<uint64_t>(R.tape_nodes, st);
    R.tape_entries = std::max<uint64_t>(R.tape_entries, jc);
    // Jacobian tape payload: 1 byte per statement, (double, int) per argument, double per adjoint slot
    R.tape_bytes = std::max<uint64_t>(R.tape_bytes, st * (1 + sizeof(double)) + jc * (sizeof(double) + sizeof(int)));
#else
    (void)R;
#endif
  }
  void end() { tape.setPassive(); }
};

}  // namespace

int main(int argc, char** argv) {
  static Adapter ad;
  const std::vector<ws::ModeEntry> modes = {
      {"rewind", [](const ws::Problem& P, ws::Result& R) { ws::run_rewind(ad, P, R); }},
      {"mono", [](const ws::Problem& P, ws::Result& R) { ws::run_mono(ad, P, R); }},
  };
  const std::string ver = std::to_string(CODI_MAJOR_VERSION) + "." + std::to_string(CODI_MINOR_VERSION) + "." +
                          std::to_string(CODI_BUILD_VERSION);
  return ws::run_cli(argc, argv, WS_LIB_NAME, ver, modes);
}
