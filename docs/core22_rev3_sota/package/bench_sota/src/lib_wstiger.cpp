// SPDX-License-Identifier: MIT OR Apache-2.0
// wstiger-cpp-kernels bench_sota adapter: Core 22 AAD (qc::aad::AD statement tape).
// The same source is compiled against the current header (wstiger_v3, layout revision 3) and
// against the archived headers in bench_sota/ref/qc_v2 (wstiger_v2, revision 2) and
// bench_sota/ref/qc_v1 (wstiger_v1, revision 1); WS_LIB_NAME selects the label.
#include <optional>

#include "qc/aad.hpp"
#include "ws/common.hpp"

namespace ws {
template <>
struct Val<qc::aad::AD> {
  static double get(const qc::aad::AD& x) { return x.value(); }
};
}  // namespace ws

#include "ws/drivers.hpp"

#ifndef WS_LIB_NAME
#define WS_LIB_NAME "wstiger_v3"
#endif

namespace {

struct Adapter {
  using Real = qc::aad::AD;
  using Tape = qc::aad::Tape;
  Tape tape;
  std::optional<qc::aad::UseTape> use;
  Tape::Mark mk;

  void begin() {
    tape.clear();
    use.emplace(tape);
  }
  void inputs(std::vector<Real>& X, const double* x) {
    for (size_t i = 0; i < X.size(); ++i) {
      X[i] = x[i];
      X[i].make_input();
    }
  }
  void seed(Real& y, double w) {
    if (y.node() != Tape::kPassive) y.adjoint() += w;
  }
  void reverse_all() { tape.propagate_all(); }
  void grads(std::vector<Real>& X, double* g, bool accumulate) {
    for (size_t i = 0; i < X.size(); ++i) {
      const double d = X[i].adjoint();  // identity-checked accessor
      g[i] = accumulate ? g[i] + d : d;
    }
  }
  void mark() { mk = tape.mark(); }
  void reverse_to_mark(Real& y) {
    if (y.node() == Tape::kPassive) return;
    y.adjoint() = 1.0;
    tape.propagate_to(mk);
  }
  void rewind_to_mark() { tape.rewind(mk); }
  void reverse_from_mark() {
    if (mk.nodes() > 0) tape.propagate(Tape::Node(mk.nodes()) - 1, 0);
  }
  void stats(ws::Result& R) {
    R.tape_nodes = std::max<uint64_t>(R.tape_nodes, tape.nodes());
    R.tape_entries = std::max<uint64_t>(R.tape_entries, tape.entries());
    R.tape_bytes = std::max<uint64_t>(R.tape_bytes, tape.bytes());
  }
  void end() { use.reset(); }
};

}  // namespace

int main(int argc, char** argv) {
  static Adapter ad;
  const std::vector<ws::ModeEntry> modes = {
      {"rewind", [](const ws::Problem& P, ws::Result& R) { ws::run_rewind(ad, P, R); }},
      {"mono", [](const ws::Problem& P, ws::Result& R) { ws::run_mono(ad, P, R); }},
  };
#if !defined(QC_AAD_LAYOUT_REVISION)
  const char* ver = "core22-layout-rev1";
#elif QC_AAD_LAYOUT_REVISION == 2
  const char* ver = "core22-layout-rev2";
#elif QC_AAD_LAYOUT_REVISION == 3
  const char* ver = "core22-layout-rev3";
#else
#error "unknown QC_AAD_LAYOUT_REVISION"
#endif
  return ws::run_cli(argc, argv, WS_LIB_NAME, ver, modes);
}
