// SPDX-License-Identifier: MIT OR Apache-2.0
// wstiger-cpp-kernels bench_sota adapter: Enzyme (EnzymeAD/Enzyme), LLVM-level reverse mode.
//
// STATUS: harness specification. This file is compiled only with -DENABLE_ENZYME=ON and an
// Enzyme clang plugin (ClangEnzyme-<llvm>.so/.dylib). It has NOT been compiled or run on the
// development host (no Enzyme plugin is installed there), so no Enzyme number exists in this
// package. scripts/setup_enzyme_linux.sh builds the plugin on a Linux x86_64 / ARM64 VM.
//
// Enzyme differentiates the plain-double evaluation of the SAME workload templates
// (ws::evaluate<double>), so there is no tape adapter: one mode, `reverse`.
//   F(P, x, out):  *out = (1/B) sum_j sample(setup(x), xi_j)
//   __enzyme_autodiff(F, const P, dup(x, dx), dup(out, dout = 1))  ->  dx = dF/dx, *out = F
#include "ws/common.hpp"
#include "ws/drivers.hpp"

extern int enzyme_dup;
extern int enzyme_const;
template <typename Ret, typename... Args>
Ret __enzyme_autodiff(void*, Args...);

namespace {

void objective(const ws::Problem* P, const double* x, double* out) { *out = ws::evaluate<double>(*P, x); }

void run_reverse(const ws::Problem& P, ws::Result& R) {
  std::vector<double> dx(P.n, 0.0);
  double out = 0.0, dout = 1.0;
  {
    ws::ReverseTimer rt;  // Enzyme interleaves the primal and the adjoint; the whole call is one phase
    __enzyme_autodiff<void>(reinterpret_cast<void*>(objective), enzyme_const, &P, enzyme_dup, P.x.data(), dx.data(),
                            enzyme_dup, &out, &dout);
  }
  R.value = out;
  for (size_t i = 0; i < P.n; ++i) R.grad[i] = dx[i];
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<ws::ModeEntry> modes = {
      {"reverse", [](const ws::Problem& P, ws::Result& R) { run_reverse(P, R); }},
  };
#ifndef WS_ENZYME_VERSION
#define WS_ENZYME_VERSION "unknown"
#endif
  return ws::run_cli(argc, argv, "enzyme", WS_ENZYME_VERSION, modes);
}
