// SPDX-License-Identifier: MIT OR Apache-2.0
// wstiger-cpp-kernels bench_sota adapter: CppAD (coin-or/CppAD), CppAD::AD<double>.
//   mono        tape setup + all samples once, one Reverse(1)
//   checkpoint  retape every sample with the setup values as independents, then chain
//   replay      tape ONE sample with the setup values as independents and the sample data as
//               dynamic parameters (pos_part recorded as CondExpGt, so the tape is valid for
//               every sample); per sample new_dynamic + Forward(0) + Reverse(1); then chain
//   replay_opt  replay with ADFun::optimize() applied to the sample tape (its cost is timed)
#include <cppad/cppad.hpp>

#include "ws/common.hpp"

namespace ws {
inline bool g_cppad_condexp = false;
template <>
struct Val<CppAD::AD<double>> {
  static double get(const CppAD::AD<double>& x) { return CppAD::Value(CppAD::Var2Par(x)); }
};
template <>
struct Ops<CppAD::AD<double>> {
  static CppAD::AD<double> pos_part(const CppAD::AD<double>& x) {
    const CppAD::AD<double> zero(0.0);
    if (g_cppad_condexp) return CppAD::CondExpGt(x, zero, x, zero);
    return Val<CppAD::AD<double>>::get(x) > 0.0 ? x : zero;
  }
};
}  // namespace ws

#include "ws/drivers.hpp"

namespace {

using AD = CppAD::AD<double>;

struct Adapter {
  using Real = AD;
  std::vector<Real>* xin = nullptr;
  std::vector<Real> deps;
  std::vector<double> wts, g, xval;
  CppAD::ADFun<double> f;

  void begin() {
    deps.clear();
    wts.clear();
    g.clear();
    xin = nullptr;
  }
  void inputs(std::vector<Real>& X, const double* x) {
    for (size_t i = 0; i < X.size(); ++i) X[i] = x[i];
    xval.assign(x, x + X.size());
    CppAD::Independent(X);
    xin = &X;
  }
  void seed(Real& y, double w) {
    deps.push_back(y);
    wts.push_back(w);
  }
  void reverse_all() {
    // Dependent() stops the recording but stores no Taylor coefficients; Reverse(1) needs the
    // zero-order sweep first.
    f.Dependent(*xin, deps);
    f.Forward(0, xval);
    g = f.Reverse(1, wts);
  }
  void grads(std::vector<Real>& X, double* out, bool accumulate) {
    for (size_t i = 0; i < X.size(); ++i) out[i] = accumulate ? out[i] + g[i] : g[i];
  }
  void stats(ws::Result&) {}
  void end() {}
};

void run_replay(const ws::Problem& P, ws::Result& R, bool optimize) {
  std::vector<double> sv(P.q), gs(P.q, 0.0);
  ws::setup<double>(P, P.x.data(), sv.data());
  CppAD::ADFun<double> f;
  {
    std::vector<AD> S(P.q), XI(P.r), Y(1);
    for (size_t k = 0; k < P.q; ++k) S[k] = sv[k];
    for (size_t i = 0; i < P.r; ++i) XI[i] = P.data[i];
    CppAD::Independent(S, XI);
    ws::g_cppad_condexp = true;
    Y[0] = ws::sample<AD, AD>(P, S.data(), XI.data());
    ws::g_cppad_condexp = false;
    f.Dependent(S, Y);
  }
  if (optimize) f.optimize();
  R.tape_nodes = std::max<uint64_t>(R.tape_nodes, uint64_t(f.size_op()));
  std::vector<double> xi(P.r), w(1, 1.0);
  double acc = 0.0;
  for (size_t j = 0; j < P.B; ++j) {
    const double* row = P.sample_data(j);
    xi.assign(row, row + P.r);
    f.new_dynamic(xi);
    const std::vector<double> y = f.Forward(0, sv);
    acc += y[0];
    ws::ReverseTimer rt;
    const std::vector<double> gj = f.Reverse(1, w);
    for (size_t k = 0; k < P.q; ++k) gs[k] += gj[k];
  }
  {
    std::vector<AD> X(P.n), S(P.q);
    for (size_t i = 0; i < P.n; ++i) X[i] = P.x[i];
    CppAD::Independent(X);
    ws::setup<AD>(P, X.data(), S.data());
    CppAD::ADFun<double> h;
    h.Dependent(X, S);
    h.Forward(0, P.x);
    ws::ReverseTimer rt;
    const std::vector<double> gx = h.Reverse(1, gs);
    const double inv_b = 1.0 / double(P.B);
    for (size_t i = 0; i < P.n; ++i) R.grad[i] = gx[i] * inv_b;
    R.value = acc * inv_b;
  }
}

}  // namespace

int main(int argc, char** argv) {
  static Adapter ad;
  const std::vector<ws::ModeEntry> modes = {
      {"mono", [](const ws::Problem& P, ws::Result& R) { ws::run_mono(ad, P, R); }},
      {"checkpoint", [](const ws::Problem& P, ws::Result& R) { ws::run_checkpoint(ad, P, R); }},
      {"replay", [](const ws::Problem& P, ws::Result& R) { run_replay(P, R, false); }},
      {"replay_opt", [](const ws::Problem& P, ws::Result& R) { run_replay(P, R, true); }},
  };
  return ws::run_cli(argc, argv, "cppad", CPPAD_PACKAGE_STRING, modes);
}
