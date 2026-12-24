// SPDX-License-Identifier: MIT OR Apache-2.0
// Black-box tests of the C interface. Every accepted solution is re-checked by the separate C11 KKT verifier.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core24_qp_capi.h"
extern "C" {
#include "qp_kkt_verify.h"
}

namespace {
constexpr double kTol = 1e-8;  // requested from the solver and enforced by the verifier
int failures = 0;
void check(bool ok, const char* what) {
  if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

struct Csc { std::vector<int32_t> p{0}, i; std::vector<double> x; };
Csc from_dense(const std::vector<std::vector<double>>& a, int rows, int cols, bool upper) {
  Csc c;
  for (int j = 0; j < cols; ++j) {
    for (int r = 0; r < rows; ++r)
      if (a[r][j] != 0.0 && (!upper || r <= j)) { c.i.push_back(r); c.x.push_back(a[r][j]); }
    c.p.push_back(static_cast<int32_t>(c.i.size()));
  }
  return c;
}

struct Qp { int n, m; Csc P, A; std::vector<double> q, l, u; };
struct Out { int32_t rc; Core24Result r; std::vector<double> x, y; };

Out solve(const Qp& k) {
  Core24Settings s;
  core24_default_settings(&s);  // 1e-6 by default
  s.tol_primal = s.tol_dual = s.tol_gap = kTol;
  Out o{0, {}, std::vector<double>(k.n), std::vector<double>(k.m)};
  o.rc = core24_solve_qp_csc(k.n, k.m, k.P.p.data(), k.P.i.data(), k.P.x.data(), k.q.data(), k.A.p.data(), k.A.i.data(),
                             k.A.x.data(), k.l.data(), k.u.data(), &s, o.x.data(), o.y.data(), &o.r);
  return o;
}

int32_t verify(const Qp& k, const std::vector<double>& x, const std::vector<double>& y) {
  const QpCscProblem p{k.n, k.m, k.P.p.data(), k.P.i.data(), k.P.x.data(), k.q.data(), k.A.p.data(), k.A.i.data(),
                       k.A.x.data(), k.l.data(), k.u.data(), 1e19};
  std::vector<double> a(k.n), b(k.n), c(k.m);
  QpKktReport rep;
  return qp_kkt_verify(&p, x.data(), y.data(), kTol, kTol, kTol, a.data(), b.data(), c.data(), &rep);
}
}  // namespace

int main() {
  const double inf = 1e20;
  {  // min 1/2|x|^2 - x0 - x1, x0 + x1 = 1, x >= 0: x = (1/2, 1/2)
    const Qp k{2, 3, from_dense({{1, 0}, {0, 1}}, 2, 2, true), from_dense({{1, 1}, {1, 0}, {0, 1}}, 3, 2, false), {-1, -1}, {1, 0, 0}, {1, inf, inf}};
    const Out o = solve(k);
    check(o.r.status == CORE24_SOLVED && std::fabs(o.x[0] - 0.5) < 1e-7 && std::fabs(o.x[1] - 0.5) < 1e-7, "known solution");
    check(verify(k, o.x, o.y) == QP_VFY_OK, "verifier accepts the known solution");
    std::vector<double> bad = o.x;
    bad[0] += 1e-3;
    check(verify(k, bad, o.y) != QP_VFY_OK, "verifier rejects a perturbed solution");
  }
  {  // x >= 2 and x <= 1
    const Qp k{1, 2, from_dense({{1}}, 1, 1, true), from_dense({{1}, {1}}, 2, 1, false), {0}, {2, -inf}, {inf, 1}};
    check(solve(k).r.status == CORE24_PRIMAL_INFEASIBLE, "primal infeasible");
  }
  {  // P = -1 is not convex
    const Qp k{1, 1, from_dense({{-1}}, 1, 1, true), from_dense({{1}}, 1, 1, false), {0}, {-1}, {1}};
    check(solve(k).r.status == CORE24_NONCONVEX, "nonconvex");
  }
  {  // min -x, x >= 0 is unbounded
    const Qp k{1, 1, from_dense({{0}}, 1, 1, true), from_dense({{1}}, 1, 1, false), {-1}, {0}, {inf}};
    check(solve(k).r.status == CORE24_DUAL_INFEASIBLE, "dual infeasible");
  }
  {  // NaN input
    const Qp k{1, 1, from_dense({{1}}, 1, 1, true), from_dense({{1}}, 1, 1, false), {std::nan("")}, {0}, {1}};
    const Core24Result r = solve(k).r;
    check(r.status != CORE24_SOLVED && r.converged == 0, "NaN input is never reported as solved");
  }
  for (int seed = 0; seed < 40; ++seed) {  // long-only portfolios with a factor covariance
    std::mt19937_64 g(static_cast<unsigned>(seed));
    std::normal_distribution<double> z;
    const int n = 20 + seed, f = 4;
    std::vector<std::vector<double>> B(n, std::vector<double>(f)), P(n, std::vector<double>(n)), A(n + 1, std::vector<double>(n));
    for (auto& r : B) for (double& v : r) v = 0.1 * z(g);
    std::vector<double> q(n), l(n + 1, 0.0), u(n + 1, 0.2);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) for (int t = 0; t < f; ++t) P[i][j] += B[i][t] * B[j][t];
      P[i][i] += 0.01;
      q[i] = -0.01 * z(g);
      A[0][i] = 1.0;
      A[i + 1][i] = 1.0;
    }
    l[0] = u[0] = 1.0;
    const Qp k{n, n + 1, from_dense(P, n, n, true), from_dense(A, n + 1, n, false), q, l, u};
    const Out a = solve(k), b = solve(k);
    check(a.r.status == CORE24_SOLVED && verify(k, a.x, a.y) == QP_VFY_OK, "portfolio solved and verified");
    check(std::memcmp(a.x.data(), b.x.data(), sizeof(double) * a.x.size()) == 0, "repeated solve is bit-identical");
  }
  std::printf(failures ? "%d failure(s)\n" : "core24_qp: all checks passed\n", failures);
  return failures != 0;
}
