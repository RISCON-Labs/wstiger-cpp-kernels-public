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
  {  // min 1/2 x^2 + q x with 2 inequality rows, 1 equality row that does nothing, and a box; one bad entry each time
    const double nn = std::nan(""), oo = INFINITY;
    struct In {
      int32_t Pp[2] = {0, 1}, Pi[1] = {0}, Gp[2] = {0, 2}, Gi[2] = {0, 1}, Ap[2] = {0, 0}, Ai[1] = {0};
      double Px[1] = {1}, q[1] = {-1}, Gx[2] = {1, 1}, h[2] = {5, 6}, Ax[1] = {0}, b[1] = {0}, lb[1] = {-9}, ub[1] = {9};
    };
    const auto run = [](const In& k) {
      Core24Result r; double x = 0, z[2], y[1], zb[1];
      core24_solve_qp_qpsolvers(1, k.Pp, k.Pi, k.Px, k.q, 2, k.Gp, k.Gi, k.Gx, k.h, 1, k.Ap, k.Ai, k.Ax, k.b, k.lb, k.ub, nullptr,
                                &x, z, y, zb, &r);
      return r;
    };
    check(run(In{}).status == CORE24_SOLVED, "the unmodified problem is solved");
    const auto bad = [&](auto edit, const char* what, bool invalid = true) {
      In k; edit(k);
      const Core24Result r = run(k);
      check(r.converged == 0 && r.status != CORE24_SOLVED && (!invalid || r.status == CORE24_INVALID_INPUT), what);
    };
    bad([&](In& k) { k.Px[0] = nn; }, "NaN P");
    bad([&](In& k) { k.q[0] = nn; }, "NaN q");
    bad([&](In& k) { k.q[0] = oo; }, "infinite q");
    bad([&](In& k) { k.Gx[1] = nn; }, "NaN G");
    bad([&](In& k) { k.h[1] = nn; }, "NaN h in a duplicate row");
    bad([&](In& k) { k.Gp[1] = 1; k.h[1] = nn; }, "NaN h in an empty row");
    bad([&](In& k) { k.b[0] = nn; }, "NaN b");
    bad([&](In& k) { k.lb[0] = nn; k.q[0] = 1; }, "NaN lb");
    bad([&](In& k) { k.ub[0] = nn; }, "NaN ub");
    bad([&](In& k) { k.Pi[0] = 1; }, "row index of P out of range");
    bad([&](In& k) { k.Gi[1] = 5; }, "row index of G out of range");
    bad([&](In& k) { k.Gi[0] = -1; }, "negative row index");
    bad([&](In& k) { k.Ap[1] = 1; k.Ai[0] = 1; }, "row index of A out of range");
    bad([&](In& k) { k.Gp[1] = -1; }, "decreasing column pointers");
    bad([&](In& k) { k.lb[0] = oo; }, "lb = +inf", false);
    bad([&](In& k) { k.ub[0] = -oo; }, "ub = -inf", false);
    bad([&](In& k) { k.h[0] = -oo; }, "h = -inf", false);
    for (int side = 0; side < 2; ++side) {
      Qp k{1, 1, from_dense({{1}}, 1, 1, true), from_dense({{1}}, 1, 1, false), {0}, {0}, {1}};
      (side ? k.u : k.l)[0] = nn;
      check(solve(k).rc == CORE24_INVALID_INPUT, "NaN row bound");
      k.u[0] = 1; k.l[0] = 0; k.A.i[0] = 3;
      check(solve(k).rc == CORE24_INVALID_INPUT, "row index out of range");
    }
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
