// SPDX-License-Identifier: MIT OR Apache-2.0
// Tests of the finishing stage. Every point it reports as valid is re-checked here with exact
// floating-point expansions (Shewchuk), not with the stage's own double-double code.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "core24_finish.h"
#include "core24_qp_capi.h"

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
int failures = 0;
void check(bool ok, const char* what) {
  if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

// Exact sum of FP64 terms: a list of non-overlapping partials (Shewchuk).
struct ExactSum {
  std::vector<double> p;
  void add(double x) {
    size_t k = 0;
    for (double y : p) {
      if (std::fabs(x) < std::fabs(y)) std::swap(x, y);
      const double hi = x + y, lo = y - (hi - x);
      if (lo != 0.0) p[k++] = lo;
      x = hi;
    }
    p.resize(k);
    p.push_back(x);
  }
  void mul(double a, double b) { const double h = a * b; add(h); add(std::fma(a, b, -h)); }
  double value() const { double s = 0; for (double v : p) s += v; return s; }
};

struct Csc { std::vector<int32_t> p{0}, i; std::vector<double> x; };
struct Qp {  // min 1/2 x'Px + q'x, Gx <= h, Ax = b, lb <= x <= ub
  int n = 0, mg = 0, ma = 0;
  Csc P, G, A;
  std::vector<double> q, h, b, lb, ub;
};
struct Point { std::vector<double> x, z, y, zb; };

Csc from_dense(const std::vector<std::vector<double>>& a, int rows, int cols) {
  Csc c;
  for (int j = 0; j < cols; ++j) {
    for (int r = 0; r < rows; ++r) if (a[r][j] != 0.0) { c.i.push_back(r); c.x.push_back(a[r][j]); }
    c.p.push_back(int32_t(c.i.size()));
  }
  return c;
}

// Largest exact residual: primal, dual, gap, and wrong-signed multipliers.
std::vector<double> residuals(const Qp& k, const Point& v) {
  std::vector<ExactSum> gx(k.mg), ax(k.ma), d(k.n);
  ExactSum gap;
  for (int j = 0; j < k.n; ++j) {
    d[j].add(k.q[j]); d[j].add(v.zb[j]); gap.mul(k.q[j], v.x[j]);
    for (int t = k.P.p[j]; t < k.P.p[j + 1]; ++t) {
      const int r = k.P.i[t];
      d[r].mul(k.P.x[t], v.x[j]);
      const double h = k.P.x[t] * v.x[j], e = std::fma(k.P.x[t], v.x[j], -h);
      gap.mul(h, v.x[r]); gap.mul(e, v.x[r]);
    }
    for (int t = k.G.p[j]; t < k.G.p[j + 1]; ++t) { gx[k.G.i[t]].mul(k.G.x[t], v.x[j]); d[j].mul(k.G.x[t], v.z[k.G.i[t]]); }
    for (int t = k.A.p[j]; t < k.A.p[j + 1]; ++t) { ax[k.A.i[t]].mul(k.A.x[t], v.x[j]); d[j].mul(k.A.x[t], v.y[k.A.i[t]]); }
  }
  double pr = 0, dr = 0, sg = 0;
  for (int i = 0; i < k.mg; ++i) { gx[i].add(-k.h[i]); pr = std::max(pr, gx[i].value()); gap.mul(k.h[i], v.z[i]); sg = std::max(sg, -v.z[i]); }
  for (int i = 0; i < k.ma; ++i) { ax[i].add(-k.b[i]); pr = std::max(pr, std::fabs(ax[i].value())); gap.mul(k.b[i], v.y[i]); }
  for (int j = 0; j < k.n; ++j) {
    pr = std::max({pr, k.lb[j] - v.x[j], v.x[j] - k.ub[j]});
    dr = std::max(dr, std::fabs(d[j].value()));
    if (v.zb[j] > 0) { if (std::isfinite(k.ub[j])) gap.mul(k.ub[j], v.zb[j]); else sg = std::max(sg, v.zb[j]); }
    if (v.zb[j] < 0) { if (std::isfinite(k.lb[j])) gap.mul(k.lb[j], v.zb[j]); else sg = std::max(sg, -v.zb[j]); }
  }
  return {pr, dr, std::fabs(gap.value()), sg};
}

Core24Finisher* open(const Qp& k, const Point& v, double tol) {
  return core24_finish_open(k.n, k.P.p.data(), k.P.i.data(), k.P.x.data(), k.q.data(),
                            k.mg, k.G.p.data(), k.G.i.data(), k.G.x.data(), k.h.data(),
                            k.ma, k.A.p.data(), k.A.i.data(), k.A.x.data(), k.b.data(), k.lb.data(), k.ub.data(),
                            tol, tol, tol, 10.0, v.x.data(), v.z.data(), v.y.data(), v.zb.data());
}
bool finish(const Qp& k, Core24Finisher* f, int variant, Point& out, double* metrics) {
  out = {std::vector<double>(k.n), std::vector<double>(k.mg), std::vector<double>(k.ma), std::vector<double>(k.n)};
  return core24_finish_variant(f, variant, 10.0, out.x.data(), out.z.data(), out.y.data(), out.zb.data(), metrics) == 1;
}

// A QP with a planted solution and a large objective, so that one ulp of the objective is far
// above the tolerance.
Qp planted(unsigned seed, Point& v) {
  std::mt19937_64 g(seed);
  std::normal_distribution<double> z;
  Qp k; k.n = 30; k.mg = 12; k.ma = 6;
  std::vector<std::vector<double>> B(k.n, std::vector<double>(8)), P(k.n, std::vector<double>(k.n)),
      G(k.mg, std::vector<double>(k.n)), A(k.ma, std::vector<double>(k.n));
  for (auto& r : B) for (double& w : r) w = z(g);
  for (int i = 0; i < k.n; ++i) for (int j = 0; j < k.n; ++j) {
    for (int t = 0; t < 8; ++t) P[i][j] += B[i][t] * B[j][t];
    if (i == j) P[i][j] += 1.0;
  }
  for (int i = 0; i < k.n; ++i) for (int j = 0; j < i; ++j) P[i][j] = P[j][i];
  for (auto& r : G) for (double& w : r) if (g() % 3 == 0) w = z(g);
  for (auto& r : A) for (double& w : r) if (g() % 3 == 0) w = z(g);
  k.P = from_dense(P, k.n, k.n); k.G = from_dense(G, k.mg, k.n); k.A = from_dense(A, k.ma, k.n);
  k.lb.assign(k.n, -kInf); k.ub.assign(k.n, kInf);
  v = {std::vector<double>(k.n), std::vector<double>(k.mg), std::vector<double>(k.ma), std::vector<double>(k.n)};
  for (double& w : v.x) w = 3000.0 * z(g);
  for (int i = 0; i < k.mg; ++i) if (i % 2) v.z[i] = 50.0 * std::fabs(z(g));
  for (double& w : v.y) w = 50.0 * z(g);
  for (int j = 0; j < 6; ++j) { v.x[j] = std::round(v.x[j]); if (j % 2) { k.ub[j] = v.x[j]; v.zb[j] = 20.0 + j; } else { k.lb[j] = v.x[j]; v.zb[j] = -20.0 - j; } }
  k.q.resize(k.n); k.h.resize(k.mg); k.b.resize(k.ma);
  for (int j = 0; j < k.n; ++j) {
    double s = v.zb[j];
    for (int i = 0; i < k.n; ++i) s += P[i][j] * v.x[i];
    for (int i = 0; i < k.mg; ++i) s += G[i][j] * v.z[i];
    for (int i = 0; i < k.ma; ++i) s += A[i][j] * v.y[i];
    k.q[j] = -s;
  }
  for (int i = 0; i < k.mg; ++i) { double s = 0; for (int j = 0; j < k.n; ++j) s += G[i][j] * v.x[j]; k.h[i] = v.z[i] > 0 ? s : s + 1.0; }
  for (int i = 0; i < k.ma; ++i) { double s = 0; for (int j = 0; j < k.n; ++j) s += A[i][j] * v.x[j]; k.b[i] = s; }
  return k;
}
}  // namespace

int main() {
  constexpr double tol = 1e-9;
  int start_misses = 0, valid = 0, distinct = 0;
  for (unsigned seed = 0; seed < 40; ++seed) {
    Point v, out, other;
    const Qp k = planted(seed, v);
    const auto before = residuals(k, v);
    start_misses += *std::max_element(before.begin(), before.end()) >= tol;
    Core24Finisher* f = open(k, v, tol);
    check(f != nullptr, "open");
    if (!f) continue;
    double m[4], m2[4];
    for (int variant = 0; variant < 16; ++variant) {
      if (!finish(k, f, variant, out, m)) continue;
      const auto r = residuals(k, out);
      check(*std::max_element(r.begin(), r.end()) < tol, "a point reported as valid is valid in exact arithmetic");
      check(std::fabs(r[0] - m[0]) < 1e-15 && std::fabs(r[1] - m[1]) < 1e-15 && std::fabs(r[2] - m[2]) < 1e-15, "reported residuals are the exact ones");
      ++valid;
      check(finish(k, f, variant, other, m2) && std::memcmp(out.x.data(), other.x.data(), sizeof(double) * out.x.size()) == 0, "the same variant gives the same bits");
      if (variant > 0) { finish(k, f, 0, other, m2); distinct += std::memcmp(out.x.data(), other.x.data(), sizeof(double) * out.x.size()) != 0; }
    }
    core24_finish_close(f);

    // Negative control: a point that is far from a solution must not be reported as valid.
    Point bad = v;
    bad.x[10] += 1.0;
    f = open(k, bad, tol);
    for (int variant = 0; f && variant < 4; ++variant) {
      if (!finish(k, f, variant, out, m)) continue;
      const auto r = residuals(k, out);
      check(*std::max_element(r.begin(), r.end()) < tol, "no false claim from a bad start");
    }
    core24_finish_close(f);
  }
  check(start_misses == 40, "the planted points miss the tolerance before finishing");
  check(valid >= 500, "the stage finds valid points");
  check(distinct >= 400, "variants give different points");
  {  // invalid input
    Point v; const Qp k = planted(1, v);
    Point nan = v; nan.x[0] = std::nan("");
    check(open(k, nan, tol) == nullptr, "NaN start is rejected");
    check(open(k, v, 0.0) == nullptr, "zero tolerance is rejected");
    check(open(k, v, std::nan("")) == nullptr, "NaN tolerance is rejected");
    core24_finish_close(nullptr);
  }
  std::printf("finish: %d of 40 starts missed 1e-9, %d of 640 variants valid, %d distinct\n", start_misses, valid, distinct);
  std::printf(failures ? "%d failure(s)\n" : "core24_finish: all checks passed\n", failures);
  return failures != 0;
}
