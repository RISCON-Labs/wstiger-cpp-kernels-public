// SPDX-License-Identifier: MIT OR Apache-2.0
// Tests of the finishing stage. Every point it reports as valid is re-checked here with exact
// floating-point expansions (Shewchuk), not with the stage's own double-double code.
#include <algorithm>
#include <chrono>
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
  for (int i = 0; i < k.mg; ++i) { if (k.h[i] == kInf) { sg = std::max(sg, std::fabs(v.z[i])); continue; } gx[i].add(-k.h[i]); pr = std::max(pr, gx[i].value()); gap.mul(k.h[i], v.z[i]); sg = std::max(sg, -v.z[i]); }
  for (int i = 0; i < k.ma; ++i) { ax[i].add(-k.b[i]); pr = std::max(pr, std::fabs(ax[i].value())); gap.mul(k.b[i], v.y[i]); }
  for (int j = 0; j < k.n; ++j) {
    pr = std::max({pr, k.lb[j] - v.x[j], v.x[j] - k.ub[j]});
    dr = std::max(dr, std::fabs(d[j].value()));
    if (v.zb[j] > 0) { if (std::isfinite(k.ub[j])) gap.mul(k.ub[j], v.zb[j]); else sg = std::max(sg, v.zb[j]); }
    if (v.zb[j] < 0) { if (std::isfinite(k.lb[j])) gap.mul(k.lb[j], v.zb[j]); else sg = std::max(sg, -v.zb[j]); }
  }
  return {pr, dr, std::fabs(gap.value()), sg};
}

Core24Finisher* open(const Qp& k, const Point& v, double tol, double limit = 10.0) {
  return core24_finish_open(k.n, k.P.p.data(), k.P.i.data(), k.P.x.data(), k.q.data(),
                            k.mg, k.G.p.data(), k.G.i.data(), k.G.x.data(), k.h.data(),
                            k.ma, k.A.p.data(), k.A.i.data(), k.A.x.data(), k.b.data(), k.lb.data(), k.ub.data(),
                            tol, tol, tol, limit, v.x.data(), v.z.data(), v.y.data(), v.zb.data());
}
bool finish(const Qp& k, Core24Finisher* f, int variant, Point& out, double* metrics, double limit = 10.0) {
  out = {std::vector<double>(k.n), std::vector<double>(k.mg), std::vector<double>(k.ma), std::vector<double>(k.n)};
  return core24_finish_variant(f, variant, limit, out.x.data(), out.z.data(), out.y.data(), out.zb.data(), metrics) == 1;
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
    const double nn = std::nan("");
    const auto rejected = [&](auto change, const char* what) {
      Qp c = k; Point w = v; change(c, w);
      Core24Finisher* f = open(c, w, tol);
      check(f == nullptr, what);
      core24_finish_close(f);
    };
    rejected([&](Qp& c, Point&) { c.q[3] = nn; }, "NaN q is rejected");
    rejected([&](Qp& c, Point&) { c.P.x[3] = nn; }, "NaN P is rejected");
    rejected([&](Qp& c, Point&) { c.G.x[3] = nn; }, "NaN G is rejected");
    rejected([&](Qp& c, Point&) { c.A.x[3] = kInf; }, "infinite A is rejected");
    rejected([&](Qp& c, Point&) { c.h[3] = nn; }, "NaN h is rejected");
    rejected([&](Qp& c, Point&) { c.h[3] = -kInf; }, "h = -inf is rejected");
    rejected([&](Qp& c, Point&) { c.b[3] = nn; }, "NaN b is rejected");
    rejected([&](Qp& c, Point&) { c.lb[3] = nn; }, "NaN lb is rejected");
    rejected([&](Qp& c, Point&) { c.ub[3] = nn; }, "NaN ub is rejected");
    rejected([&](Qp& c, Point&) { c.ub[3] = -kInf; }, "ub = -inf is rejected");
    rejected([&](Qp& c, Point&) { c.P.x[3] = 1e160; }, "values too large for exact products are rejected");
    rejected([&](Qp&, Point& w) { w.z[3] = nn; }, "NaN z is rejected");
    rejected([&](Qp&, Point& w) { w.y[3] = nn; }, "NaN y is rejected");
    rejected([&](Qp&, Point& w) { w.zb[3] = nn; }, "NaN z_box is rejected");
    rejected([&](Qp& c, Point&) { c.G.i[3] = c.mg; }, "a row index out of range is rejected");
    rejected([&](Qp& c, Point&) { c.A.i[3] = -1; }, "a negative row index is rejected");
    rejected([&](Qp& c, Point&) { c.P.p[1] = c.P.p[2] + 1; }, "decreasing column pointers are rejected");
    const double one = 1.0, five = 5.0; double out = 0, m[4];
    check(core24_finish_open(1, nullptr, nullptr, nullptr, &one, 1, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr,
                             nullptr, nullptr, tol, tol, tol, 1, &five, nullptr, nullptr, nullptr) == nullptr, "missing G and h are rejected");
    // All data finite, but the products are huge or overflow. The solution is x = 0.
    for (double big : {1e160, 1e60, 1e59}) {
      const int32_t p[2] = {0, 1}, i[1] = {0}; const double zero = 0.0;
      Core24Finisher* f = core24_finish_open(1, p, i, &big, &zero, 0, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, tol, tol, tol, 1, &big, nullptr, nullptr, nullptr);
      check((f != nullptr) == (big <= 1e60), "only magnitudes up to 1e60 are accepted");
      if (f && core24_finish_variant(f, 0, 1, &out, nullptr, nullptr, nullptr, m) == 1)
        check(std::fabs(big * out) < tol && std::fabs(big * out * out) < tol, "no false claim at huge magnitudes");
      core24_finish_close(f);
    }
  }
  {  // the only solution is x = 1.4e211, where double-double products lose their low part
    const int32_t zero[2] = {0, 0}, ptr[2] = {0, 1}, idx[1] = {0};
    const double a = 1e-200, b = 142857142857.14285, q = 0, x0 = 0;
    double out = 0, m[4];
    Core24Finisher* f = core24_finish_open(1, zero, nullptr, nullptr, &q, 0, nullptr, nullptr, nullptr, nullptr, 1, ptr, idx, &a, &b,
                                           nullptr, nullptr, tol, tol, tol, 1, &x0, nullptr, nullptr, nullptr);
    check(!f || core24_finish_variant(f, 0, 1, &out, nullptr, nullptr, nullptr, m) == 0, "no claim when the point itself is out of range");
    core24_finish_close(f);
  }
  {  // finite values that mean "no bound"
    Point v, a, b; const Qp k = planted(4, v);
    Qp e = k;
    for (double& t : e.lb) if (t == -kInf) t = -1e100;
    for (double& t : e.ub) if (t == kInf) t = 1e300;
    double m[4];
    Core24Finisher* f = open(k, v, tol); Core24Finisher* g = open(e, v, tol);
    check(f && g && finish(k, f, 1, a, m) && finish(e, g, 1, b, m) && a.x == b.x, "a huge bound is treated as no bound");
    core24_finish_close(f); core24_finish_close(g);
  }
  {  // problem shapes: no inequality rows, no equality rows, fixed variables, disabled rows
    int found = 0;
    for (int shape = 0; shape < 4; ++shape) for (unsigned seed = 100; seed < 110; ++seed) {
      Point v, out; Qp k = planted(seed, v);
      const auto drop = [&](Csc& m, std::vector<double>& rhs, std::vector<double>& mult, int& rows) {  // move the multiplier term into q
        for (int j = 0; j < k.n; ++j) for (int t = m.p[j]; t < m.p[j + 1]; ++t) k.q[j] += m.x[t] * mult[m.i[t]];
        m = Csc{}; m.p.assign(k.n + 1, 0); rhs.clear(); mult.clear(); rows = 0;
      };
      if (shape == 0) drop(k.G, k.h, v.z, k.mg);
      if (shape == 1) drop(k.A, k.b, v.y, k.ma);
      if (shape == 2) for (int j = 0; j < 6; ++j) k.lb[j] = k.ub[j] = v.x[j];
      if (shape == 3) for (int i = 0; i < k.mg; i += 2) k.h[i] = kInf;  // these rows have z = 0
      Core24Finisher* f = open(k, v, tol);
      check(f != nullptr, "open, other shapes");
      double m[4];
      for (int variant = 0; f && variant < 4; ++variant) {
        if (!finish(k, f, variant, out, m)) continue;
        const auto r = residuals(k, out);
        check(*std::max_element(r.begin(), r.end()) < tol, "a valid point in every problem shape");
        ++found;
      }
      core24_finish_close(f);
    }
    check(found >= 120, "the stage finds valid points in every problem shape");
  }
  {  // time limits
    Point v, a, b; const Qp k = planted(2, v);
    double m[4];
    for (double limit : {1e10, kInf, 0.0}) {
      Core24Finisher* f = open(k, v, tol, limit);
      Core24Finisher* g = open(k, v, tol);
      check(finish(k, f, 1, a, m, limit) && finish(k, g, 1, b, m) && std::memcmp(a.x.data(), b.x.data(), sizeof(double) * a.x.size()) == 0,
            "a very large, infinite or zero limit does not stop the stage");
      core24_finish_close(f); core24_finish_close(g);
    }
    const int n = 500;  // dense, with every residual violated: hours of repair without a limit
    std::mt19937_64 g(3); std::normal_distribution<double> z;
    Qp d; d.n = n; d.mg = n / 2; d.lb.assign(n, -kInf); d.ub.assign(n, kInf); d.q.assign(n, 1.0); d.h.assign(d.mg, -1.0);
    std::vector<std::vector<double>> P(n, std::vector<double>(n)), G(d.mg, std::vector<double>(n));
    for (int i = 0; i < n; ++i) for (int j = 0; j <= i; ++j) P[i][j] = P[j][i] = z(g) + (i == j ? 100.0 : 0.0);
    for (auto& r : G) for (double& w : r) w = z(g);
    d.P = from_dense(P, n, n); d.G = from_dense(G, d.mg, n); d.A.p.assign(n + 1, 0);
    Point s{std::vector<double>(n, 1.0), std::vector<double>(d.mg, 1.0), {}, std::vector<double>(n)};
    const auto t0 = std::chrono::steady_clock::now();
    core24_finish_close(open(d, s, tol, 0.05));
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    check(took < 1.0, "a limit of 0.05 s ends the repair of a dense problem within 1 s");
    std::printf("time limit 0.05 s: %.3f s\n", took);
  }
  std::printf("finish: %d of 40 starts missed 1e-9, %d of 640 variants valid, %d distinct\n", start_misses, valid, distinct);
  std::printf(failures ? "%d failure(s)\n" : "core24_finish: all checks passed\n", failures);
  return failures != 0;
}
