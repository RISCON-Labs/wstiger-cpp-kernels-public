// SPDX-License-Identifier: MIT OR Apache-2.0
// Golden-bit test. A speed change must not move a single bit of any answer, so this hashes the status,
// iteration count, x, and y of 1,276 generated cases and compares with the hashes of the v6.15.0 sources.
// The problems use integer arithmetic scaled by powers of two, so every platform builds the same input.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "core24_qp_capi.h"

namespace {
struct Rng {  // splitmix64
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  int upto(int k) { return int(next() % uint64_t(k)); }
  double coef() { return double(int(next() % 513) - 256) / 64.0; }  // -4..4 in steps of 1/64
};
struct Hash {  // FNV-1a
  uint64_t h = 0xcbf29ce484222325ULL;
  void add(const void* p, size_t n) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ULL;
  }
};
struct Csc { std::vector<int32_t> p{0}, i; std::vector<double> x; };
Csc from_columns(const std::vector<std::vector<double>>& c) {
  Csc m;
  for (const auto& col : c) {
    for (size_t r = 0; r < col.size(); ++r) if (col[r] != 0.0) { m.i.push_back(int32_t(r)); m.x.push_back(col[r]); }
    m.p.push_back(int32_t(m.i.size()));
  }
  return m;
}

// Families: 0 sparse, 1 dense, 2 equalities only, 3 LP, 4 boxes and one-sided rows, 5 free rows, 6 repeated and dependent rows, 7 infeasible.
uint64_t solve(int family, int seed, double tol) {
  Rng g{uint64_t(family) * 1000003u + uint64_t(seed)};
  const int n = 2 + g.upto(seed % 4 == 3 ? 90 : 24);
  const int fill = family == 1 ? n : 3;
  std::vector<std::vector<double>> P(n, std::vector<double>(n, 0.0)), A(n);
  if (family != 3) {
    for (int k = 0; k < n; ++k) {
      std::vector<std::pair<int, double>> v;
      for (int t = 0; t < fill; ++t) v.push_back({g.upto(n), g.coef()});
      for (auto& a : v) for (auto& b : v) if (a.first <= b.first) P[b.first][a.first] += a.second * b.second;
    }
    for (int j = 0; j < n; ++j) P[j][j] += 1.0;
  }
  std::vector<double> q(n), x0(n), l, u;
  for (double& v : q) v = g.coef();
  for (double& v : x0) v = family == 3 ? double(g.upto(3)) : g.coef();
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> row(n);
  auto add = [&](double below, double above) {
    double ax = 0.0;
    for (int j = 0; j < n; ++j) { ax += row[j] * x0[j]; A[j].push_back(row[j]); }
    l.push_back(ax - below);
    u.push_back(ax + above);
  };
  const int rows = family == 2 ? 1 + n / 3 : 1 + g.upto(n + 4);
  for (int i = 0; i < rows; ++i) {
    if (family != 6 || i == 0 || g.upto(3)) {
      std::fill(row.begin(), row.end(), 0.0);
      for (int t = 0; t < fill; ++t) row[g.upto(n)] = g.coef();
    } else {
      for (double& v : row) v *= -2.0;
    }
    const double a = double(g.upto(9)) / 4.0, b = double(1 + g.upto(8)) / 4.0;
    const int kind = g.upto(4);
    if (family == 2 || (kind == 0 && i < n / 3)) add(0.0, 0.0);
    else if (family == 5 && kind == 1) add(inf, inf);
    else if (kind == 2) add(a, inf);
    else if (kind == 3) add(inf, b);
    else add(a, b);
  }
  if (family == 7) { add(-1.0, inf); add(inf, -1.0); }
  if (family == 0 || family == 3 || family == 4) {
    for (int j = 0; j < n; ++j) {
      std::fill(row.begin(), row.end(), 0.0);
      row[j] = family == 4 && g.upto(4) == 0 ? -2.0 : 1.0;
      if (family == 3) { for (int k = 0; k < n; ++k) A[k].push_back(row[k]); l.push_back(0.0); u.push_back(8.0); }
      else if (g.upto(3) == 0) add(0.5, inf);
      else add(double(g.upto(3)), 1.0);
    }
  }
  const Csc p = from_columns(P), a = from_columns(A);
  Core24Settings s;
  core24_default_settings(&s);
  s.tol_primal = s.tol_dual = s.tol_gap = tol;
  std::vector<double> x(n, 0.0), y(l.size(), 0.0);
  Core24Result r;
  std::memset(&r, 0, sizeof r);
  const int32_t status = core24_solve_qp_csc(n, int32_t(l.size()), p.p.data(), p.i.data(), p.x.data(), q.data(), a.p.data(), a.i.data(),
                                             a.x.data(), l.data(), u.data(), &s, x.data(), y.data(), &r);
  Hash h;
  h.add(&status, sizeof status);
  h.add(&r.iters, sizeof r.iters);
  h.add(x.data(), 8 * x.size());
  h.add(y.data(), 8 * y.size());
  return h.h;
}

constexpr uint64_t kGolden[8] = {0x7e04c7520f9edea9ULL, 0xd69d36fb383ef7faULL, 0x9e42cf7d522ce2adULL, 0x41f548bab55c0ca0ULL,
                                  0x1af421d1814d2aeeULL, 0x24f612ece9fad27bULL, 0x8c1c46e0ec42a5ecULL, 0xe072716192172668ULL};
}  // namespace

int main() {
  int failures = 0;
  for (int family = 0; family < 8; ++family) {
    Hash all;
    for (int seed = 0; seed < 40; ++seed) {
      // This one reaches std::hypot, whose last bit differs between glibc and the macOS math library.
      if (family == 3 && seed == 22) continue;
      for (double tol : {1.0, 0x1p-10, 0x1p-20, 0x1p-30}) {
        const uint64_t h = solve(family, seed, tol);
        all.add(&h, sizeof h);
      }
    }
    if (all.h != kGolden[family]) {
      ++failures;
      std::printf("FAIL family %d: 0x%016llxULL\n", family, static_cast<unsigned long long>(all.h));
    }
  }
  if (!failures) std::printf("1276 answers match v6.15.0 bit for bit\n");
  return failures != 0;
}
