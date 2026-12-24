// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/sparse.hpp - compressed sparse column (CSC) matrices with fail-closed structural
// validation (validate_csc, from_triplets, permute_upper); the matrix-vector kernels
// (gaxpy, gatxpy, symv_upper) are unchecked and require a validated Csc and sized buffers.
//
// Symmetric matrices are stored as their upper triangle (row <= col),
// diagonal included, the convention used by most QP solvers.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qc::sp {

using std::int32_t;
using std::int64_t;
using std::size_t;
using std::uint32_t;
using std::uint64_t;

using idx = int32_t;

// Overflow-free check that a container's size_t length equals a non-negative idx dimension.
inline bool size_matches_idx(size_t sz, idx expected) {
  return expected >= 0 && sz == static_cast<size_t>(expected);
}

struct Csc {
  idx m = 0, n = 0;
  std::vector<idx> p;     // column pointers, size n+1
  std::vector<idx> i;     // row indices, strictly increasing within each column
  std::vector<double> x;  // values
  idx nnz() const {
    if (n < 0) throw std::out_of_range("sparse: negative matrix column count in nnz()");
    if (p.empty()) {
      if (n != 0) throw std::out_of_range("sparse: p.size() != n + 1 in nnz()");
      return 0;
    }
    if (p.size() != size_t(n) + 1) throw std::out_of_range("sparse: p.size() != n + 1 in nnz()");
    return p[size_t(n)];
  }
};

struct Triplet { idx r, c; double v; };

// Fail-closed structural validator for CSC matrices.
inline void validate_csc(const Csc& A, bool require_upper_triangle = false) {
  if (A.m < 0 || A.n < 0) throw std::invalid_argument("sparse: negative matrix dimension");
  if (require_upper_triangle && A.m != A.n)
    throw std::invalid_argument("sparse: upper-triangle matrix must be square");
  const size_t n_u = size_t(A.n);
  if (A.p.size() != n_u + 1) throw std::invalid_argument("sparse: p.size() != n + 1");
  if (A.p[0] != 0) throw std::invalid_argument("sparse: p[0] != 0");
  if (A.i.size() != A.x.size()) throw std::invalid_argument("sparse: i.size() != x.size()");
  for (size_t j = 0; j < n_u; ++j) {
    if (A.p[j] < 0 || A.p[j + 1] < A.p[j])
      throw std::invalid_argument("sparse: non-monotone or negative column pointers");
  }
  const size_t nnz = size_t(A.p[n_u]);
  if (nnz != A.i.size()) throw std::invalid_argument("sparse: p[n] != i.size()");
  for (idx j = 0; j < A.n; ++j) {
    idx prev_r = -1;
    for (idx k = A.p[size_t(j)]; k < A.p[size_t(j) + 1]; ++k) {
      const idx r = A.i[size_t(k)];
      if (r < 0 || r >= A.m) throw std::invalid_argument("sparse: row index out of range");
      if (r <= prev_r) throw std::invalid_argument("sparse: row indices not strictly sorted within column");
      if (require_upper_triangle && r > j)
        throw std::invalid_argument("sparse: lower-triangle entry in upper-triangle matrix");
      prev_r = r;
    }
  }
}

// Build CSC from triplets; validates coordinates and checked wide sizes, sums duplicates, sorts per column.
inline Csc from_triplets(idx m, idx n, std::vector<Triplet> t) {
  if (m < 0 || n < 0) throw std::invalid_argument("sparse: negative dimensions in from_triplets");
  for (const auto& e : t) {
    if (e.r < 0 || e.r >= m || e.c < 0 || e.c >= n)
      throw std::invalid_argument("sparse: triplet coordinate out of range");
  }
  std::sort(t.begin(), t.end(), [](const Triplet& a, const Triplet& b) {
    return a.c != b.c ? a.c < b.c : a.r < b.r;
  });
  Csc A;
  A.m = m; A.n = n;
  const size_t n_u = size_t(n);
  std::vector<size_t> col_cnt(n_u, 0);
  A.i.reserve(t.size());
  A.x.reserve(t.size());
  for (size_t k = 0; k < t.size(); ++k) {
    if (!A.i.empty() && k > 0 && t[k].c == t[k - 1].c && t[k].r == t[k - 1].r) {
      A.x.back() += t[k].v;
      continue;
    }
    if (A.i.size() >= size_t(std::numeric_limits<idx>::max()))
      throw std::overflow_error("sparse: nnz exceeds idx capacity");
    A.i.push_back(t[k].r);
    A.x.push_back(t[k].v);
    ++col_cnt[size_t(t[k].c)];
  }
  A.p.resize(n_u + 1);
  size_t acc = 0;
  A.p[0] = 0;
  for (size_t j = 0; j < n_u; ++j) {
    if (col_cnt[j] > size_t(std::numeric_limits<idx>::max()) - acc)
      throw std::overflow_error("sparse: column pointer overflow");
    acc += col_cnt[j];
    A.p[j + 1] = idx(acc);
  }
  return A;
}

inline Csc transpose(const Csc& A) {
  validate_csc(A, false);
  Csc T;
  T.m = A.n; T.n = A.m;
  const size_t m_u = size_t(A.m);
  T.p.assign(m_u + 1, 0);
  const size_t nnz = size_t(A.nnz());
  T.i.resize(nnz); T.x.resize(nnz);
  std::vector<size_t> cnt(m_u, 0);
  for (size_t k = 0; k < nnz; ++k) ++cnt[size_t(A.i[k])];
  size_t acc = 0;
  for (size_t r = 0; r < m_u; ++r) { acc += cnt[r]; T.p[r + 1] = idx(acc); }
  std::vector<idx> next(T.p.begin(), T.p.end() - 1);
  for (idx j = 0; j < A.n; ++j)
    for (idx k = A.p[size_t(j)]; k < A.p[size_t(j) + 1]; ++k) {
      const idx d = next[size_t(A.i[size_t(k)])]++;
      T.i[size_t(d)] = j; T.x[size_t(d)] = A.x[size_t(k)];
    }
  return T;
}

// y += A x  (general A)
inline void gaxpy(const Csc& A, const double* x, double* y) {
  for (idx j = 0; j < A.n; ++j) {
    const double xj = x[j];
    for (idx k = A.p[size_t(j)]; k < A.p[size_t(j) + 1]; ++k) y[A.i[size_t(k)]] += A.x[size_t(k)] * xj;
  }
}
// y += A' x
inline void gatxpy(const Csc& A, const double* x, double* y) {
  for (idx j = 0; j < A.n; ++j) {
    double s = 0;
    for (idx k = A.p[size_t(j)]; k < A.p[size_t(j) + 1]; ++k) s += A.x[size_t(k)] * x[A.i[size_t(k)]];
    y[j] += s;
  }
}
// y += S x where S is symmetric, stored as upper triangle. Rows ascend, so a diagonal entry is the last
// of its column, and y[j] can stay in a register while column j is read.
inline void symv_upper(const Csc& U, const double* x, double* y) {
  for (idx j = 0; j < U.n; ++j) {
    const idx beg = U.p[size_t(j)], end = U.p[size_t(j) + 1];
    const idx diag = (end > beg && U.i[size_t(end - 1)] == j) ? end - 1 : end;
    const double xj = x[j];
    double yj = y[j];
    for (idx k = beg; k < diag; ++k) {
      const idx r = U.i[size_t(k)];
      const double v = U.x[size_t(k)];
      y[r] += v * xj;
      yj += v * x[r];
    }
    if (diag < end) yj += U.x[size_t(diag)] * xj;
    y[j] = yj;
  }
}

// Upper triangle of P A P' where perm[new] = old.
// Guaranteed O(n + nnz) two-pass counting sort (strictly sorted rows per column, zero std::sort).
inline Csc permute_upper(const Csc& U, const std::vector<idx>& perm) {
  validate_csc(U, true);
  const idx n = U.n;
  if (!size_matches_idx(perm.size(), n)) throw std::invalid_argument("sparse: permutation size mismatch");
  std::vector<idx> pinv(size_t(n), -1);
  for (idx k = 0; k < n; ++k) {
    if (perm[size_t(k)] < 0 || perm[size_t(k)] >= n || pinv[size_t(perm[size_t(k)])] != -1)
      throw std::invalid_argument("sparse: invalid permutation");
    pinv[size_t(perm[size_t(k)])] = k;
  }
  const size_t nu = size_t(n);
  const size_t nnz = size_t(U.nnz());
  Csc C;
  C.m = n;
  C.n = n;
  C.p.assign(nu + 1, 0);
  if (nnz == 0) return C;

  // Pass 1: bucket by new row a = min(pinv[r], pinv[j]) and count new column b = max(pinv[r], pinv[j]).
  std::vector<idx> rp(nu + 1, 0);
  std::vector<idx> cp(nu + 1, 0);
  for (idx j = 0; j < n; ++j) {
    const idx pj = pinv[size_t(j)];
    for (idx k = U.p[size_t(j)]; k < U.p[size_t(j) + 1]; ++k) {
      const idx pr = pinv[size_t(U.i[size_t(k)])];
      const idx a = (pr < pj) ? pr : pj;
      const idx b = (pr < pj) ? pj : pr;
      ++rp[size_t(a) + 1];
      ++cp[size_t(b) + 1];
    }
  }
  for (size_t i = 0; i < nu; ++i) {
    rp[i + 1] += rp[i];
    cp[i + 1] += cp[i];
  }
  std::vector<idx> rb(nnz);
  std::vector<double> rx(nnz);
  std::vector<idx> rnext(rp.begin(), rp.end() - 1);
  for (idx j = 0; j < n; ++j) {
    const idx pj = pinv[size_t(j)];
    for (idx k = U.p[size_t(j)]; k < U.p[size_t(j) + 1]; ++k) {
      const idx pr = pinv[size_t(U.i[size_t(k)])];
      const idx a = (pr < pj) ? pr : pj;
      const idx b = (pr < pj) ? pj : pr;
      const idx pos = rnext[size_t(a)]++;
      rb[size_t(pos)] = b;
      rx[size_t(pos)] = U.x[size_t(k)];
    }
  }

  // Pass 2: scatter in strictly ascending order of a -> every column b in C is strictly sorted!
  C.p = std::move(cp);
  C.i.resize(nnz);
  C.x.resize(nnz);
  std::vector<idx> cnext(C.p.begin(), C.p.end() - 1);
  for (idx a = 0; a < n; ++a) {
    for (idx k = rp[size_t(a)]; k < rp[size_t(a) + 1]; ++k) {
      const idx b = rb[size_t(k)];
      const idx pos = cnext[size_t(b)]++;
      C.i[size_t(pos)] = a;
      C.x[size_t(pos)] = rx[size_t(k)];
    }
  }
  return C;
}

// Adjacency lists of the symmetric pattern, without the diagonal.
inline std::vector<std::vector<idx>> adjacency(const Csc& U) {
  validate_csc(U, true);
  std::vector<std::vector<idx>> g(size_t(U.n));
  for (idx j = 0; j < U.n; ++j)
    for (idx k = U.p[size_t(j)]; k < U.p[size_t(j) + 1]; ++k) {
      const idx r = U.i[size_t(k)];
      if (r == j) continue;
      g[size_t(r)].push_back(j);
      g[size_t(j)].push_back(r);
    }
  for (auto& a : g) { std::sort(a.begin(), a.end()); a.erase(std::unique(a.begin(), a.end()), a.end()); }
  return g;
}

inline double norm_inf(const std::vector<double>& v) {
  double m = 0;
  for (double a : v) {
    if (!std::isfinite(a)) return std::numeric_limits<double>::quiet_NaN();
    m = std::max(m, std::fabs(a));
  }
  return m;
}

}  // namespace qc::sp
