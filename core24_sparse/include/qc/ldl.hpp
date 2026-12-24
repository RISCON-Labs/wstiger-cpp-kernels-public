// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/ldl.hpp - sparse LDL' factorization for symmetric (quasi-)definite systems.
//
//   P K P' = L D L',  L unit lower triangular (strict part stored by columns).
//
// Pipeline:
//   1. ordering   (qc/ordering.hpp) chooses P to reduce fill.
//   2. symbolic   builds the elimination tree with disjoint sets and the row structure of L by
//                 merging child columns into their parents; columns share storage where their
//                 structures overlap, and no numeric storage is allocated yet.
//   3. numeric    left-looking factorization, column by column, into local buffers, committed
//                 to the members only on success (strong exception safety in factor()).
//   4. solve      L, D, L' substitutions with residual-monitored iterative refinement
//                 computed directly from the owned permuted matrix C_ = P K P'
//                 (zero dangling pointers to caller matrices).
//
// References: George & Liu 1981; Liu 1990; Vanderbei 1995.
// Independent implementation.
#pragma once
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "qc/ldl.hpp requires IEEE-754 NaN/Inf semantics; do not build with -ffast-math or -ffinite-math-only"
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "qc/ordering.hpp"
#include "qc/sparse.hpp"

namespace qc::sp {

enum class Ordering { Natural, Rcm, MinDegree, Amd };

inline void validate_ordering(Ordering o) {
  switch (o) {
    case Ordering::Natural:
    case Ordering::Rcm:
    case Ordering::MinDegree:
    case Ordering::Amd:
      return;
  }
  throw std::invalid_argument("ldl: unrecognized Ordering value");
}

struct LdlOptions {
  Ordering ordering = Ordering::Amd;
  double pivot_eps = 1e-12;   // absolute threshold: signed pivot below this is regularized
  double pivot_delta = 1e-7;  // absolute replacement magnitude (scale-sensitive on tiny matrices; check regularized() == 0)
  int refine_steps = 3;       // max residual-monitored iterative refinement steps in solve()
};

namespace detail {

// Disjoint sets of columns. The representative of a set is chosen by size, so every set also
// records the root of the elimination subtree that its columns form.
class ColumnSets {
 public:
  explicit ColumnSets(idx n) : link_(size_t(n)), count_(size_t(n), 1), root_(size_t(n)) {
    for (idx v = 0; v < n; ++v) link_[size_t(v)] = root_[size_t(v)] = v;
  }
  idx find(idx v) {
    while (link_[size_t(v)] != v) {
      link_[size_t(v)] = link_[size_t(link_[size_t(v)])];
      v = link_[size_t(v)];
    }
    return v;
  }
  idx root(idx rep) const { return root_[size_t(rep)]; }
  // Joins two different sets, given by their representatives; returns the new representative.
  idx unite(idx a, idx b, idx new_root) {
    if (count_[size_t(a)] < count_[size_t(b)]) std::swap(a, b);
    link_[size_t(b)] = a;
    count_[size_t(a)] += count_[size_t(b)];
    root_[size_t(a)] = new_root;
    return a;
  }

 private:
  std::vector<idx> link_, count_, root_;
};

// Elimination tree of a symmetric matrix from its upper triangle by columns (rows of a column in
// any order; entries on or below the diagonal are ignored). Eliminating 0..k-1 leaves connected
// groups of columns; a nonzero (i, k) with i < k attaches the group of i below k, so the largest
// column of that group gets parent k.
inline std::vector<idx> elimination_tree(idx n, const std::vector<idx>& col_ptr,
                                         const std::vector<idx>& rows) {
  std::vector<idx> parent(size_t(n), -1);
  ColumnSets sets(n);
  for (idx k = 0; k < n; ++k) {
    idx own = k;
    for (idx p = col_ptr[size_t(k)]; p < col_ptr[size_t(k) + 1]; ++p) {
      if (rows[size_t(p)] >= k) continue;
      const idx other = sets.find(rows[size_t(p)]);
      if (other == own) continue;
      parent[size_t(sets.root(other))] = k;
      own = sets.unite(other, own, k);
    }
  }
  return parent;
}

// Row structure of the strict lower triangle of L, ascending within each column.
// Columns may overlap in `pool`: a column whose structure is that of a child without its first
// row is stored as the tail of the child's list.
struct ColumnStructures {
  std::vector<idx> pool;
  std::vector<size_t> beg;
  std::vector<idx> count;
  const idx* rows(idx j) const { return pool.data() + beg[size_t(j)]; }
};

// Column structures by merging children into parents (George & Liu 1981):
//   struct(j) = {r > j : K(r, j) != 0}  union  (struct(c) \ {j} over all children c of j).
// low_ptr / low_row hold the strict lower triangle of K by columns.
inline ColumnStructures column_structures(idx n, const std::vector<idx>& low_ptr,
                                          const std::vector<idx>& low_row,
                                          const std::vector<idx>& parent) {
  const size_t nu = size_t(n);
  // Children of p, ascending: kids[kid_ptr[p] .. kid_ptr[p + 1]). Counting two places ahead lets
  // the fill pass advance the start of each group to its end, which is the start of the next one.
  std::vector<idx> kid_ptr(nu + 2, 0), kids(nu, 0);
  for (idx p : parent) if (p >= 0) ++kid_ptr[size_t(p) + 2];
  for (size_t v = 0; v <= nu; ++v) kid_ptr[v + 1] += kid_ptr[v];
  for (idx v = 0; v < n; ++v)
    if (parent[size_t(v)] >= 0) kids[size_t(kid_ptr[size_t(parent[size_t(v)]) + 1]++)] = v;

  ColumnStructures out;
  out.beg.assign(nu, 0);
  out.count.assign(nu, 0);
  // A list in the pool is named after the column that started it. in_list[r] == name means that
  // row r is known to be on that list; only the marks of list `marked` are complete.
  std::vector<idx> list_of(nu, -1), in_list(nu, -1), extra;
  idx marked = -1;

  for (idx j = 0; j < n; ++j) {
    const idx kids_beg = kid_ptr[size_t(j)], kids_end = kid_ptr[size_t(j) + 1];
    if (kids_beg == kids_end) {  // leaf: its structure is the matrix column itself
      out.beg[size_t(j)] = out.pool.size();
      const auto low_beg = low_row.begin() + low_ptr[size_t(j)], low_end = low_row.begin() + low_ptr[size_t(j) + 1];
      out.pool.insert(out.pool.end(), low_beg, low_end);
      out.count[size_t(j)] = idx(low_end - low_beg);
      list_of[size_t(j)] = j;
      continue;
    }
    idx heir = kids[size_t(kids_beg)];  // child with the longest structure
    for (idx t = kids_beg + 1; t < kids_end; ++t) {
      const idx c = kids[size_t(t)];
      if (out.count[size_t(c)] > out.count[size_t(heir)]) heir = c;
    }
    idx list = list_of[size_t(heir)];
    size_t beg = out.beg[size_t(heir)] + 1;  // skips row j
    const size_t inherited = size_t(out.count[size_t(heir)]) - 1;
    if (list != marked) {
      for (size_t q = beg; q < beg + inherited; ++q) in_list[size_t(out.pool[q])] = list;
      marked = list;
    }

    extra.clear();
    auto add = [&](idx r) {
      if (in_list[size_t(r)] != list && in_list[size_t(r)] != j) {
        in_list[size_t(r)] = j;
        extra.push_back(r);
      }
    };
    for (idx p = low_ptr[size_t(j)]; p < low_ptr[size_t(j) + 1]; ++p) add(low_row[size_t(p)]);
    for (idx t = kids_beg; t < kids_end; ++t) {
      const idx c = kids[size_t(t)];
      if (c == heir) continue;
      const size_t stop = out.beg[size_t(c)] + size_t(out.count[size_t(c)]);
      for (size_t q = out.beg[size_t(c)] + 1; q < stop; ++q) add(out.pool[q]);
    }

    if (!extra.empty()) {
      if (!std::is_sorted(extra.begin(), extra.end())) std::sort(extra.begin(), extra.end());
      const size_t stop = beg + inherited, old_size = out.pool.size();
      if (stop == old_size && (inherited == 0 || out.pool[stop - 1] < extra.front())) {
        // The inherited rows end the pool and all new rows are larger: extend the list in place.
        out.pool.insert(out.pool.end(), extra.begin(), extra.end());
        for (idx r : extra) in_list[size_t(r)] = list;
      } else {
        out.pool.resize(old_size + inherited + extra.size());
        const idx* old_rows = out.pool.data() + beg;
        std::merge(old_rows, old_rows + inherited, extra.begin(), extra.end(), out.pool.data() + old_size);
        for (size_t q = 0; q < inherited; ++q) in_list[size_t(old_rows[q])] = j;
        beg = old_size;
        list = marked = j;
      }
    }
    out.beg[size_t(j)] = beg;
    out.count[size_t(j)] = idx(inherited + extra.size());
    list_of[size_t(j)] = list;
  }
  return out;
}

}  // namespace detail

class Ldl {
 public:
  Ldl() = default;
  // Move-only: avoids accidental multi-megabyte factor copies and eliminates partial-copy
  // state corruption on allocation failure during cross-dimension assignment.
  Ldl(const Ldl&) = delete;
  Ldl& operator=(const Ldl&) = delete;
  Ldl(Ldl&& o) noexcept
      : opt_(o.opt_),
        n_(std::exchange(o.n_, 0)),
        perm_(std::move(o.perm_)),
        pinv_(std::move(o.pinv_)),
        parent_(std::move(o.parent_)),
        map_(std::move(o.map_)),
        analyzed_p_(std::move(o.analyzed_p_)),
        analyzed_i_(std::move(o.analyzed_i_)),
        C_(std::move(o.C_)),
        Lp_(std::move(o.Lp_)),
        structure_(std::move(o.structure_)),
        Lx_(std::move(o.Lx_)),
        D_(std::move(o.D_)),
        sign_(std::move(o.sign_)),
        neg_raw_pivots_(std::move(o.neg_raw_pivots_)),
        regularized_(std::exchange(o.regularized_, 0)),
        min_raw_pivot_(std::exchange(o.min_raw_pivot_, std::numeric_limits<double>::infinity())),
        factored_(std::exchange(o.factored_, false)) {
    o.reset_empty();
  }
  Ldl& operator=(Ldl&& o) noexcept {
    if (this == &o) return *this;
    opt_ = o.opt_;
    n_ = std::exchange(o.n_, 0);
    perm_ = std::move(o.perm_);
    pinv_ = std::move(o.pinv_);
    parent_ = std::move(o.parent_);
    map_ = std::move(o.map_);
    analyzed_p_ = std::move(o.analyzed_p_);
    analyzed_i_ = std::move(o.analyzed_i_);
    C_ = std::move(o.C_);
    Lp_ = std::move(o.Lp_);
    structure_ = std::move(o.structure_);
    Lx_ = std::move(o.Lx_);
    D_ = std::move(o.D_);
    sign_ = std::move(o.sign_);
    neg_raw_pivots_ = std::move(o.neg_raw_pivots_);
    regularized_ = std::exchange(o.regularized_, 0);
    min_raw_pivot_ = std::exchange(o.min_raw_pivot_, std::numeric_limits<double>::infinity());
    factored_ = std::exchange(o.factored_, false);
    o.reset_empty();
    return *this;
  }

  // K: symmetric matrix as upper triangle.
  void analyze(const Csc& K, const LdlOptions& opt = {}) {
    validate_csc(K, true);
    if (!(opt.pivot_eps > 0.0) || !std::isfinite(opt.pivot_eps))
      throw std::invalid_argument("ldl: pivot_eps must be finite and positive");
    if (!(opt.pivot_delta > 0.0) || !std::isfinite(opt.pivot_delta))
      throw std::invalid_argument("ldl: pivot_delta must be finite and positive");
    if (opt.refine_steps < 0)
      throw std::invalid_argument("ldl: refine_steps must be non-negative");
    validate_ordering(opt.ordering);
    Ldl next;
    next.opt_ = opt;
    next.n_ = K.n;
    switch (opt.ordering) {
      case Ordering::Natural: next.perm_ = natural_order(K.n); break;
      case Ordering::Rcm: next.perm_ = rcm_order(K); break;
      case Ordering::MinDegree: next.perm_ = min_degree_order(K); break;
      case Ordering::Amd: next.perm_ = amd_order(K); break;
    }
    if (!size_matches_idx(next.perm_.size(), next.n_))
      throw std::runtime_error("ldl: ordering returned wrong permutation size");
    next.pinv_.assign(size_t(next.n_), -1);
    for (idx k = 0; k < next.n_; ++k) {
      const idx v = next.perm_[size_t(k)];
      if (v < 0 || v >= next.n_ || next.pinv_[size_t(v)] != -1)
        throw std::runtime_error("ldl: ordering returned invalid permutation");
      next.pinv_[size_t(v)] = k;
    }
    next.C_ = permute_upper(K, next.perm_);
    next.map_ = next.entry_map(K);
    next.analyzed_p_ = K.p;
    next.analyzed_i_ = K.i;
    next.symbolic();
    next.structure_.pool.shrink_to_fit();  // kept for the life of the analysis
    // Strong exception safety: commit only after all allocations and symbolic analysis succeed.
    *this = std::move(next);
  }

  // Shared size_t -> idx boundary validators used by factor() and solve() (callable directly
  // by wrap-boundary controls with 64-bit size_t lengths such as n + 2^32).
  static void validate_signs_size(size_t signs_len, idx n) {
    if (signs_len != 0 && !size_matches_idx(signs_len, n))
      throw std::invalid_argument("ldl: signs vector size mismatch");
  }
  static void validate_rhs_size(size_t rhs_len, idx n) {
    if (!size_matches_idx(rhs_len, n))
      throw std::invalid_argument("ldl: rhs vector size mismatch");
  }

  // Numeric factorization. K must have the exact same CSC sparsity pattern as in analyze().
  // Non-finite matrix values (and NaN signs) are rejected with std::invalid_argument before
  // any state is touched. Numeric breakdown on FINITE input (an intermediate update, an L
  // entry, or a raw pivot that overflows to inf/NaN) is reported as a distinct
  // std::overflow_error: a non-finite coefficient is never stored, never "regularized" into a
  // usable-looking factor, and never committed. Strong exception safety: the new factor is
  // computed entirely into local buffers and committed with non-throwing swaps only after
  // numeric() succeeds, so any throw (validation, numeric breakdown, or allocation failure)
  // leaves the previous factorization intact (at the cost of transiently holding two copies
  // of the factor values during a refactor; the row structure is shared).
  void factor(const Csc& K, const std::vector<double>& signs = {}) {
    validate_csc(K, true);
    if (K.m != n_ || K.n != n_ || K.p != analyzed_p_ || K.i != analyzed_i_)
      throw std::runtime_error("ldl: matrix dimensions or sparsity pattern changed");
    validate_signs_size(signs.size(), n_);
    for (double v : K.x)
      if (!std::isfinite(v)) throw std::invalid_argument("ldl: matrix contains non-finite values");
    for (double v : signs)
      if (std::isnan(v)) throw std::invalid_argument("ldl: signs vector contains NaN");

    std::vector<double> Cx(C_.x.size(), 0.0);
    for (idx k = 0; k < K.nnz(); ++k) Cx[size_t(map_[size_t(k)])] = K.x[size_t(k)];
    std::vector<double> sign(size_t(n_), 1.0);
    if (!signs.empty())
      for (idx k = 0; k < n_; ++k) sign[size_t(k)] = signs[size_t(perm_[size_t(k)])] < 0 ? -1.0 : 1.0;
    const size_t nnz_l = nnz_L();
    std::vector<double> Lx(nnz_l, 0.0), D(size_t(n_), 0.0);
    std::vector<idx> neg_raw_pivots;
    int regularized = 0;
    double min_raw_pivot = std::numeric_limits<double>::infinity();
    numeric(Cx, sign, Lx, D, neg_raw_pivots, regularized, min_raw_pivot);

    // Commit: nothing below can throw.
    C_.x.swap(Cx);
    sign_.swap(sign);
    Lx_.swap(Lx);
    D_.swap(D);
    neg_raw_pivots_.swap(neg_raw_pivots);
    regularized_ = regularized;
    min_raw_pivot_ = min_raw_pivot;
    factored_ = true;
  }

  // Solve K x = b in place (x holds b on entry).
  // Uses owned permuted matrix C_ = P K P' for residual-monitored refinement.
  // Returns the final ABSOLUTE infinity-norm residual ||K x - b||_inf (or NaN if non-finite).
  // Callers solving unscaled/small-magnitude systems should gate on regularized() == 0 (or scale
  // pivot_eps/pivot_delta to max|K_ij|) and normalize the returned residual by ||b||_inf + ||K||*||x||.
  double solve(std::vector<double>& x) const {
    if (!factored_) throw std::runtime_error("ldl: solve() called before factor()");
    validate_rhs_size(x.size(), n_);
    std::vector<double> wb(n_);
    for (idx k = 0; k < n_; ++k) wb[k] = x[perm_[k]];
    std::vector<double> wx = wb;
    solve_permuted(wx);

    auto calc_res = [&](const std::vector<double>& cand, std::vector<double>& r_out) -> double {
      std::vector<double> cw(n_, 0.0);
      symv_upper(C_, cand.data(), cw.data());
      double max_r = 0.0;
      for (idx k = 0; k < n_; ++k) {
        if (!std::isfinite(cand[k]) || !std::isfinite(cw[k])) return std::numeric_limits<double>::quiet_NaN();
        r_out[k] = wb[k] - cw[k];
        if (!std::isfinite(r_out[k])) return std::numeric_limits<double>::quiet_NaN();
        const double ar = std::fabs(r_out[k]);
        if (ar > max_r) max_r = ar;
      }
      return max_r;
    };

    std::vector<double> r(n_);
    double cur_res = calc_res(wx, r);
    if (opt_.refine_steps > 0 && regularized_ > 0 && std::isfinite(cur_res) && cur_res > 0.0) {
      std::vector<double> trial(n_), next_r(n_);
      for (int it = 0; it < opt_.refine_steps; ++it) {
        std::vector<double> dx = r;
        solve_permuted(dx);
        bool finite_ok = true;
        for (idx k = 0; k < n_; ++k) {
          trial[k] = wx[k] + dx[k];
          if (!std::isfinite(trial[k])) { finite_ok = false; break; }
        }
        if (!finite_ok) break;
        const double next_res = calc_res(trial, next_r);
        if (!std::isfinite(next_res) || next_res >= cur_res) break;
        wx.swap(trial);
        r.swap(next_r);
        cur_res = next_res;
        if (cur_res == 0.0) break;
      }
    }
    for (idx k = 0; k < n_; ++k) x[perm_[k]] = wx[k];
    return cur_res;
  }

  idx n() const { return n_; }
  bool factored() const { return factored_; }
  size_t nnz_L() const { return Lp_.empty() ? 0 : Lp_[size_t(n_)]; }
  int regularized() const { return regularized_; }
  int positive_pivots() const { int c = 0; for (double d : D_) c += d > 0; return c; }
  int negative_pivots() const { int c = 0; for (double d : D_) c += d < 0; return c; }
  double min_raw_pivot() const { return min_raw_pivot_; }
  const std::vector<idx>& negative_raw_pivots() const { return neg_raw_pivots_; }
  // Solve L_{0..k, 0..k}^T w = e_k in the permuted basis and return unpermuted x_out.
  bool solve_unit_upper_transpose_prefix(idx k, std::vector<double>& x_out) const {
    if (!factored_ || k < 0 || k >= n_) return false;
    std::vector<double> w(size_t(n_), 0.0);
    w[size_t(k)] = 1.0;
    for (idx j = k - 1; j >= 0; --j) {
      double s = 0.0;
      const idx* rows = structure_.rows(j);
      const double* vals = Lx_.data() + Lp_[size_t(j)];
      for (idx t = 0; t < structure_.count[size_t(j)] && rows[t] <= k; ++t) s += vals[t] * w[size_t(rows[t])];
      w[size_t(j)] = -s;
      if (!std::isfinite(w[size_t(j)])) return false;
    }
    x_out.assign(size_t(n_), 0.0);
    for (idx j = 0; j < n_; ++j) x_out[size_t(perm_[size_t(j)])] = w[size_t(j)];
    return true;
  }
  const std::vector<idx>& perm() const { return perm_; }
  const std::vector<idx>& etree() const { return parent_; }

 private:
  std::vector<idx> entry_map(const Csc& K) const {
    std::vector<idx> m(K.nnz());
    for (idx j = 0; j < K.n; ++j)
      for (idx k = K.p[j]; k < K.p[j + 1]; ++k) {
        idx a = pinv_[K.i[k]], b = pinv_[j];
        if (a > b) std::swap(a, b);
        const auto* beg = C_.i.data() + C_.p[b];
        const auto* end = C_.i.data() + C_.p[b + 1];
        m[k] = idx(std::lower_bound(beg, end, a) - C_.i.data());
      }
    return m;
  }

  // Two-phase symbolic analysis:
  //   1. Elimination tree by merging disjoint sets of columns.
  //   2. Column structures of L by merging children into parents (kept in structure_, compressed);
  //      their sizes give the 64-bit column offsets Lp_, assembled with overflow checking.
  void symbolic() {
    const size_t nu = size_t(n_);
    parent_ = detail::elimination_tree(n_, C_.p, C_.i);

    // Strict lower triangle of C_ by columns, rows ascending.
    std::vector<idx> low_ptr(nu + 1, 0);
    for (idx r = 0; r < n_; ++r)
      for (idx p = C_.p[size_t(r)]; p < C_.p[size_t(r) + 1]; ++p)
        if (C_.i[size_t(p)] != r) ++low_ptr[size_t(C_.i[size_t(p)]) + 1];
    for (size_t c = 0; c < nu; ++c) low_ptr[c + 1] += low_ptr[c];
    std::vector<idx> low_row(size_t(low_ptr[nu]), 0), next(low_ptr.begin(), low_ptr.end() - 1);
    for (idx r = 0; r < n_; ++r)
      for (idx p = C_.p[size_t(r)]; p < C_.p[size_t(r) + 1]; ++p)
        if (C_.i[size_t(p)] != r) low_row[size_t(next[size_t(C_.i[size_t(p)])]++)] = r;

    structure_ = detail::column_structures(n_, low_ptr, low_row, parent_);
    const std::vector<idx>& col_counts = structure_.count;

    Lp_.assign(nu + 1, 0);
    for (size_t col = 0; col < nu; ++col) {
      if (size_t(col_counts[col]) > std::numeric_limits<size_t>::max() - Lp_[col])
        throw std::overflow_error("ldl: symbolic fill count overflow");
      Lp_[col + 1] = Lp_[col] + size_t(col_counts[col]);
    }
  }

  // Left-looking LDL' into caller-provided buffers. With U = L D, column c of K = L D L' reads
  //   D(c)   = K(c,c) - sum_{j<c} L(c,j) U(c,j),
  //   U(r,c) = K(r,c) - sum_{j<c} U(r,j) L(c,j)    for r > c,
  // where j runs over the columns with a nonzero in row c, in ascending order. A finished column is
  // stored as U. Its entry in row c is needed for the last time while column c is formed and is
  // divided by its pivot there, so the storage holds L at the end.
  // Reads only symbolic state and options; throws std::overflow_error immediately on any
  // non-finite intermediate value, L entry, or pivot without committing partial state.
  void numeric(const std::vector<double>& Cx, const std::vector<double>& sign,
               std::vector<double>& Lx, std::vector<double>& D,
               std::vector<idx>& neg_raw_pivots, int& regularized, double& min_raw_pivot) const {
    const size_t nu = size_t(n_);
    regularized = 0;
    min_raw_pivot = std::numeric_limits<double>::infinity();
    neg_raw_pivots.clear();

    // Columns with a nonzero in row r of L, ascending: row_cols[row_ptr[r] .. row_ptr[r + 1]).
    // Counts are kept two places ahead so that the fill pass turns starts into ends.
    std::vector<size_t> row_ptr(nu + 2, 0);
    std::vector<idx> row_cols(nnz_L(), 0);
    for (idx j = 0; j < n_; ++j) {
      const idx* rows = structure_.rows(j);
      for (idx t = 0; t < structure_.count[size_t(j)]; ++t) ++row_ptr[size_t(rows[t]) + 2];
    }
    for (size_t r = 0; r <= nu; ++r) row_ptr[r + 1] += row_ptr[r];
    for (idx j = 0; j < n_; ++j) {
      const idx* rows = structure_.rows(j);
      for (idx t = 0; t < structure_.count[size_t(j)]; ++t) row_cols[row_ptr[size_t(rows[t]) + 1]++] = j;
    }

    // Rows are visited in ascending order, so one cursor per column finds the next entry of L
    // (l_next) and the next entry of the upper triangle C_ (k_next) without searching.
    std::vector<idx> l_next(nu, 0), k_next(C_.p.begin(), C_.p.end() - 1);
    std::vector<double> work(nu, 0.0);

    for (idx c = 0; c < n_; ++c) {
      const idx* c_rows = structure_.rows(c);
      const idx c_count = structure_.count[size_t(c)];
      for (idx t = 0; t < c_count; ++t) {
        const size_t r = size_t(c_rows[t]);
        const idx p = k_next[r];
        if (p < C_.p[r + 1] && C_.i[size_t(p)] == c) {
          work[r] += Cx[size_t(p)];
          k_next[r] = p + 1;
        }
      }
      // Everything above the diagonal of column c has been read by earlier columns.
      double pivot = 0.0;
      if (k_next[size_t(c)] < C_.p[size_t(c) + 1]) pivot += Cx[size_t(k_next[size_t(c)])];

      for (size_t q = row_ptr[size_t(c)]; q < row_ptr[size_t(c) + 1]; ++q) {
        const size_t j = size_t(row_cols[q]);
        const idx at = l_next[j]++;
        double* vals = Lx.data() + Lp_[j];
        const double unscaled = vals[at];
        if (!std::isfinite(unscaled))
          throw std::overflow_error("ldl: non-finite intermediate value in numeric factorization");
        const double mult = unscaled / D[j];
        if (!std::isfinite(mult))
          throw std::overflow_error("ldl: non-finite L entry in numeric factorization");
        vals[at] = mult;
        pivot -= mult * unscaled;
        const idx* rows = structure_.rows(idx(j));
        const idx count = structure_.count[j];
        for (idx t = at + 1; t < count; ++t) work[size_t(rows[t])] -= vals[t] * mult;
      }

      if (!std::isfinite(pivot))
        throw std::overflow_error("ldl: non-finite pivot in numeric factorization");
      const double signed_pivot = sign[size_t(c)] * pivot;
      if (signed_pivot < min_raw_pivot) min_raw_pivot = signed_pivot;
      if (signed_pivot < 0.0) neg_raw_pivots.push_back(c);
      if (signed_pivot < opt_.pivot_eps) {
        pivot = sign[size_t(c)] * opt_.pivot_delta;
        ++regularized;
      }
      D[size_t(c)] = pivot;

      double* c_vals = Lx.data() + Lp_[size_t(c)];
      for (idx t = 0; t < c_count; ++t) {
        double& entry = work[size_t(c_rows[t])];
        c_vals[t] = entry;
        entry = 0.0;
      }
    }
  }

  void solve_permuted(std::vector<double>& w) const {
    for (idx j = 0; j < n_; ++j) {
      const idx* rows = structure_.rows(j);
      const double* vals = Lx_.data() + Lp_[size_t(j)];
      const double wj = w[size_t(j)];
      for (idx t = 0; t < structure_.count[size_t(j)]; ++t) w[size_t(rows[t])] -= vals[t] * wj;
    }
    for (idx j = 0; j < n_; ++j) w[size_t(j)] /= D_[size_t(j)];
    for (idx j = n_ - 1; j >= 0; --j) {
      const idx* rows = structure_.rows(j);
      const double* vals = Lx_.data() + Lp_[size_t(j)];
      double s = w[size_t(j)];
      for (idx t = 0; t < structure_.count[size_t(j)]; ++t) s -= vals[t] * w[size_t(rows[t])];
      w[size_t(j)] = s;
    }
  }

  void reset_empty() noexcept {
    n_ = 0;
    perm_.clear();
    pinv_.clear();
    parent_.clear();
    map_.clear();
    analyzed_p_.clear();
    analyzed_i_.clear();
    C_ = Csc{};
    Lp_.clear();
    structure_ = detail::ColumnStructures{};
    Lx_.clear();
    D_.clear();
    sign_.clear();
    neg_raw_pivots_.clear();
    regularized_ = 0;
    min_raw_pivot_ = std::numeric_limits<double>::infinity();
    factored_ = false;
  }

  LdlOptions opt_;
  idx n_ = 0;
  std::vector<idx> perm_, pinv_, parent_, map_, analyzed_p_, analyzed_i_;
  Csc C_;
  std::vector<size_t> Lp_;
  detail::ColumnStructures structure_;  // row numbers of L; the values are in Lx_ from Lp_[j] on
  std::vector<double> Lx_, D_, sign_;
  std::vector<idx> neg_raw_pivots_;
  int regularized_ = 0;
  double min_raw_pivot_ = std::numeric_limits<double>::infinity();
  bool factored_ = false;
};

}  // namespace qc::sp
