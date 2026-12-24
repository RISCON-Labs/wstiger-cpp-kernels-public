// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/ldl.hpp - Hybrid Simplicial / Supernodal sparse LDL' factorization for symmetric
// (quasi-)definite systems with elimination-tree postordering, automatic kernel choice,
// cache-blocked 8x4/4x4 supernodal GEMM updates, blocked dense panel LDL', zero-allocation
// refactorization workspace, and portable Dekker-Knuth double-double iterative refinement.
//
//   P K P' = L D L',  L unit lower triangular.
//
// Pipeline:
//   1. ordering   (qc/ordering.hpp) chooses fill-reducing P (AMD/RCM/MinDegree/Natural).
//   2. postorder  builds the elimination tree with disjoint sets and postorders it by subtree sizes.
//   3. symbolic   builds column counts and the sorted row structure of L by merging children into parents,
//                 fundamental + relaxed supernodes (capped at width 128), and auto-selects:
//                   - Simplicial left-looking (column-by-column) CSC LDL' driven by a
//                     precomputed row index of L, for ultra-sparse tree/banded graphs
//                     (max_sn_w <= 24 && avg_col_nnz < 12, or a small low-fill factor)
//                   - Left-looking Blocked Supernodal LDL' with cache-blocked 8x4/4x4 microkernels,
//                     fast wk==1 rank-1 updates, and blocked (nb=16) panel factorization otherwise.
//   4. numeric    preserves exact IEEE-754 k-loop summation order for 0-ULP -O3/-O0 determinism
//                 under -ffp-contract=off.
//   5. solve      fast CSC or 4-column unrolled supernodal L, D, L' triangular substitutions
//                 with optional portable double-double residual-monitored iterative refinement.
//
// References: George & Liu 1981; Liu 1990; Davis 2005/2006; Vanderbei 1995; Ng & Peyton 1993; Dekker 1971; Knuth 1969.
// Independent zero-dependency C++20 implementation.
#pragma once
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "qc/ldl.hpp requires IEEE-754 NaN/Inf semantics; do not build with -ffast-math or -ffinite-math-only"
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "qc/ordering.hpp"
#include "qc/sparse.hpp"

namespace qc::sp {

// Portable IEEE-754 Double-Double arithmetic (106-bit significand, zero FMA dependency,
// bit-identical across x86_64/arm64 and -O3/-O0 under -ffp-contract=off).
struct DoubleDouble {
  double hi = 0.0;
  double lo = 0.0;
};

inline DoubleDouble dd_two_sum(double a, double b) noexcept {
  const double s = a + b;
  const double v = s - a;
  const double e = (a - (s - v)) + (b - v);
  return {s, e};
}

inline DoubleDouble dd_quick_two_sum(double a, double b) noexcept {
  const double s = a + b;
  const double e = b - (s - a);
  return {s, e};
}

// Dekker-Veltkamp exact product (portable without hardware FMA).
inline DoubleDouble dd_two_prod(double a, double b) noexcept {
  constexpr double kSplit = 134217729.0;  // 2^27 + 1
  const double p = a * b;
  // Guard overflow in split on extreme magnitudes (> 1e295): fall back gracefully to {p, 0}.
  if (std::fabs(a) > 1e150 || std::fabs(b) > 1e150) return {p, 0.0};
  const double ca = kSplit * a;
  const double a_hi = ca - (ca - a);
  const double a_lo = a - a_hi;
  const double cb = kSplit * b;
  const double b_hi = cb - (cb - b);
  const double b_lo = b - b_hi;
  const double err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
  return {p, err};
}

inline DoubleDouble dd_add(DoubleDouble x, DoubleDouble y) noexcept {
  const DoubleDouble s = dd_two_sum(x.hi, y.hi);
  const double t = s.lo + x.lo + y.lo;
  return dd_quick_two_sum(s.hi, t);
}

inline DoubleDouble dd_add_d(DoubleDouble x, double y) noexcept {
  const DoubleDouble s = dd_two_sum(x.hi, y);
  return dd_quick_two_sum(s.hi, s.lo + x.lo);
}

inline void dd_acc_prod(DoubleDouble& acc, double a, double b) noexcept {
  acc = dd_add(acc, dd_two_prod(a, b));
}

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
  double pivot_delta = 1e-7;  // absolute replacement magnitude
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

// Subtree sizes of a forest whose parents have larger numbers than their children.
// size[v] counts v and its descendants; before[v] adds up the sizes of the smaller-numbered
// siblings of v (roots are siblings of each other).
struct ForestSizes {
  std::vector<idx> size, before;
  explicit ForestSizes(const std::vector<idx>& parent)
      : size(parent.size(), 1), before(parent.size(), 0) {
    std::vector<idx> placed(parent.size() + 1, 0);  // last entry: the roots
    for (size_t v = 0; v < parent.size(); ++v) {
      const size_t up = parent[v] < 0 ? parent.size() : size_t(parent[v]);
      before[v] = placed[up];
      placed[up] += size[v];
      if (parent[v] >= 0) size[up] += size[v];
    }
  }
};

// Postorder of the forest, children and roots in ascending order; post[position] = node.
// The subtree of v fills size[v] consecutive positions and v takes the last of them.
inline std::vector<idx> forest_postorder(const std::vector<idx>& parent) {
  const ForestSizes f(parent);
  std::vector<idx> first(parent.size(), 0), post(parent.size(), 0);
  for (size_t v = parent.size(); v-- > 0;) {
    first[v] = f.before[v] + (parent[v] < 0 ? 0 : first[size_t(parent[v])]);
    post[size_t(first[v] + f.size[v] - 1)] = idx(v);
  }
  return post;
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
  static constexpr idx kMaxSnWidth = 128;
  static constexpr idx kPanelBlock = 16;
  static constexpr size_t kMaxJoin = 4;  // columns of equal structure per pass of the simplicial kernels
  static constexpr idx kMcRows = 128;  // L1/L2 row block size for packed 8x4 microkernel (multiple of 8)

  Ldl() = default;
  Ldl(const Ldl&) = delete;
  Ldl& operator=(const Ldl&) = delete;
  Ldl(Ldl&& o) noexcept = default;
  Ldl& operator=(Ldl&& o) noexcept = default;

  // K: symmetric matrix as upper triangle.
  // `amd`: amd_order(K), when the caller has it already.
  void analyze(const Csc& K, const LdlOptions& opt = {}, const std::vector<idx>* amd = nullptr) {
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
    std::vector<idx> init_perm;
    switch (opt.ordering) {
      case Ordering::Natural: init_perm = natural_order(K.n); break;
      case Ordering::Rcm: init_perm = rcm_order(K); break;
      case Ordering::MinDegree: init_perm = min_degree_order(K); break;
      case Ordering::Amd: init_perm = amd ? *amd : amd_order(K); break;
    }
    if (!size_matches_idx(init_perm.size(), next.n_))
      throw std::runtime_error("ldl: ordering returned wrong permutation size");
    std::vector<idx> inv_init(size_t(next.n_), -1);
    for (idx k = 0; k < next.n_; ++k) {
      const idx v = init_perm[size_t(k)];
      if (v < 0 || v >= next.n_ || inv_init[size_t(v)] != -1)
        throw std::runtime_error("ldl: ordering returned invalid permutation");
      inv_init[size_t(v)] = k;
    }

    // Postorder the elimination tree using a lightweight O(n + nnz) unsorted upper-pattern
    // (no value copying and no row sorting: elimination_tree() accepts rows in any order).
    if (opt.ordering != Ordering::Natural && next.n_ > 1) {
      std::vector<idx> p0 = compute_etree_permuted(K, inv_init);
      std::vector<idx> post = detail::forest_postorder(p0);
      next.perm_.resize(size_t(next.n_));
      for (idx k = 0; k < next.n_; ++k) next.perm_[size_t(k)] = init_perm[size_t(post[size_t(k)])];
    } else {
      next.perm_ = std::move(init_perm);
    }

    next.pinv_.assign(size_t(next.n_), -1);
    for (idx k = 0; k < next.n_; ++k) next.pinv_[size_t(next.perm_[size_t(k)])] = k;

    // Fused O(n + nnz) 2-pass counting sort: builds strictly sorted C_ AND exact entry map_ at once!
    next.build_permuted_and_map(K);
    next.analyzed_p_ = K.p;
    next.analyzed_i_ = K.i;
    next.symbolic();
    if (!next.use_simplicial_) {
      next.build_lower_scatter_map();
    }
    next.alloc_workspace();

    *this = std::move(next);
  }

  static void validate_signs_size(size_t signs_len, idx n) {
    if (signs_len != 0 && !size_matches_idx(signs_len, n))
      throw std::invalid_argument("ldl: signs vector size mismatch");
  }
  static void validate_rhs_size(size_t rhs_len, idx n) {
    if (!size_matches_idx(rhs_len, n))
      throw std::invalid_argument("ldl: rhs vector size mismatch");
  }

  // Strongly exception-safe public numeric factorization.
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

    std::vector<double> D(size_t(n_), 0.0);
    std::vector<idx> neg_raw_pivots;
    int regularized = 0;
    double min_raw_pivot = std::numeric_limits<double>::infinity();
    if (use_simplicial_) {
      std::vector<double> Lx(total_L_nnz_, 0.0);
      numeric_simplicial(Cx, sign, opt_.pivot_eps, opt_.pivot_delta,
                         Lx, D, neg_raw_pivots, regularized, min_raw_pivot);
      L_x_.swap(Lx);
    } else {
      std::vector<double> sn_val(total_sn_val_, 0.0);
      numeric_supernodal(Cx, sign, opt_.pivot_eps, opt_.pivot_delta,
                         sn_val, D, neg_raw_pivots, regularized, min_raw_pivot);
      sn_val_.swap(sn_val);
    }

    C_.x.swap(Cx);
    sign_.swap(sign);
    D_.swap(D);
    neg_raw_pivots_.swap(neg_raw_pivots);
    regularized_ = regularized;
    min_raw_pivot_ = min_raw_pivot;
    factored_ = true;
  }

  // Fast zero-allocation numeric refactorization for repeated IPM calls on identical sparsity.
  // Returns false (leaving factored_ unchanged) on numeric overflow/NaN; throws only on contract misuse.
  bool factor_fast(const std::vector<double>& Kx, const std::vector<double>& signs,
                   double pivot_eps, double pivot_delta) {
    if (Kx.size() != map_.size())
      throw std::invalid_argument("ldl: Kx size mismatch in factor_fast");
    validate_signs_size(signs.size(), n_);
    bool finite = true;
    for (double v : Kx) finite &= std::isfinite(v);
    if (!finite) return false;

    if (ws_Cx_.size() != C_.x.size()) ws_Cx_.resize(C_.x.size());
    if (ws_sign_.size() != size_t(n_)) ws_sign_.resize(size_t(n_));
    if (ws_D_.size() != size_t(n_)) ws_D_.resize(size_t(n_));

    const size_t nnz_k = Kx.size();  // map_ is a permutation, so every entry of ws_Cx_ is written
    for (size_t k = 0; k < nnz_k; ++k) ws_Cx_[size_t(map_[k])] = Kx[k];

    if (signs.empty()) {
      std::fill(ws_sign_.begin(), ws_sign_.end(), 1.0);
    } else {
      for (idx k = 0; k < n_; ++k) ws_sign_[size_t(k)] = signs[size_t(perm_[size_t(k)])] < 0 ? -1.0 : 1.0;
    }

    int regularized = 0;
    double min_raw_pivot = std::numeric_limits<double>::infinity();
    ws_neg_raw_.clear();
    try {
      if (use_simplicial_) {
        if (ws_L_x_.size() != total_L_nnz_) ws_L_x_.resize(total_L_nnz_);
        numeric_simplicial(ws_Cx_, ws_sign_, pivot_eps, pivot_delta,
                           ws_L_x_, ws_D_, ws_neg_raw_, regularized, min_raw_pivot);
      } else {
        if (ws_sn_val_.size() != total_sn_val_) ws_sn_val_.resize(total_sn_val_);
        numeric_supernodal(ws_Cx_, ws_sign_, pivot_eps, pivot_delta,
                           ws_sn_val_, ws_D_, ws_neg_raw_, regularized, min_raw_pivot);
      }
    } catch (const std::overflow_error&) {
      return false;
    }

    C_.x.swap(ws_Cx_);
    sign_.swap(ws_sign_);
    if (use_simplicial_) L_x_.swap(ws_L_x_);
    else sn_val_.swap(ws_sn_val_);
    D_.swap(ws_D_);
    neg_raw_pivots_.swap(ws_neg_raw_);
    regularized_ = regularized;
    min_raw_pivot_ = min_raw_pivot;
    factored_ = true;
    return true;
  }

  // Fast raw single back-substitution (no refinement, zero heap allocation).
  // Solves (L D L^T) (P x) = P b in place. Returns false if non-finite.
  bool solve_raw(std::vector<double>& x) const {
    return solve_raw_into(x, x);
  }

  // Zero-copy variant: reads rhs directly into permuted workspace and writes x_out.
  bool solve_raw_into(const std::vector<double>& rhs, std::vector<double>& x_out) const {
    if (!factored_) throw std::runtime_error("ldl: solve_raw() called before factor()");
    validate_rhs_size(rhs.size(), n_);
    validate_rhs_size(x_out.size(), n_);
    const idx* pm = perm_.data();
    const double* rv = rhs.data();
    double* wx = ws_wx_.data();
    for (idx k = 0; k < n_; ++k) wx[k] = rv[pm[k]];
    if (use_simplicial_) solve_permuted_simplicial(ws_wx_);
    else solve_permuted_supernodal(ws_wx_);
    double* xv = x_out.data();
    for (idx k = 0; k < n_; ++k) {
      const double v = wx[k];
      if (!std::isfinite(v)) return false;
      xv[pm[k]] = v;
    }
    return true;
  }

  // Solve K x = b in place with residual-monitored iterative refinement (uses Double-Double
  // residual accumulation when refine_steps > 0 so ill-conditioned systems reach ~1e-16).
  double solve(std::vector<double>& x) const {
    if (!factored_) throw std::runtime_error("ldl: solve() called before factor()");
    validate_rhs_size(x.size(), n_);
    for (idx k = 0; k < n_; ++k) ws_wb_[size_t(k)] = x[size_t(perm_[size_t(k)])];
    ws_wx_ = ws_wb_;
    if (use_simplicial_) solve_permuted_simplicial(ws_wx_);
    else solve_permuted_supernodal(ws_wx_);

    auto calc_res_dd = [&](const std::vector<double>& cand, std::vector<double>& r_out) -> double {
      for (idx k = 0; k < n_; ++k) {
        if (!std::isfinite(cand[size_t(k)])) return std::numeric_limits<double>::quiet_NaN();
        ws_dd_[size_t(k)] = {0.0, 0.0};
      }
      for (idx j = 0; j < n_; ++j) {
        const double xj = cand[size_t(j)];
        for (idx p = C_.p[size_t(j)]; p < C_.p[size_t(j) + 1]; ++p) {
          const idx r = C_.i[size_t(p)];
          const double v = C_.x[size_t(p)];
          dd_acc_prod(ws_dd_[size_t(r)], v, xj);
          if (r != j) dd_acc_prod(ws_dd_[size_t(j)], v, cand[size_t(r)]);
        }
      }
      double max_r = 0.0;
      for (idx k = 0; k < n_; ++k) {
        const DoubleDouble diff = dd_add({ws_wb_[size_t(k)], 0.0}, {-ws_dd_[size_t(k)].hi, -ws_dd_[size_t(k)].lo});
        const double rk = diff.hi + diff.lo;
        if (!std::isfinite(rk)) return std::numeric_limits<double>::quiet_NaN();
        r_out[size_t(k)] = rk;
        const double ar = std::fabs(rk);
        if (ar > max_r) max_r = ar;
      }
      return max_r;
    };

    double cur_res = calc_res_dd(ws_wx_, ws_r_);
    if (opt_.refine_steps > 0 && std::isfinite(cur_res) && cur_res > 0.0) {
      for (int it = 0; it < opt_.refine_steps; ++it) {
        ws_dx_ = ws_r_;
        if (use_simplicial_) solve_permuted_simplicial(ws_dx_);
        else solve_permuted_supernodal(ws_dx_);
        bool finite_ok = true;
        for (idx k = 0; k < n_; ++k) {
          ws_trial_[size_t(k)] = ws_wx_[size_t(k)] + ws_dx_[size_t(k)];
          if (!std::isfinite(ws_trial_[size_t(k)])) { finite_ok = false; break; }
        }
        if (!finite_ok) break;
        const double next_res = calc_res_dd(ws_trial_, ws_next_r_);
        if (!std::isfinite(next_res) || next_res >= cur_res) break;
        ws_wx_.swap(ws_trial_);
        ws_r_.swap(ws_next_r_);
        cur_res = next_res;
        if (cur_res == 0.0) break;
      }
    }
    for (idx k = 0; k < n_; ++k) x[size_t(perm_[size_t(k)])] = ws_wx_[size_t(k)];
    return cur_res;
  }

  idx n() const { return n_; }
  bool factored() const { return factored_; }
  bool is_simplicial() const { return use_simplicial_; }
  size_t nnz_L() const { return total_L_nnz_; }
  int num_supernodes() const { return int(sn_col_.size() > 0 ? sn_col_.size() - 1 : 0); }
  int regularized() const { return regularized_; }
  int positive_pivots() const { int c = 0; for (double d : D_) c += d > 0; return c; }
  int negative_pivots() const { int c = 0; for (double d : D_) c += d < 0; return c; }
  double min_raw_pivot() const { return min_raw_pivot_; }
  const std::vector<idx>& negative_raw_pivots() const { return neg_raw_pivots_; }
  const std::vector<idx>& perm() const { return perm_; }
  const std::vector<idx>& etree() const { return parent_; }

  // Solve L_{0..k, 0..k}^T w = e_k in the permuted basis and return unpermuted x_out.
  bool solve_unit_upper_transpose_prefix(idx k, std::vector<double>& x_out) const {
    if (!factored_ || k < 0 || k >= n_) return false;
    std::vector<double> w(size_t(n_), 0.0);
    w[size_t(k)] = 1.0;
    if (use_simplicial_) {
      for (idx j = k - 1; j >= 0; --j) {
        double acc = 0.0;
        for (size_t p = L_p_[size_t(j)]; p < L_p_[size_t(j) + 1]; ++p) {
          const idx gr = L_i_[p];
          if (gr > k) break;
          acc += L_x_[p] * w[size_t(gr)];
        }
        w[size_t(j)] = -acc;
        if (!std::isfinite(w[size_t(j)])) return false;
      }
    } else {
      const idx k_sn = col_to_sn_[size_t(k)];
      for (idx sn = k_sn; sn >= 0; --sn) {
        const idx s = sn_col_[size_t(sn)];
        const idx e = sn_col_[size_t(sn + 1)];
        const idx m_s = sn_row_ptr_[size_t(sn + 1)] - sn_row_ptr_[size_t(sn)];
        const idx* rows = sn_rows_.data() + sn_row_ptr_[size_t(sn)];
        const double* val = sn_val_.data() + sn_val_off_[size_t(sn)];
        const idx c_hi = std::min(e - 1, k) - s;
        for (idx c = c_hi; c >= 0; --c) {
          const idx j = s + c;
          if (j == k) continue;
          double acc = 0.0;
          const double* col_l = val + size_t(c) * size_t(m_s);
          for (idx r = c + 1; r < m_s; ++r) {
            const idx gr = rows[r];
            if (gr > k) break;
            acc += col_l[r] * w[size_t(gr)];
          }
          w[size_t(j)] = -acc;
          if (!std::isfinite(w[size_t(j)])) return false;
        }
      }
    }
    x_out.assign(size_t(n_), 0.0);
    for (idx j = 0; j < n_; ++j) x_out[size_t(perm_[size_t(j)])] = w[size_t(j)];
    return true;
  }

 private:
  // Elimination tree of P K P' from the unpermuted K and pinv, without sorting rows or copying values.
  static std::vector<idx> compute_etree_permuted(const Csc& K, const std::vector<idx>& pinv) {
    const idx n = K.n;
    const size_t nu = size_t(n);
    std::vector<idx> cp(nu + 1, 0);
    for (idx j = 0; j < n; ++j) {
      const idx pj = pinv[size_t(j)];
      for (idx k = K.p[size_t(j)]; k < K.p[size_t(j) + 1]; ++k) {
        const idx pr = pinv[size_t(K.i[size_t(k)])];
        const idx b = (pr > pj) ? pr : pj;
        if (pr != pj) ++cp[size_t(b) + 1];
      }
    }
    for (size_t i = 0; i < nu; ++i) cp[i + 1] += cp[i];
    std::vector<idx> ci(size_t(cp[nu]), 0);
    std::vector<idx> wp(cp.begin(), cp.end() - 1);
    for (idx j = 0; j < n; ++j) {
      const idx pj = pinv[size_t(j)];
      for (idx k = K.p[size_t(j)]; k < K.p[size_t(j) + 1]; ++k) {
        const idx pr = pinv[size_t(K.i[size_t(k)])];
        if (pr == pj) continue;
        const idx a = (pr < pj) ? pr : pj;
        const idx b = (pr < pj) ? pj : pr;
        ci[size_t(wp[size_t(b)]++)] = a;
      }
    }
    return detail::elimination_tree(n, cp, ci);
  }

  // Fused O(n + nnz) 2-pass counting sort: builds strictly sorted upper C_ AND exact map_[k] -> C_ pos!
  void build_permuted_and_map(const Csc& K) {
    const size_t nu = size_t(n_);
    const size_t nnz = size_t(K.nnz());
    C_.m = n_;
    C_.n = n_;
    C_.p.assign(nu + 1, 0);
    map_.assign(nnz, 0);
    if (nnz == 0) {
      C_.i.clear();
      C_.x.clear();
      return;
    }

    std::vector<idx> rp(nu + 1, 0);
    std::vector<idx> cp(nu + 1, 0);
    for (idx j = 0; j < n_; ++j) {
      const idx pj = pinv_[size_t(j)];
      for (idx k = K.p[size_t(j)]; k < K.p[size_t(j) + 1]; ++k) {
        const idx pr = pinv_[size_t(K.i[size_t(k)])];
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

    std::vector<idx> rb(nnz), rorig(nnz);
    std::vector<idx> rnext(rp.begin(), rp.end() - 1);
    for (idx j = 0; j < n_; ++j) {
      const idx pj = pinv_[size_t(j)];
      for (idx k = K.p[size_t(j)]; k < K.p[size_t(j) + 1]; ++k) {
        const idx pr = pinv_[size_t(K.i[size_t(k)])];
        const idx a = (pr < pj) ? pr : pj;
        const idx b = (pr < pj) ? pj : pr;
        const idx pos = rnext[size_t(a)]++;
        rb[size_t(pos)] = b;
        rorig[size_t(pos)] = k;
      }
    }

    C_.p = std::move(cp);
    C_.i.resize(nnz);
    C_.x.resize(nnz);
    std::vector<idx> cnext(C_.p.begin(), C_.p.end() - 1);
    for (idx a = 0; a < n_; ++a) {
      for (idx k = rp[size_t(a)]; k < rp[size_t(a) + 1]; ++k) {
        const idx b = rb[size_t(k)];
        const idx orig_k = rorig[size_t(k)];
        const idx pos = cnext[size_t(b)]++;
        C_.i[size_t(pos)] = a;
        C_.x[size_t(pos)] = K.x[size_t(orig_k)];
        map_[size_t(orig_k)] = pos;
      }
    }
  }

  void symbolic() {
    const size_t nu = size_t(n_);
    parent_ = detail::elimination_tree(n_, C_.p, C_.i);
    build_lower_view();
    detail::ColumnStructures structure = detail::column_structures(n_, low_ptr_, low_row_, parent_);
    const std::vector<size_t> col_counts(structure.count.begin(), structure.count.end());

    std::vector<size_t> Lp(nu + 1, 0);
    for (size_t col = 0; col < nu; ++col) {
      if (col_counts[col] > std::numeric_limits<size_t>::max() - Lp[col])
        throw std::overflow_error("ldl: symbolic fill count overflow");
      Lp[col + 1] = Lp[col] + col_counts[col];
    }
    total_L_nnz_ = Lp[nu];

    // Identify fundamental supernodes + Ashcraft-Grimes relaxed amalgamation.
    struct SnInfo { idx s, e; size_t h_off; };
    std::vector<SnInfo> sns;
    sns.reserve(nu);
    {
      idx j = 0;
      while (j < n_) {
        idx w = 1;
        while (j + w < n_ && w < kMaxSnWidth &&
               parent_[size_t(j + w - 1)] == j + w &&
               col_counts[size_t(j + w - 1)] == col_counts[size_t(j + w)] + 1) {
          ++w;
        }
        sns.push_back({j, j + w, col_counts[size_t(j + w - 1)]});
        j += w;
      }
    }
    std::vector<SnInfo> merged;
    merged.reserve(sns.size());
    for (const auto& cur : sns) {
      merged.push_back(cur);
      while (merged.size() >= 2) {
        const SnInfo& b = merged[merged.size() - 1];
        const SnInfo& a = merged[merged.size() - 2];
        const idx wa = a.e - a.s;
        const idx wb = b.e - b.s;
        if (wa + wb > kMaxSnWidth) break;
        if (parent_[size_t(a.e - 1)] != b.s) break;
        const size_t new_a_off = size_t(wb) + b.h_off;
        if (new_a_off < a.h_off) break;
        const size_t extra_zeros = size_t(wa) * (new_a_off - a.h_off);
        const size_t base_entries = size_t(wa) * (size_t(wa) + a.h_off) + size_t(wb) * (size_t(wb) + b.h_off);
        if (b.h_off >= 16 && (extra_zeros <= 32 || extra_zeros * 16 <= base_entries)) {
          merged[merged.size() - 2] = {a.s, b.e, b.h_off};
          merged.pop_back();
        } else {
          break;
        }
      }
    }

    idx max_sn_w = 0;
    for (const auto& sn : merged) {
      const idx w = sn.e - sn.s;
      if (w > max_sn_w) max_sn_w = w;
    }
    const double avg_col_nnz = (n_ > 0) ? (double(total_L_nnz_) / double(n_)) : 0.0;

    // Automatic kernel choice from the widest supernode and the mean column count of L:
    // ultra-sparse tree/banded systems and small low-fill factors skip the supernodal
    // row-map and dense-panel overhead and use the column-by-column simplicial kernel.
    use_simplicial_ = (n_ > 0 && ((max_sn_w <= 24 && avg_col_nnz < 12.0) ||
                                  (avg_col_nnz < 8.0 && total_L_nnz_ < 15000)));
    if (use_simplicial_) {
      L_p_ = std::move(Lp);
      L_i_.clear();
      L_i_.reserve(total_L_nnz_);
      for (idx col = 0; col < n_; ++col)
        L_i_.insert(L_i_.end(), structure.rows(col), structure.rows(col) + structure.count[size_t(col)]);
      structure = {};
      build_simplicial_plan();
      total_sn_val_ = 0;
      sn_col_.clear();
      col_to_sn_.clear();
      sn_row_ptr_.clear();
      sn_rows_.clear();
      sn_val_off_.clear();
      return;
    }

    // The supernodal kernel has its own scatter map and does not need the lower view.
    for (std::vector<idx>* v : {&low_ptr_, &low_row_}) std::vector<idx>().swap(*v);
    sn_col_.clear();
    sn_col_.reserve(merged.size() + 1);
    col_to_sn_.assign(nu, 0);
    for (size_t sn = 0; sn < merged.size(); ++sn) {
      sn_col_.push_back(merged[sn].s);
      for (idx col = merged[sn].s; col < merged[sn].e; ++col) col_to_sn_[size_t(col)] = idx(sn);
    }
    sn_col_.push_back(n_);

    const size_t n_sn = sn_col_.size() - 1;
    sn_row_ptr_.assign(n_sn + 1, 0);
    sn_val_off_.assign(n_sn + 1, 0);
    size_t total_rows = 0;
    size_t total_vals = 0;
    for (size_t sn = 0; sn < n_sn; ++sn) {
      const idx s = sn_col_[sn];
      const idx e = sn_col_[sn + 1];
      const idx w = e - s;
      const size_t h_off = merged[sn].h_off;
      const size_t m_s = size_t(w) + h_off;
      total_rows += m_s;
      sn_row_ptr_[sn + 1] = idx(total_rows);
      if (m_s > 0 && size_t(w) > (std::numeric_limits<size_t>::max() - total_vals) / m_s)
        throw std::overflow_error("ldl: supernode storage overflow");
      total_vals += m_s * size_t(w);
      sn_val_off_[sn + 1] = total_vals;
    }
    total_sn_val_ = total_vals;

    sn_rows_.resize(total_rows);
    sn_off_contig_.assign(n_sn, 0);
    for (size_t sn = 0; sn < n_sn; ++sn) {
      const idx s = sn_col_[sn];
      const idx e = sn_col_[sn + 1];
      const idx w = e - s;
      const idx m_s = sn_row_ptr_[sn + 1] - sn_row_ptr_[sn];
      idx* dst = sn_rows_.data() + sn_row_ptr_[sn];
      for (idx c = 0; c < w; ++c) dst[c] = s + c;
      std::copy(structure.rows(e - 1), structure.rows(e - 1) + structure.count[size_t(e - 1)], dst + w);
      if (m_s > w && (dst[m_s - 1] - dst[w] == m_s - w - 1)) {
        sn_off_contig_[sn] = 1;
      }
    }
  }

  // Lower-triangle view of C_: for column c, the entries K(r, c) with r > c, rows ascending. C_ holds
  // the upper triangle by columns, so these are the off-diagonal entries of row c of C_.
  void build_lower_view() {
    const size_t nu = size_t(n_);
    low_ptr_.assign(nu + 1, 0);
    for (idx r = 0; r < n_; ++r)
      for (idx p = C_.p[size_t(r)]; p < C_.p[size_t(r) + 1]; ++p)
        if (C_.i[size_t(p)] != r) ++low_ptr_[size_t(C_.i[size_t(p)]) + 1];
    for (size_t c = 0; c < nu; ++c) low_ptr_[c + 1] += low_ptr_[c];
    low_row_.assign(size_t(low_ptr_[nu]), 0);
    for_each_lower_entry([&](size_t slot, idx r, idx) { low_row_[slot] = r; });
  }

  // Calls visit(slot, r, p) for every strict lower entry: its slot in the lower view, its row r and
  // its position p in C_.
  template <typename Visit>
  void for_each_lower_entry(Visit&& visit) const {
    std::vector<idx> next(low_ptr_.begin(), low_ptr_.end() - 1);
    for (idx r = 0; r < n_; ++r)
      for (idx p = C_.p[size_t(r)]; p < C_.p[size_t(r) + 1]; ++p)
        if (C_.i[size_t(p)] != r) visit(size_t(next[size_t(C_.i[size_t(p)])]++), r, p);
  }

  // Row index of L for the simplicial kernel: for row c, one RowRef per nonzero L(c, k), k < c.
  // Subtraction is not associative in floating point, so the order of the references inside a
  // row is part of the numerical definition of the factor. It is fixed here once: descendants
  // before ancestors, later siblings of the elimination tree before earlier ones.
  void build_simplicial_plan() {
    const size_t nu = size_t(n_);
    diag_src_.assign(nu, -1);
    for (idx c = 0; c < n_; ++c) {
      // Rows of C_ ascend within a column, so a stored diagonal entry is the last one.
      const idx last = C_.p[size_t(c) + 1] - 1;
      if (last >= C_.p[size_t(c)] && C_.i[size_t(last)] == c) diag_src_[size_t(c)] = last;
    }
    low_src_.assign(low_row_.size(), 0);
    for_each_lower_entry([&](size_t slot, idx, idx p) { low_src_[slot] = p; });

    // A node sits right after all of its descendants, and the subtree of its smallest child
    // occupies the places directly in front of it.
    std::vector<idx> rank(nu, 0), col_at(nu, 0);
    {
      const detail::ForestSizes forest(parent_);
      for (size_t v = nu; v-- > 0;) {
        rank[v] = (parent_[v] < 0 ? n_ : rank[size_t(parent_[v])]) - 1 - forest.before[v];
        col_at[size_t(rank[v])] = idx(v);
      }
    }

    row_ptr_.assign(nu + 1, 0);
    for (idx r : L_i_) ++row_ptr_[size_t(r) + 1];
    for (size_t r = 0; r < nu; ++r) row_ptr_[r + 1] += row_ptr_[r];
    row_ref_.assign(total_L_nnz_, RowRef{});
    std::vector<size_t> fill_row(row_ptr_.begin(), row_ptr_.end() - 1);
    // Column b, visited right after column a, can share a pass with it when a holds the rows of b and at
    // most b itself in front of them. In every row of b the two references are then neighbours.
    const auto continues = [&](idx a, idx b) {
      const auto rows = L_i_.begin();
      auto a_beg = rows + ptrdiff_t(L_p_[size_t(a)]), a_end = rows + ptrdiff_t(L_p_[size_t(a) + 1]);
      if (a_beg != a_end && *a_beg == b) ++a_beg;
      return std::equal(a_beg, a_end, rows + ptrdiff_t(L_p_[size_t(b)]), rows + ptrdiff_t(L_p_[size_t(b) + 1]));
    };
    for (size_t at_rank = 0; at_rank < nu; ++at_rank) {
      const idx k = col_at[at_rank];
      const idx width = (at_rank > 0 && continues(col_at[at_rank - 1], k)) ? 0 : 1;  // 0: joins the previous one
      const size_t stop = L_p_[size_t(k) + 1];
      for (size_t at = L_p_[size_t(k)]; at < stop; ++at)
        row_ref_[fill_row[size_t(L_i_[at])]++] = RowRef{at, stop, k, width};
    }
    for (size_t r = 0; r < nu; ++r) {
      for (size_t q = row_ptr_[r], next = q; q < row_ptr_[r + 1]; q = next) {
        const size_t limit = row_ref_[q].stop - row_ref_[q].at > 4 ? kMaxJoin : 1;  // short tails gain nothing
        do ++next; while (next < row_ptr_[r + 1] && next - q < limit && row_ref_[next].width == 0);
        row_ref_[q].width = idx(next - q);
      }
    }

    // Reordered triangular solves pay off in between: tiny factors do not earn back the setup, and large
    // ones lose more to scattered memory access than they gain.
    reorder_solves_ = total_L_nnz_ >= 128 && total_L_nnz_ < 32768;
    if (!reorder_solves_) return;

    // The same rows with their columns in ascending order, for forward substitution.
    row_at_.assign(total_L_nnz_, 0);
    row_col_.assign(total_L_nnz_, 0);
    fill_row.assign(row_ptr_.begin(), row_ptr_.end() - 1);
    for (idx j = 0; j < n_; ++j) {
      for (size_t at = L_p_[size_t(j)]; at < L_p_[size_t(j) + 1]; ++at) {
        const size_t q = fill_row[size_t(L_i_[at])]++;
        row_at_[q] = at;
        row_col_[q] = j;
      }
    }

    // Columns by depth in the elimination tree, roots first. Backward substitution needs only the
    // ancestors of a column, so columns of equal depth are independent and can overlap in the CPU.
    std::vector<idx> depth(nu, 0), level_ptr(nu + 1, 0);
    for (size_t v = nu; v-- > 0;) {
      if (parent_[v] >= 0) depth[v] = depth[size_t(parent_[v])] + 1;
      ++level_ptr[size_t(depth[v]) + 1];
    }
    for (size_t d = 0; d < nu; ++d) level_ptr[d + 1] += level_ptr[d];
    by_depth_.assign(nu, 0);
    for (size_t v = nu; v-- > 0;) by_depth_[size_t(level_ptr[size_t(depth[v])]++)] = idx(v);
  }

  // Flat-CSR O(n + nnz) precomputation of destination offset in sn_val_ for every entry of C_.
  void build_lower_scatter_map() {
    const size_t nu = size_t(n_);
    const size_t nnz_c = C_.x.size();
    c_to_sn_val_.assign(nnz_c, 0);
    std::vector<idx> row_pos(nu, -1);
    const size_t n_sn = sn_col_.size() - 1;

    std::vector<idx> row_p(nu + 1, 0);
    for (size_t p = 0; p < nnz_c; ++p) ++row_p[size_t(C_.i[p]) + 1];
    for (size_t i = 0; i < nu; ++i) row_p[i + 1] += row_p[i];
    std::vector<idx> row_ep(nnz_c, 0), row_col(nnz_c, 0);
    std::vector<idx> wp(row_p.begin(), row_p.end() - 1);
    for (idx j = 0; j < n_; ++j) {
      for (idx p = C_.p[size_t(j)]; p < C_.p[size_t(j) + 1]; ++p) {
        const idx pos = wp[size_t(C_.i[size_t(p)])]++;
        row_ep[size_t(pos)] = p;
        row_col[size_t(pos)] = j;
      }
    }

    for (size_t sn = 0; sn < n_sn; ++sn) {
      const idx s = sn_col_[sn];
      const idx e = sn_col_[sn + 1];
      const idx m_s = sn_row_ptr_[sn + 1] - sn_row_ptr_[sn];
      const idx* rows = sn_rows_.data() + sn_row_ptr_[sn];
      for (idx p = 0; p < m_s; ++p) row_pos[size_t(rows[p])] = p;
      const size_t base_off = sn_val_off_[sn];
      for (idx col = s; col < e; ++col) {
        const size_t col_off = base_off + size_t(col - s) * size_t(m_s);
        for (idx q = row_p[size_t(col)]; q < row_p[size_t(col) + 1]; ++q) {
          const idx ep = row_ep[size_t(q)];
          const idx lower_row = row_col[size_t(q)];
          const idx lr = row_pos[size_t(lower_row)];
          c_to_sn_val_[size_t(ep)] = col_off + size_t(lr);
        }
      }
      for (idx p = 0; p < m_s; ++p) row_pos[size_t(rows[p])] = -1;
    }
  }

  void alloc_workspace() {
    const size_t nu = size_t(n_);
    D_.assign(nu, 0.0);
    sign_.assign(nu, 1.0);
    ws_Cx_.assign(C_.x.size(), 0.0);
    ws_sign_.assign(nu, 1.0);
    ws_D_.assign(nu, 0.0);
    ws_neg_raw_.reserve(32);

    if (use_simplicial_) {
      L_x_.assign(total_L_nnz_, 0.0);
      ws_L_x_.assign(total_L_nnz_, 0.0);
      ws_col_.assign(nu, 0.0);
    } else {
      const size_t n_sn = sn_col_.size() > 0 ? sn_col_.size() - 1 : 0;
      sn_val_.assign(total_sn_val_, 0.0);
      ws_sn_val_.assign(total_sn_val_, 0.0);
      ws_row_map_.assign(nu, -1);
      ws_upd_head_.assign(n_sn, -1);
      ws_upd_next_.assign(n_sn, -1);
      ws_next_ptr_.assign(n_sn, 0);
      ws_rel_.assign(nu, 0);
      ws_W_.reserve(size_t(kMaxSnWidth) * size_t(kMaxSnWidth));
      ws_T_.reserve(size_t(kMcRows) * size_t(kMaxSnWidth) + size_t(kMaxSnWidth) * size_t(kMaxSnWidth));
    }

    ws_wb_.assign(nu, 0.0);
    ws_wx_.assign(nu, 0.0);
    ws_r_.assign(nu, 0.0);
    ws_dx_.assign(nu, 0.0);
    ws_trial_.assign(nu, 0.0);
    ws_next_r_.assign(nu, 0.0);
    ws_dd_.assign(nu, {0.0, 0.0});
  }

  // dst[rows[i]] -= from[0][i] * mult[0], then from[1][i] * mult[1], ...: the same operations in the same
  // order for every entry as one pass per column, with one load and one store of dst.
  template <int W>
  static void subtract_pass(const idx* rows, size_t len, const double* const* from, const double* mult, double* dst) {
    const double* f[W];
    double m[W];
    for (int t = 0; t < W; ++t) { f[t] = from[t]; m[t] = mult[t]; }
    for (size_t i = 0; i < len; ++i) {
      double v = dst[rows[i]];
      for (int t = 0; t < W; ++t) v -= f[t][i] * m[t];
      dst[rows[i]] = v;
    }
  }
  static void subtract_joined(idx width, const idx* rows, size_t len, const double* const* from, const double* mult,
                              double* dst) {
    switch (width) {
      case 2: return subtract_pass<2>(rows, len, from, mult, dst);
      case 3: return subtract_pass<3>(rows, len, from, mult, dst);
      default: return subtract_pass<4>(rows, len, from, mult, dst);
    }
  }

  // Left-looking simplicial LDL', one column at a time. Comparing column c of K = L D L' gives
  //   D(c)        = K(c,c) - sum_{k<c} L(c,k) U(c,k),
  //   U(r,c)      = K(r,c) - sum_{k<c} U(r,k) L(c,k)    for r > c,   with U = L D,
  // where only columns k with L(c,k) != 0 contribute; build_simplicial_plan() lists them.
  // Columns are stored unscaled (as U) when they are finished. The entry in row c of an earlier
  // column is read as a multiplier for the last time while column c is formed, so that is the
  // moment it is divided by its pivot; after the last column the storage holds L.
  void numeric_simplicial(const std::vector<double>& Cx, const std::vector<double>& sign,
                          double pivot_eps, double pivot_delta,
                          std::vector<double>& Lx, std::vector<double>& D,
                          std::vector<idx>& neg_raw_pivots, int& regularized,
                          double& min_raw_pivot) const {
    regularized = 0;
    min_raw_pivot = std::numeric_limits<double>::infinity();
    neg_raw_pivots.clear();
    std::fill(ws_col_.begin(), ws_col_.end(), 0.0);

    const double* k_val = Cx.data();
    const idx* l_row = L_i_.data();
    double* l_val = Lx.data();
    double* pivots = D.data();
    double* col = ws_col_.data();

    for (idx c = 0; c < n_; ++c) {
      const size_t cu = size_t(c);
      double pivot = diag_src_[cu] >= 0 ? k_val[diag_src_[cu]] : 0.0;
      for (idx e = low_ptr_[cu]; e < low_ptr_[cu + 1]; ++e)
        col[low_row_[size_t(e)]] = k_val[low_src_[size_t(e)]];

      const RowRef* const refs_end = row_ref_.data() + row_ptr_[cu + 1];
      for (const RowRef* ref = row_ref_.data() + row_ptr_[cu]; ref != refs_end; ref += ref->width) {
        if (ref->width == 1) {
          const double unscaled = l_val[ref->at];
          const double m = unscaled / pivots[ref->col];
          l_val[ref->at] = m;
          pivot -= m * unscaled;
          for (size_t below = ref->at + 1; below < ref->stop; ++below) col[l_row[below]] -= l_val[below] * m;
          continue;
        }
        double mult[kMaxJoin];
        const double* below[kMaxJoin];
        for (idx t = 0; t < ref->width; ++t) {
          double& entry = l_val[ref[t].at];
          const double unscaled = entry;
          mult[t] = unscaled / pivots[ref[t].col];
          entry = mult[t];
          pivot -= mult[t] * unscaled;
          below[t] = &entry + 1;
        }
        subtract_joined(ref->width, l_row + ref->at + 1, ref->stop - ref->at - 1, below, mult, col);
      }

      // Every entry of L passes through the pivot of its own row, so one test per column also
      // catches a non-finite multiplier: Inf * nonzero and NaN both reach the pivot.
      if (!std::isfinite(pivot))
        throw std::overflow_error("ldl: non-finite pivot in simplicial factorization");
      const double signed_pivot = sign[cu] * pivot;
      if (signed_pivot < min_raw_pivot) min_raw_pivot = signed_pivot;
      if (signed_pivot < 0.0) neg_raw_pivots.push_back(c);
      if (signed_pivot < pivot_eps) {
        pivot = sign[cu] * pivot_delta;
        ++regularized;
      }
      pivots[c] = pivot;

      for (size_t at = L_p_[cu]; at < L_p_[cu + 1]; ++at) {
        double& entry = col[l_row[at]];
        l_val[at] = entry;
        entry = 0.0;
      }
    }
  }

  // Packed 8x4 + 4x4 L1/L2 cache-blocked symmetric trailing update:
  //   P[rel[r], rel[j]] -= sum_{k=0..wk-1} L_k[p0 + r, k] * W[k, j]  for 0 <= j < nu, j <= r < mu.
  // Preserves exact k = 0..wk-1 summation order for 0-ULP -O3/-O0 determinism under -ffp-contract=off.
  void supernode_gemm_packed(idx mu, idx nu, idx wk, idx m_s,
                             const double* __restrict__ Lk0, size_t stride_a,
                             const double* __restrict__ W0, size_t stride_w,
                             double* __restrict__ P, const idx* __restrict__ rel,
                             bool is_contig) const {
    const idx n_j4 = nu / 4;
    const size_t w_pack_sz = size_t(n_j4) * size_t(wk) * 4;
    const size_t max_a_sz = size_t(kMcRows) * size_t(wk);
    if (ws_T_.size() < w_pack_sz + max_a_sz) ws_T_.resize(w_pack_sz + max_a_sz);
    double* __restrict__ W_pack = ws_T_.data();
    double* __restrict__ A_blk = ws_T_.data() + w_pack_sz;

    // Pack W_pack ONCE (at most 128 * 128 * 8 = 128 KB -> L1/L2 resident!)
    for (idx k = 0; k < wk; ++k) {
      const double* src_w = W0 + size_t(k) * stride_w;
      for (idx sj = 0; sj < n_j4; ++sj) {
        double* dst = W_pack + (size_t(sj) * size_t(wk) + size_t(k)) * 4;
        const double* w4 = src_w + size_t(sj) * 4;
        dst[0] = w4[0]; dst[1] = w4[1]; dst[2] = w4[2]; dst[3] = w4[3];
      }
    }

    const idx r_base_c = is_contig ? rel[0] : 0;

    // Process rows in L1/L2-hot horizontal panels of kMcRows (128 rows = <=128 KB packed A_blk)!
    for (idx r0 = 0; r0 < mu; r0 += kMcRows) {
      const idx r1 = std::min(r0 + kMcRows, mu);
      const idx r_len = r1 - r0;
      const idx n_r8 = r_len / 8;
      const idx r8_end = r0 + n_r8 * 8;
      const idx has_r4 = ((r1 - r8_end) >= 4) ? 1 : 0;
      const idx r4_end = r8_end + has_r4 * 4;

      // Pack 8-row strips into A_blk[sr8 * wk * 8 + k * 8 + (0..7)]
      for (idx k = 0; k < wk; ++k) {
        const double* src_a = Lk0 + size_t(k) * stride_a + r0;
        for (idx sr = 0; sr < n_r8; ++sr) {
          double* dst = A_blk + (size_t(sr) * size_t(wk) + size_t(k)) * 8;
          const double* s8 = src_a + size_t(sr) * 8;
          dst[0] = s8[0]; dst[1] = s8[1]; dst[2] = s8[2]; dst[3] = s8[3];
          dst[4] = s8[4]; dst[5] = s8[5]; dst[6] = s8[6]; dst[7] = s8[7];
        }
      }
      double* __restrict__ A_r4 = A_blk + size_t(n_r8) * size_t(wk) * 8;
      if (has_r4) {
        for (idx k = 0; k < wk; ++k) {
          const double* s4 = Lk0 + size_t(k) * stride_a + r8_end;
          double* dst = A_r4 + size_t(k) * 4;
          dst[0] = s4[0]; dst[1] = s4[1]; dst[2] = s4[2]; dst[3] = s4[3];
        }
      }

      // Stream all column groups sj whose columns j = 4*sj < r1 against this hot A_blk!
      const idx sj_end = std::min(n_j4, (r1 + 3) / 4);
      for (idx sj = 0; sj < sj_end; ++sj) {
        const idx j = sj * 4;
        double* c0 = P + size_t(rel[j + 0]) * size_t(m_s);
        double* c1 = P + size_t(rel[j + 1]) * size_t(m_s);
        double* c2 = P + size_t(rel[j + 2]) * size_t(m_s);
        double* c3 = P + size_t(rel[j + 3]) * size_t(m_s);
        const double* __restrict__ Wj = W_pack + size_t(sj) * size_t(wk) * 4;

        // First 8-row strip index sr_start strictly below diagonal j+3
        idx sr_start = 0;
        if (j >= r0) {
          // Handle diagonal 4x4 block [j .. j+3] and (if j < r8_end) remaining 4 rows of its 8-row strip!
          const idx local_j = j - r0;
          const idx sr_j = local_j / 8;
          // Lower triangle of 4x4 diagonal block [j .. j+3] (guaranteed j+3 < r1 since r0%8==0 and j+3<nu<=mu)
          double t00=0, t10=0, t11=0, t20=0, t21=0, t22=0, t30=0, t31=0, t32=0, t33=0;
          const double* ak = Lk0 + j;
          const double* w4 = Wj;
          for (idx k = 0; k < wk; ++k, ak += stride_a, w4 += 4) {
            const double a0 = ak[0], a1 = ak[1], a2 = ak[2], a3 = ak[3];
            const double w0 = w4[0], w1 = w4[1], w2 = w4[2], w3 = w4[3];
            t00 += a0 * w0;
            t10 += a1 * w0; t11 += a1 * w1;
            t20 += a2 * w0; t21 += a2 * w1; t22 += a2 * w2;
            t30 += a3 * w0; t31 += a3 * w1; t32 += a3 * w2; t33 += a3 * w3;
          }
          c0[rel[j + 0]] -= t00;
          c0[rel[j + 1]] -= t10; c1[rel[j + 1]] -= t11;
          c0[rel[j + 2]] -= t20; c1[rel[j + 2]] -= t21; c2[rel[j + 2]] -= t22;
          c0[rel[j + 3]] -= t30; c1[rel[j + 3]] -= t31; c2[rel[j + 3]] -= t32; c3[rel[j + 3]] -= t33;

          if (j < r8_end) {
            // If j is the first half of 8-row strip sr_j, finish rows [j+4 .. j+7] of strip sr_j!
            if ((local_j & 7) == 0) {
              double s00=0,s10=0,s20=0,s30=0, s01=0,s11=0,s21=0,s31=0;
              double s02=0,s12=0,s22=0,s32=0, s03=0,s13=0,s23=0,s33=0;
              const double* a8 = A_blk + size_t(sr_j) * size_t(wk) * 8 + 4;
              const double* w4p = Wj;
              for (idx k = 0; k < wk; ++k, a8 += 8, w4p += 4) {
                const double a0 = a8[0], a1 = a8[1], a2 = a8[2], a3 = a8[3];
                const double w0 = w4p[0], w1 = w4p[1], w2 = w4p[2], w3 = w4p[3];
                s00 += a0*w0; s10 += a1*w0; s20 += a2*w0; s30 += a3*w0;
                s01 += a0*w1; s11 += a1*w1; s21 += a2*w1; s31 += a3*w1;
                s02 += a0*w2; s12 += a1*w2; s22 += a2*w2; s32 += a3*w2;
                s03 += a0*w3; s13 += a1*w3; s23 += a2*w3; s33 += a3*w3;
              }
              const idx rb = j + 4;
              const idx rr0 = rel[rb+0], rr1 = rel[rb+1], rr2 = rel[rb+2], rr3 = rel[rb+3];
              c0[rr0]-=s00; c0[rr1]-=s10; c0[rr2]-=s20; c0[rr3]-=s30;
              c1[rr0]-=s01; c1[rr1]-=s11; c1[rr2]-=s21; c1[rr3]-=s31;
              c2[rr0]-=s02; c2[rr1]-=s12; c2[rr2]-=s22; c2[rr3]-=s32;
              c3[rr0]-=s03; c3[rr1]-=s13; c3[rr2]-=s23; c3[rr3]-=s33;
            }
            sr_start = sr_j + 1;
          } else {
            // j == r8_end (in trailing 4-row block [r8_end..r4_end-1]); all 8-row strips are above j!
            sr_start = n_r8;
          }
        }

        // Main hot 8x4 (ARM64 NEON / x86 AVX) or register-safe 4x4 (x86-64 SSE2) packed microkernel
        // over full 8-row strips sr = sr_start .. n_r8 - 1 (bit-identical k = 0..wk-1 summation order!).
        if (is_contig) {
          double* __restrict__ d0 = c0 + r_base_c;
          double* __restrict__ d1 = c1 + r_base_c;
          double* __restrict__ d2 = c2 + r_base_c;
          double* __restrict__ d3 = c3 + r_base_c;
          for (idx sr = sr_start; sr < n_r8; ++sr) {
            const idx r = r0 + sr * 8;
#if (defined(__aarch64__) || defined(__AVX__)) && !defined(QC_FORCE_SSE2_4X4)
            double s00=0,s10=0,s20=0,s30=0,s40=0,s50=0,s60=0,s70=0;
            double s01=0,s11=0,s21=0,s31=0,s41=0,s51=0,s61=0,s71=0;
            double s02=0,s12=0,s22=0,s32=0,s42=0,s52=0,s62=0,s72=0;
            double s03=0,s13=0,s23=0,s33=0,s43=0,s53=0,s63=0,s73=0;
            const double* __restrict__ a8 = A_blk + size_t(sr) * size_t(wk) * 8;
            const double* __restrict__ w4 = Wj;
            for (idx k = 0; k < wk; ++k, a8 += 8, w4 += 4) {
              const double a0=a8[0],a1=a8[1],a2=a8[2],a3=a8[3],a4=a8[4],a5=a8[5],a6=a8[6],a7=a8[7];
              const double w0=w4[0],w1=w4[1],w2=w4[2],w3=w4[3];
              s00+=a0*w0; s10+=a1*w0; s20+=a2*w0; s30+=a3*w0; s40+=a4*w0; s50+=a5*w0; s60+=a6*w0; s70+=a7*w0;
              s01+=a0*w1; s11+=a1*w1; s21+=a2*w1; s31+=a3*w1; s41+=a4*w1; s51+=a5*w1; s61+=a6*w1; s71+=a7*w1;
              s02+=a0*w2; s12+=a1*w2; s22+=a2*w2; s32+=a3*w2; s42+=a4*w2; s52+=a5*w2; s62+=a6*w2; s72+=a7*w2;
              s03+=a0*w3; s13+=a1*w3; s23+=a2*w3; s33+=a3*w3; s43+=a4*w3; s53+=a5*w3; s63+=a6*w3; s73+=a7*w3;
            }
            d0[r+0]-=s00; d0[r+1]-=s10; d0[r+2]-=s20; d0[r+3]-=s30; d0[r+4]-=s40; d0[r+5]-=s50; d0[r+6]-=s60; d0[r+7]-=s70;
            d1[r+0]-=s01; d1[r+1]-=s11; d1[r+2]-=s21; d1[r+3]-=s31; d1[r+4]-=s41; d1[r+5]-=s51; d1[r+6]-=s61; d1[r+7]-=s71;
            d2[r+0]-=s02; d2[r+1]-=s12; d2[r+2]-=s22; d2[r+3]-=s32; d2[r+4]-=s42; d2[r+5]-=s52; d2[r+6]-=s62; d2[r+7]-=s72;
            d3[r+0]-=s03; d3[r+1]-=s13; d3[r+2]-=s23; d3[r+3]-=s33; d3[r+4]-=s43; d3[r+5]-=s53; d3[r+6]-=s63; d3[r+7]-=s73;
#else
            for (idx half = 0; half < 8; half += 4) {
              double s00=0,s10=0,s20=0,s30=0, s01=0,s11=0,s21=0,s31=0;
              double s02=0,s12=0,s22=0,s32=0, s03=0,s13=0,s23=0,s33=0;
              const double* __restrict__ a4 = A_blk + size_t(sr) * size_t(wk) * 8 + half;
              const double* __restrict__ w4 = Wj;
              for (idx k = 0; k < wk; ++k, a4 += 8, w4 += 4) {
                const double a0=a4[0],a1=a4[1],a2=a4[2],a3=a4[3];
                const double w0=w4[0],w1=w4[1],w2=w4[2],w3=w4[3];
                s00+=a0*w0; s10+=a1*w0; s20+=a2*w0; s30+=a3*w0;
                s01+=a0*w1; s11+=a1*w1; s21+=a2*w1; s31+=a3*w1;
                s02+=a0*w2; s12+=a1*w2; s22+=a2*w2; s32+=a3*w2;
                s03+=a0*w3; s13+=a1*w3; s23+=a2*w3; s33+=a3*w3;
              }
              const idx rh = r + half;
              d0[rh+0]-=s00; d0[rh+1]-=s10; d0[rh+2]-=s20; d0[rh+3]-=s30;
              d1[rh+0]-=s01; d1[rh+1]-=s11; d1[rh+2]-=s21; d1[rh+3]-=s31;
              d2[rh+0]-=s02; d2[rh+1]-=s12; d2[rh+2]-=s22; d2[rh+3]-=s32;
              d3[rh+0]-=s03; d3[rh+1]-=s13; d3[rh+2]-=s23; d3[rh+3]-=s33;
            }
#endif
          }
          if (has_r4 && j < r8_end) {
            double s00=0,s10=0,s20=0,s30=0, s01=0,s11=0,s21=0,s31=0;
            double s02=0,s12=0,s22=0,s32=0, s03=0,s13=0,s23=0,s33=0;
            const double* __restrict__ a4 = A_r4;
            const double* __restrict__ w4 = Wj;
            for (idx k = 0; k < wk; ++k, a4 += 4, w4 += 4) {
              const double a0=a4[0],a1=a4[1],a2=a4[2],a3=a4[3];
              const double w0=w4[0],w1=w4[1],w2=w4[2],w3=w4[3];
              s00+=a0*w0; s10+=a1*w0; s20+=a2*w0; s30+=a3*w0;
              s01+=a0*w1; s11+=a1*w1; s21+=a2*w1; s31+=a3*w1;
              s02+=a0*w2; s12+=a1*w2; s22+=a2*w2; s32+=a3*w2;
              s03+=a0*w3; s13+=a1*w3; s23+=a2*w3; s33+=a3*w3;
            }
            const idx r = r8_end;
            d0[r+0]-=s00; d0[r+1]-=s10; d0[r+2]-=s20; d0[r+3]-=s30;
            d1[r+0]-=s01; d1[r+1]-=s11; d1[r+2]-=s21; d1[r+3]-=s31;
            d2[r+0]-=s02; d2[r+1]-=s12; d2[r+2]-=s22; d2[r+3]-=s32;
            d3[r+0]-=s03; d3[r+1]-=s13; d3[r+2]-=s23; d3[r+3]-=s33;
          }
          for (idx r = std::max(r4_end, j + 4); r < r1; ++r) {
            double s0=0, s1=0, s2=0, s3=0;
            const double* ak = Lk0 + r;
            const double* w4 = Wj;
            for (idx k = 0; k < wk; ++k, ak += stride_a, w4 += 4) {
              const double a0 = ak[0];
              s0 += a0*w4[0]; s1 += a0*w4[1]; s2 += a0*w4[2]; s3 += a0*w4[3];
            }
            d0[r]-=s0; d1[r]-=s1; d2[r]-=s2; d3[r]-=s3;
          }
        } else {
          for (idx sr = sr_start; sr < n_r8; ++sr) {
            const idx r = r0 + sr * 8;
            const idx rr0=rel[r+0],rr1=rel[r+1],rr2=rel[r+2],rr3=rel[r+3];
            const idx rr4=rel[r+4],rr5=rel[r+5],rr6=rel[r+6],rr7=rel[r+7];
#if (defined(__aarch64__) || defined(__AVX__)) && !defined(QC_FORCE_SSE2_4X4)
            double s00=0,s10=0,s20=0,s30=0,s40=0,s50=0,s60=0,s70=0;
            double s01=0,s11=0,s21=0,s31=0,s41=0,s51=0,s61=0,s71=0;
            double s02=0,s12=0,s22=0,s32=0,s42=0,s52=0,s62=0,s72=0;
            double s03=0,s13=0,s23=0,s33=0,s43=0,s53=0,s63=0,s73=0;
            const double* __restrict__ a8 = A_blk + size_t(sr) * size_t(wk) * 8;
            const double* __restrict__ w4 = Wj;
            for (idx k = 0; k < wk; ++k, a8 += 8, w4 += 4) {
              const double a0=a8[0],a1=a8[1],a2=a8[2],a3=a8[3],a4=a8[4],a5=a8[5],a6=a8[6],a7=a8[7];
              const double w0=w4[0],w1=w4[1],w2=w4[2],w3=w4[3];
              s00+=a0*w0; s10+=a1*w0; s20+=a2*w0; s30+=a3*w0; s40+=a4*w0; s50+=a5*w0; s60+=a6*w0; s70+=a7*w0;
              s01+=a0*w1; s11+=a1*w1; s21+=a2*w1; s31+=a3*w1; s41+=a4*w1; s51+=a5*w1; s61+=a6*w1; s71+=a7*w1;
              s02+=a0*w2; s12+=a1*w2; s22+=a2*w2; s32+=a3*w2; s42+=a4*w2; s52+=a5*w2; s62+=a6*w2; s72+=a7*w2;
              s03+=a0*w3; s13+=a1*w3; s23+=a2*w3; s33+=a3*w3; s43+=a4*w3; s53+=a5*w3; s63+=a6*w3; s73+=a7*w3;
            }
            c0[rr0]-=s00; c0[rr1]-=s10; c0[rr2]-=s20; c0[rr3]-=s30; c0[rr4]-=s40; c0[rr5]-=s50; c0[rr6]-=s60; c0[rr7]-=s70;
            c1[rr0]-=s01; c1[rr1]-=s11; c1[rr2]-=s21; c1[rr3]-=s31; c1[rr4]-=s41; c1[rr5]-=s51; c1[rr6]-=s61; c1[rr7]-=s71;
            c2[rr0]-=s02; c2[rr1]-=s12; c2[rr2]-=s22; c2[rr3]-=s32; c2[rr4]-=s42; c2[rr5]-=s52; c2[rr6]-=s62; c2[rr7]-=s72;
            c3[rr0]-=s03; c3[rr1]-=s13; c3[rr2]-=s23; c3[rr3]-=s33; c3[rr4]-=s43; c3[rr5]-=s53; c3[rr6]-=s63; c3[rr7]-=s73;
#else
            const idx rrh[2][4] = {{rr0, rr1, rr2, rr3}, {rr4, rr5, rr6, rr7}};
            for (int half = 0; half < 2; ++half) {
              double s00=0,s10=0,s20=0,s30=0, s01=0,s11=0,s21=0,s31=0;
              double s02=0,s12=0,s22=0,s32=0, s03=0,s13=0,s23=0,s33=0;
              const double* __restrict__ a4 = A_blk + size_t(sr) * size_t(wk) * 8 + half * 4;
              const double* __restrict__ w4 = Wj;
              for (idx k = 0; k < wk; ++k, a4 += 8, w4 += 4) {
                const double a0=a4[0],a1=a4[1],a2=a4[2],a3=a4[3];
                const double w0=w4[0],w1=w4[1],w2=w4[2],w3=w4[3];
                s00+=a0*w0; s10+=a1*w0; s20+=a2*w0; s30+=a3*w0;
                s01+=a0*w1; s11+=a1*w1; s21+=a2*w1; s31+=a3*w1;
                s02+=a0*w2; s12+=a1*w2; s22+=a2*w2; s32+=a3*w2;
                s03+=a0*w3; s13+=a1*w3; s23+=a2*w3; s33+=a3*w3;
              }
              const idx h0=rrh[half][0],h1=rrh[half][1],h2=rrh[half][2],h3=rrh[half][3];
              c0[h0]-=s00; c0[h1]-=s10; c0[h2]-=s20; c0[h3]-=s30;
              c1[h0]-=s01; c1[h1]-=s11; c1[h2]-=s21; c1[h3]-=s31;
              c2[h0]-=s02; c2[h1]-=s12; c2[h2]-=s22; c2[h3]-=s32;
              c3[h0]-=s03; c3[h1]-=s13; c3[h2]-=s23; c3[h3]-=s33;
            }
#endif
          }
          if (has_r4 && j < r8_end) {
            double s00=0,s10=0,s20=0,s30=0, s01=0,s11=0,s21=0,s31=0;
            double s02=0,s12=0,s22=0,s32=0, s03=0,s13=0,s23=0,s33=0;
            const double* __restrict__ a4 = A_r4;
            const double* __restrict__ w4 = Wj;
            for (idx k = 0; k < wk; ++k, a4 += 4, w4 += 4) {
              const double a0=a4[0],a1=a4[1],a2=a4[2],a3=a4[3];
              const double w0=w4[0],w1=w4[1],w2=w4[2],w3=w4[3];
              s00+=a0*w0; s10+=a1*w0; s20+=a2*w0; s30+=a3*w0;
              s01+=a0*w1; s11+=a1*w1; s21+=a2*w1; s31+=a3*w1;
              s02+=a0*w2; s12+=a1*w2; s22+=a2*w2; s32+=a3*w2;
              s03+=a0*w3; s13+=a1*w3; s23+=a2*w3; s33+=a3*w3;
            }
            const idx r = r8_end;
            const idx rr0=rel[r+0],rr1=rel[r+1],rr2=rel[r+2],rr3=rel[r+3];
            c0[rr0]-=s00; c0[rr1]-=s10; c0[rr2]-=s20; c0[rr3]-=s30;
            c1[rr0]-=s01; c1[rr1]-=s11; c1[rr2]-=s21; c1[rr3]-=s31;
            c2[rr0]-=s02; c2[rr1]-=s12; c2[rr2]-=s22; c2[rr3]-=s32;
            c3[rr0]-=s03; c3[rr1]-=s13; c3[rr2]-=s23; c3[rr3]-=s33;
          }
          for (idx r = std::max(r4_end, j + 4); r < r1; ++r) {
            double s0=0, s1=0, s2=0, s3=0;
            const double* ak = Lk0 + r;
            const double* w4 = Wj;
            for (idx k = 0; k < wk; ++k, ak += stride_a, w4 += 4) {
              const double a0 = ak[0];
              s0 += a0*w4[0]; s1 += a0*w4[1]; s2 += a0*w4[2]; s3 += a0*w4[3];
            }
            const idx rr = rel[r];
            c0[rr]-=s0; c1[rr]-=s1; c2[rr]-=s2; c3[rr]-=s3;
          }
        }
      }

      // Tail columns j = 4*n_j4 .. nu-1 (at most 3) within row panel [r0 .. r1-1]
      for (idx j = n_j4 * 4; j < nu && j < r1; ++j) {
        double* cj = P + size_t(rel[j]) * size_t(m_s);
        idx r = std::max(r0, j);
        // Align to 8-row strip inside [r0 .. r8_end)
        for (; r < r8_end && ((r - r0) & 7) != 0; ++r) {
          double s0 = 0.0;
          const double* ak = Lk0 + r;
          const double* wkp = W0 + j;
          for (idx k = 0; k < wk; ++k, ak += stride_a, wkp += stride_w) s0 += ak[0] * wkp[0];
          cj[rel[r]] -= s0;
        }
        for (idx sr = (r - r0) / 8; r < r8_end && sr < n_r8; ++sr, r += 8) {
          double s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
          const double* a8 = A_blk + size_t(sr) * size_t(wk) * 8;
          const double* wkp = W0 + j;
          for (idx k = 0; k < wk; ++k, a8 += 8, wkp += stride_w) {
            const double w0 = wkp[0];
            s0+=a8[0]*w0; s1+=a8[1]*w0; s2+=a8[2]*w0; s3+=a8[3]*w0;
            s4+=a8[4]*w0; s5+=a8[5]*w0; s6+=a8[6]*w0; s7+=a8[7]*w0;
          }
          cj[rel[r+0]]-=s0; cj[rel[r+1]]-=s1; cj[rel[r+2]]-=s2; cj[rel[r+3]]-=s3;
          cj[rel[r+4]]-=s4; cj[rel[r+5]]-=s5; cj[rel[r+6]]-=s6; cj[rel[r+7]]-=s7;
        }
        for (; r < r1; ++r) {
          double s0 = 0.0;
          const double* ak = Lk0 + r;
          const double* wkp = W0 + j;
          for (idx k = 0; k < wk; ++k, ak += stride_a, wkp += stride_w) s0 += ak[0] * wkp[0];
          cj[rel[r]] -= s0;
        }
      }
    }
  }

  // Left-looking Blocked Supernodal LDL' numeric factorization.
  void numeric_supernodal(const std::vector<double>& Cx, const std::vector<double>& sign,
                          double pivot_eps, double pivot_delta,
                          std::vector<double>& sn_val, std::vector<double>& D,
                          std::vector<idx>& neg_raw_pivots, int& regularized,
                          double& min_raw_pivot) const {
    const size_t n_sn = sn_col_.size() > 0 ? sn_col_.size() - 1 : 0;
    std::fill(sn_val.begin(), sn_val.end(), 0.0);
    regularized = 0;
    min_raw_pivot = std::numeric_limits<double>::infinity();
    neg_raw_pivots.clear();

    const size_t nnz_c = Cx.size();
    for (size_t ep = 0; ep < nnz_c; ++ep) {
      sn_val[c_to_sn_val_[ep]] += Cx[ep];
    }

    std::fill(ws_upd_head_.begin(), ws_upd_head_.end(), -1);

    for (size_t sn = 0; sn < n_sn; ++sn) {
      const idx s = sn_col_[sn];
      const idx e = sn_col_[sn + 1];
      const idx w = e - s;
      const idx m_s = sn_row_ptr_[sn + 1] - sn_row_ptr_[sn];
      const idx* rows_s = sn_rows_.data() + sn_row_ptr_[sn];
      double* P = sn_val.data() + sn_val_off_[sn];

      idx k_sn = ws_upd_head_[sn];
      if (k_sn != -1) {
        for (idx p = 0; p < m_s; ++p) ws_row_map_[size_t(rows_s[p])] = p;

        while (k_sn != -1) {
          const idx next_in_list = ws_upd_next_[size_t(k_sn)];
          const idx sk = sn_col_[size_t(k_sn)];
          const idx wk = sn_col_[size_t(k_sn + 1)] - sk;
          const idx m_k = sn_row_ptr_[size_t(k_sn + 1)] - sn_row_ptr_[size_t(k_sn)];
          const idx* rows_k = sn_rows_.data() + sn_row_ptr_[size_t(k_sn)];
          const double* L_k = sn_val.data() + sn_val_off_[size_t(k_sn)];

          const idx p0 = ws_next_ptr_[size_t(k_sn)];
          idx p1 = p0;
          while (p1 < m_k && rows_k[p1] < e) ++p1;
          const idx nu = p1 - p0;
          const idx mu = m_k - p0;

          for (idx t = 0; t < mu; ++t) ws_rel_[size_t(t)] = ws_row_map_[size_t(rows_k[p0 + t])];
          const bool is_contig = (ws_rel_[size_t(mu - 1)] - ws_rel_[0] == mu - 1);

          if (wk == 1 && nu == 1) {
            const idx dst_col = ws_rel_[0];
            const double alpha = D[size_t(sk)] * L_k[p0];
            double* __restrict__ dst = P + size_t(dst_col) * size_t(m_s);
            const double* __restrict__ src = L_k + p0;
            if (is_contig) {
              double* __restrict__ dst_c = dst + dst_col;
              for (idx t = 0; t < mu; ++t) dst_c[t] -= alpha * src[t];
            } else {
              for (idx t = 0; t < mu; ++t) dst[ws_rel_[size_t(t)]] -= alpha * src[t];
            }
          } else if (wk == 1) {
            // Fast dedicated 4-column unrolled rank-1 update (zero ws_W_, zero length-1 k loop!)
            const double dk = D[size_t(sk)];
            const double* __restrict__ lk = L_k + p0;
            const idx* __restrict__ rel = ws_rel_.data();
            if (is_contig) {
              const idx rb = rel[0];
              idx j = 0;
              for (; j + 3 < nu; j += 4) {
                const double w0 = dk * lk[j + 0], w1 = dk * lk[j + 1];
                const double w2 = dk * lk[j + 2], w3 = dk * lk[j + 3];
                double* __restrict__ c0 = P + size_t(rb + j + 0) * size_t(m_s) + rb;
                double* __restrict__ c1 = P + size_t(rb + j + 1) * size_t(m_s) + rb;
                double* __restrict__ c2 = P + size_t(rb + j + 2) * size_t(m_s) + rb;
                double* __restrict__ c3 = P + size_t(rb + j + 3) * size_t(m_s) + rb;
                c0[j + 0] -= w0 * lk[j + 0];
                c0[j + 1] -= w0 * lk[j + 1]; c1[j + 1] -= w1 * lk[j + 1];
                c0[j + 2] -= w0 * lk[j + 2]; c1[j + 2] -= w1 * lk[j + 2]; c2[j + 2] -= w2 * lk[j + 2];
                for (idx r = j + 3; r < mu; ++r) {
                  const double lr = lk[r];
                  c0[r] -= w0 * lr; c1[r] -= w1 * lr; c2[r] -= w2 * lr; c3[r] -= w3 * lr;
                }
              }
              for (; j < nu; ++j) {
                const double wj = dk * lk[j];
                double* __restrict__ cj = P + size_t(rb + j) * size_t(m_s) + rb;
                for (idx r = j; r < mu; ++r) cj[r] -= wj * lk[r];
              }
            } else {
              idx j = 0;
              for (; j + 3 < nu; j += 4) {
                const double w0 = dk * lk[j + 0], w1 = dk * lk[j + 1];
                const double w2 = dk * lk[j + 2], w3 = dk * lk[j + 3];
                double* __restrict__ c0 = P + size_t(rel[j + 0]) * size_t(m_s);
                double* __restrict__ c1 = P + size_t(rel[j + 1]) * size_t(m_s);
                double* __restrict__ c2 = P + size_t(rel[j + 2]) * size_t(m_s);
                double* __restrict__ c3 = P + size_t(rel[j + 3]) * size_t(m_s);
                c0[rel[j + 0]] -= w0 * lk[j + 0];
                c0[rel[j + 1]] -= w0 * lk[j + 1]; c1[rel[j + 1]] -= w1 * lk[j + 1];
                c0[rel[j + 2]] -= w0 * lk[j + 2]; c1[rel[j + 2]] -= w1 * lk[j + 2]; c2[rel[j + 2]] -= w2 * lk[j + 2];
                for (idx r = j + 3; r < mu; ++r) {
                  const double lr = lk[r];
                  const idx rr = rel[r];
                  c0[rr] -= w0 * lr; c1[rr] -= w1 * lr; c2[rr] -= w2 * lr; c3[rr] -= w3 * lr;
                }
              }
              for (; j < nu; ++j) {
                const double wj = dk * lk[j];
                double* __restrict__ cj = P + size_t(rel[j]) * size_t(m_s);
                for (idx r = j; r < mu; ++r) cj[rel[r]] -= wj * lk[r];
              }
            }
          } else {
            ws_W_.resize(size_t(wk) * size_t(nu));
            for (idx k = 0; k < wk; ++k) {
              const double dk = D[size_t(sk + k)];
              const double* lk_row = L_k + size_t(k) * size_t(m_k) + p0;
              double* wk_row = ws_W_.data() + size_t(k) * size_t(nu);
              for (idx j = 0; j < nu; ++j) wk_row[j] = dk * lk_row[j];
            }

            const idx* rel = ws_rel_.data();
            const double* Lk0 = L_k + p0;
            const double* W0 = ws_W_.data();
            const size_t stride_a = size_t(m_k);
            const size_t stride_w = size_t(nu);

            if (nu >= 12 && wk >= 4 && mu >= 16) {
              supernode_gemm_packed(mu, nu, wk, m_s, Lk0, stride_a, W0, stride_w, P, rel, is_contig);
            } else {
              // Unpacked direct 4x4 path for small updates (avoids packing overhead)
              idx j = 0;
              for (; j + 3 < nu; j += 4) {
                double* c0 = P + size_t(rel[j + 0]) * size_t(m_s);
                double* c1 = P + size_t(rel[j + 1]) * size_t(m_s);
                double* c2 = P + size_t(rel[j + 2]) * size_t(m_s);
                double* c3 = P + size_t(rel[j + 3]) * size_t(m_s);

                double t00=0, t10=0, t11=0, t20=0, t21=0, t22=0;
                const double* ak_t = Lk0 + j;
                const double* wk_t = W0 + j;
                for (idx k = 0; k < wk; ++k, ak_t += stride_a, wk_t += stride_w) {
                  const double a0 = ak_t[0], a1 = ak_t[1], a2 = ak_t[2];
                  const double w0 = wk_t[0], w1 = wk_t[1], w2 = wk_t[2];
                  t00 += a0 * w0;
                  t10 += a1 * w0; t11 += a1 * w1;
                  t20 += a2 * w0; t21 += a2 * w1; t22 += a2 * w2;
                }
                c0[rel[j + 0]] -= t00;
                c0[rel[j + 1]] -= t10; c1[rel[j + 1]] -= t11;
                c0[rel[j + 2]] -= t20; c1[rel[j + 2]] -= t21; c2[rel[j + 2]] -= t22;

                idx r = j + 3;
                for (; r + 3 < mu; r += 4) {
                  double s00=0,s10=0,s20=0,s30=0, s01=0,s11=0,s21=0,s31=0;
                  double s02=0,s12=0,s22=0,s32=0, s03=0,s13=0,s23=0,s33=0;
                  const double* ak = Lk0 + r;
                  const double* wkp = W0 + j;
                  for (idx k = 0; k < wk; ++k, ak += stride_a, wkp += stride_w) {
                    const double a0 = ak[0], a1 = ak[1], a2 = ak[2], a3 = ak[3];
                    const double w0 = wkp[0], w1 = wkp[1], w2 = wkp[2], w3 = wkp[3];
                    s00 += a0*w0; s10 += a1*w0; s20 += a2*w0; s30 += a3*w0;
                    s01 += a0*w1; s11 += a1*w1; s21 += a2*w1; s31 += a3*w1;
                    s02 += a0*w2; s12 += a1*w2; s22 += a2*w2; s32 += a3*w2;
                    s03 += a0*w3; s13 += a1*w3; s23 += a2*w3; s33 += a3*w3;
                  }
                  const idx r0 = rel[r+0], r1 = rel[r+1], r2 = rel[r+2], r3 = rel[r+3];
                  c0[r0]-=s00; c0[r1]-=s10; c0[r2]-=s20; c0[r3]-=s30;
                  c1[r0]-=s01; c1[r1]-=s11; c1[r2]-=s21; c1[r3]-=s31;
                  c2[r0]-=s02; c2[r1]-=s12; c2[r2]-=s22; c2[r3]-=s32;
                  c3[r0]-=s03; c3[r1]-=s13; c3[r2]-=s23; c3[r3]-=s33;
                }
                for (; r < mu; ++r) {
                  double s0=0, s1=0, s2=0, s3=0;
                  const double* ak = Lk0 + r;
                  const double* wkp = W0 + j;
                  for (idx k = 0; k < wk; ++k, ak += stride_a, wkp += stride_w) {
                    const double a0 = ak[0];
                    s0 += a0*wkp[0]; s1 += a0*wkp[1]; s2 += a0*wkp[2]; s3 += a0*wkp[3];
                  }
                  const idx rr = rel[r];
                  c0[rr]-=s0; c1[rr]-=s1; c2[rr]-=s2; c3[rr]-=s3;
                }
              }
              for (; j < nu; ++j) {
                double* cj = P + size_t(rel[j]) * size_t(m_s);
                for (idx r = j; r < mu; ++r) {
                  double s0 = 0.0;
                  const double* ak = Lk0 + r;
                  const double* wkp = W0 + j;
                  for (idx k = 0; k < wk; ++k, ak += stride_a, wkp += stride_w) s0 += ak[0] * wkp[0];
                  cj[rel[r]] -= s0;
                }
              }
            }
          }

          ws_next_ptr_[size_t(k_sn)] = p1;
          if (p1 < m_k) {
            const idx tgt_sn = col_to_sn_[size_t(rows_k[p1])];
            ws_upd_next_[size_t(k_sn)] = ws_upd_head_[size_t(tgt_sn)];
            ws_upd_head_[size_t(tgt_sn)] = k_sn;
          }
          k_sn = next_in_list;
        }
      }

      // Fast path for width-1 supernodes (eliminates workspace resize & per-element finite branches!)
      if (w == 1) {
        double diag = P[0];
        if (!std::isfinite(diag))
          throw std::overflow_error("ldl: non-finite pivot in numeric factorization");
        const double signed_diag = sign[size_t(s)] * diag;
        if (signed_diag < min_raw_pivot) min_raw_pivot = signed_diag;
        if (signed_diag < 0.0) neg_raw_pivots.push_back(s);
        if (signed_diag < pivot_eps) {
          diag = sign[size_t(s)] * pivot_delta;
          ++regularized;
        }
        D[size_t(s)] = diag;
        P[0] = 1.0;
        const double inv_d = 1.0 / diag;
        if (!std::isfinite(inv_d))
          throw std::overflow_error("ldl: non-finite inverse pivot in numeric factorization");
        double chk = 0.0;
        for (idx r = 1; r < m_s; ++r) {
          const double lv = P[r] * inv_d;
          P[r] = lv;
          chk += lv;
        }
        if (!std::isfinite(chk))
          throw std::overflow_error("ldl: non-finite L entry in numeric factorization");
      } else {
      // Blocked Dense LDL' factorization of the m_s x w panel P in place!
      // For w > kPanelBlock (16), factors 16-column L1-resident blocks and updates
      // trailing columns [c1 .. w-1] via BLAS-3 packed 8x4/4x4 GEMM!
      for (idx c0 = 0; c0 < w; c0 += kPanelBlock) {
        const idx c1 = std::min(c0 + kPanelBlock, w);
        const idx bw = c1 - c0;
        const idx nu_t = w - c1;
        if (nu_t > 0 && ws_W_.size() < size_t(bw) * size_t(nu_t))
          ws_W_.resize(size_t(bw) * size_t(nu_t));
        if (ws_W_.size() < size_t(bw) * size_t(nu_t) + size_t(bw))
          ws_W_.resize(size_t(bw) * size_t(nu_t) + size_t(bw));
        double* W_pan = ws_W_.data();
        double* alpha_blk = ws_W_.data() + size_t(bw) * size_t(nu_t);

        for (idx c = c0; c < c1; ++c) {
          const idx gcol = s + c;
          double* col_c = P + size_t(c) * size_t(m_s);
          double diag = col_c[c];
          if (!std::isfinite(diag))
            throw std::overflow_error("ldl: non-finite pivot in numeric factorization");
          const double signed_diag = sign[size_t(gcol)] * diag;
          if (signed_diag < min_raw_pivot) min_raw_pivot = signed_diag;
          if (signed_diag < 0.0) neg_raw_pivots.push_back(gcol);
          if (signed_diag < pivot_eps) {
            diag = sign[size_t(gcol)] * pivot_delta;
            ++regularized;
          }
          D[size_t(gcol)] = diag;
          col_c[c] = 1.0;

          const double inv_d = 1.0 / diag;
          if (!std::isfinite(inv_d))
            throw std::overflow_error("ldl: non-finite inverse pivot in numeric factorization");

          // Save unscaled D*L entries for in-block [c+1..c1-1] and trailing [c1..w-1] before scaling col_c
          for (idx j = c + 1; j < c1; ++j) alpha_blk[j - c0] = col_c[j];
          if (nu_t > 0) {
            double* wp_row = W_pan + size_t(c - c0) * size_t(nu_t);
            for (idx j = 0; j < nu_t; ++j) wp_row[j] = col_c[c1 + j];
          }

          for (idx r = c + 1; r < m_s; ++r) {
            const double lv = col_c[r] * inv_d;
            if (!std::isfinite(lv))
              throw std::overflow_error("ldl: non-finite L entry in numeric factorization");
            col_c[r] = lv;
          }

          // Update only remaining columns [c+1 .. c1-1] inside this 16-column block!
          idx j = c + 1;
          for (; j + 3 < c1; j += 4) {
            const double a0 = alpha_blk[j + 0 - c0];
            const double a1 = alpha_blk[j + 1 - c0];
            const double a2 = alpha_blk[j + 2 - c0];
            const double a3 = alpha_blk[j + 3 - c0];
            double* cj0 = P + size_t(j + 0) * size_t(m_s);
            double* cj1 = P + size_t(j + 1) * size_t(m_s);
            double* cj2 = P + size_t(j + 2) * size_t(m_s);
            double* cj3 = P + size_t(j + 3) * size_t(m_s);
            cj0[j + 0] -= a0 * col_c[j + 0];
            cj0[j + 1] -= a0 * col_c[j + 1]; cj1[j + 1] -= a1 * col_c[j + 1];
            cj0[j + 2] -= a0 * col_c[j + 2]; cj1[j + 2] -= a1 * col_c[j + 2]; cj2[j + 2] -= a2 * col_c[j + 2];
            for (idx r = j + 3; r < m_s; ++r) {
              const double lr = col_c[r];
              cj0[r] -= a0 * lr; cj1[r] -= a1 * lr; cj2[r] -= a2 * lr; cj3[r] -= a3 * lr;
            }
          }
          for (; j < c1; ++j) {
            const double aj = alpha_blk[j - c0];
            double* cj = P + size_t(j) * size_t(m_s);
            for (idx r = j; r < m_s; ++r) cj[r] -= aj * col_c[r];
          }
        }

        // BLAS-3 trailing panel update on columns [c1 .. w-1], rows [c1 .. m_s-1] (100% contiguous!)
        if (nu_t > 0) {
          const idx mu_t = m_s - c1;
          // Build identity rel[t] = c1 + t for contiguous supernode_gemm_packed
          for (idx t = 0; t < mu_t; ++t) ws_rel_[size_t(t)] = c1 + t;
          const double* Lk0 = P + size_t(c0) * size_t(m_s) + c1;
          if (nu_t >= 8 && bw >= 4 && mu_t >= 16) {
            supernode_gemm_packed(mu_t, nu_t, bw, m_s, Lk0, size_t(m_s), W_pan, size_t(nu_t), P, ws_rel_.data(), true);
          } else {
            idx j = 0;
            for (; j + 3 < nu_t; j += 4) {
              double* d0 = P + size_t(c1 + j + 0) * size_t(m_s) + c1;
              double* d1 = P + size_t(c1 + j + 1) * size_t(m_s) + c1;
              double* d2 = P + size_t(c1 + j + 2) * size_t(m_s) + c1;
              double* d3 = P + size_t(c1 + j + 3) * size_t(m_s) + c1;
              double t00=0, t10=0, t11=0, t20=0, t21=0, t22=0;
              const double* ak_t = Lk0 + j;
              const double* wk_t = W_pan + j;
              for (idx k = 0; k < bw; ++k, ak_t += size_t(m_s), wk_t += size_t(nu_t)) {
                const double a0 = ak_t[0], a1 = ak_t[1], a2 = ak_t[2];
                const double w0 = wk_t[0], w1 = wk_t[1], w2 = wk_t[2];
                t00 += a0*w0; t10 += a1*w0; t11 += a1*w1; t20 += a2*w0; t21 += a2*w1; t22 += a2*w2;
              }
              d0[j+0]-=t00; d0[j+1]-=t10; d1[j+1]-=t11; d0[j+2]-=t20; d1[j+2]-=t21; d2[j+2]-=t22;
              idx r = j + 3;
              for (; r + 3 < mu_t; r += 4) {
                double s00=0,s10=0,s20=0,s30=0, s01=0,s11=0,s21=0,s31=0;
                double s02=0,s12=0,s22=0,s32=0, s03=0,s13=0,s23=0,s33=0;
                const double* ak = Lk0 + r;
                const double* wkp = W_pan + j;
                for (idx k = 0; k < bw; ++k, ak += size_t(m_s), wkp += size_t(nu_t)) {
                  const double a0=ak[0],a1=ak[1],a2=ak[2],a3=ak[3];
                  const double w0=wkp[0],w1=wkp[1],w2=wkp[2],w3=wkp[3];
                  s00+=a0*w0; s10+=a1*w0; s20+=a2*w0; s30+=a3*w0;
                  s01+=a0*w1; s11+=a1*w1; s21+=a2*w1; s31+=a3*w1;
                  s02+=a0*w2; s12+=a1*w2; s22+=a2*w2; s32+=a3*w2;
                  s03+=a0*w3; s13+=a1*w3; s23+=a2*w3; s33+=a3*w3;
                }
                d0[r+0]-=s00; d0[r+1]-=s10; d0[r+2]-=s20; d0[r+3]-=s30;
                d1[r+0]-=s01; d1[r+1]-=s11; d1[r+2]-=s21; d1[r+3]-=s31;
                d2[r+0]-=s02; d2[r+1]-=s12; d2[r+2]-=s22; d2[r+3]-=s32;
                d3[r+0]-=s03; d3[r+1]-=s13; d3[r+2]-=s23; d3[r+3]-=s33;
              }
              for (; r < mu_t; ++r) {
                double s0=0,s1=0,s2=0,s3=0;
                const double* ak = Lk0 + r;
                const double* wkp = W_pan + j;
                for (idx k = 0; k < bw; ++k, ak += size_t(m_s), wkp += size_t(nu_t)) {
                  const double a0 = ak[0];
                  s0+=a0*wkp[0]; s1+=a0*wkp[1]; s2+=a0*wkp[2]; s3+=a0*wkp[3];
                }
                d0[r]-=s0; d1[r]-=s1; d2[r]-=s2; d3[r]-=s3;
              }
            }
            for (; j < nu_t; ++j) {
              double* dj = P + size_t(c1 + j) * size_t(m_s) + c1;
              for (idx r = j; r < mu_t; ++r) {
                double s0 = 0.0;
                const double* ak = Lk0 + r;
                const double* wkp = W_pan + j;
                for (idx k = 0; k < bw; ++k, ak += size_t(m_s), wkp += size_t(nu_t)) s0 += ak[0] * wkp[0];
                dj[r] -= s0;
              }
            }
          }
        }
      }
      }

      // Register supernode sn for updating its first ancestor supernode!
      if (w < m_s) {
        ws_next_ptr_[sn] = w;
        const idx tgt_sn = col_to_sn_[size_t(rows_s[w])];
        ws_upd_next_[sn] = ws_upd_head_[size_t(tgt_sn)];
        ws_upd_head_[size_t(tgt_sn)] = idx(sn);
      }
    }
  }

  void solve_permuted_simplicial(std::vector<double>& w) const {
    const size_t* Lp = L_p_.data();
    const idx* Li = L_i_.data();
    const double* Lx = L_x_.data();
    const double* Dv = D_.data();
    double* wv = w.data();
    // Both forms subtract the columns from every entry in ascending order. Short rows are faster with their
    // sum in a register, long ones by columns, where consecutive operations do not wait for each other.
    if (reorder_solves_ && total_L_nnz_ < 8 * size_t(n_)) {
      for (idx i = 0; i < n_; ++i) {
        double acc = wv[i];
        const size_t q1 = row_ptr_[size_t(i) + 1];
        for (size_t q = row_ptr_[size_t(i)]; q < q1; ++q) acc -= Lx[row_at_[q]] * wv[row_col_[q]];
        wv[i] = acc;
      }
    } else {
      for (idx j = 0; j < n_; ++j) {
        const double wj = wv[j];
        const size_t p1 = Lp[j + 1];
        for (size_t p = Lp[j]; p < p1; ++p) wv[Li[p]] -= Lx[p] * wj;
      }
    }
    for (idx j = 0; j < n_; ++j) wv[j] /= Dv[j];
    for (idx t = 0; t < n_; ++t) {
      const idx j = reorder_solves_ ? by_depth_[size_t(t)] : n_ - 1 - t;
      double acc = wv[j];
      const size_t p0 = Lp[j], p1 = Lp[j + 1];
      for (size_t p = p0; p < p1; ++p) acc -= Lx[p] * wv[Li[p]];
      wv[j] = acc;
    }
  }

  void solve_permuted_supernodal(std::vector<double>& w) const {
    const size_t n_sn = sn_col_.size() > 0 ? sn_col_.size() - 1 : 0;
    double* wv = w.data();
    // Forward substitution: L y = b (4-column unrolled off-diagonal updates reduce indirect loads 4x!)
    for (size_t sn = 0; sn < n_sn; ++sn) {
      const idx s = sn_col_[sn];
      const idx width = sn_col_[sn + 1] - s;
      const idx m_s = sn_row_ptr_[sn + 1] - sn_row_ptr_[sn];
      const idx* rows = sn_rows_.data() + sn_row_ptr_[sn];
      const double* val = sn_val_.data() + sn_val_off_[sn];
      if (width == 1) {
        const double wc = wv[s];
        if (wc != 0.0 && m_s > 1) {
          if (sn_off_contig_[sn]) {
            double* __restrict__ dst = wv + rows[1];
            const double* __restrict__ src = val + 1;
            const idx len = m_s - 1;
            for (idx r = 0; r < len; ++r) dst[r] -= src[r] * wc;
          } else {
            for (idx r = 1; r < m_s; ++r) wv[rows[r]] -= val[r] * wc;
          }
        }
        continue;
      }
      // 1) Solve dense unit lower-triangular diagonal block [0..width-1]
      for (idx c = 0; c < width; ++c) {
        const double wc = wv[s + c];
        if (wc == 0.0) continue;
        const double* col_l = val + size_t(c) * size_t(m_s);
        for (idx r = c + 1; r < width; ++r) wv[s + r] -= col_l[r] * wc;
      }
      // 2) Update off-diagonal rows [width..m_s-1] 4 columns at a time (exact c=0..width-1 order!)
      if (width < m_s) {
        idx c = 0;
        for (; c + 3 < width; c += 4) {
          const double w0 = wv[s + c + 0], w1 = wv[s + c + 1];
          const double w2 = wv[s + c + 2], w3 = wv[s + c + 3];
          const double* l0 = val + size_t(c + 0) * size_t(m_s);
          const double* l1 = val + size_t(c + 1) * size_t(m_s);
          const double* l2 = val + size_t(c + 2) * size_t(m_s);
          const double* l3 = val + size_t(c + 3) * size_t(m_s);
          for (idx r = width; r < m_s; ++r) {
            const idx gr = rows[r];
            double cur = wv[gr];
            cur -= l0[r] * w0;
            cur -= l1[r] * w1;
            cur -= l2[r] * w2;
            cur -= l3[r] * w3;
            wv[gr] = cur;
          }
        }
        for (; c < width; ++c) {
          const double wc = wv[s + c];
          if (wc == 0.0) continue;
          const double* col_l = val + size_t(c) * size_t(m_s);
          for (idx r = width; r < m_s; ++r) wv[rows[r]] -= col_l[r] * wc;
        }
      }
    }
    // Diagonal scaling: D z = y (IEEE-754 exact division avoids 1.5-ULP reciprocal amplification)
    const double* Dv = D_.data();
    for (idx j = 0; j < n_; ++j) wv[j] /= Dv[j];
    // Backward substitution: L^T x = z (4-column unrolled off-diagonal dot products!)
    for (size_t sn_rev = n_sn; sn_rev > 0; --sn_rev) {
      const size_t sn = sn_rev - 1;
      const idx s = sn_col_[sn];
      const idx width = sn_col_[sn + 1] - s;
      const idx m_s = sn_row_ptr_[sn + 1] - sn_row_ptr_[sn];
      const idx* rows = sn_rows_.data() + sn_row_ptr_[sn];
      const double* val = sn_val_.data() + sn_val_off_[sn];
      if (width == 1) {
        double acc = wv[s];
        if (m_s > 1) {
          if (sn_off_contig_[sn]) {
            const double* __restrict__ src_w = wv + rows[1];
            const double* __restrict__ src_v = val + 1;
            const idx len = m_s - 1;
            for (idx r = 0; r < len; ++r) acc -= src_v[r] * src_w[r];
          } else {
            for (idx r = 1; r < m_s; ++r) acc -= val[r] * wv[rows[r]];
          }
        }
        wv[s] = acc;
        continue;
      }
      // 1) Subtract off-diagonal rows [width..m_s-1] for all columns 4 at a time
      if (width < m_s) {
        idx c = 0;
        for (; c + 3 < width; c += 4) {
          double a0 = wv[s + c + 0], a1 = wv[s + c + 1];
          double a2 = wv[s + c + 2], a3 = wv[s + c + 3];
          const double* l0 = val + size_t(c + 0) * size_t(m_s);
          const double* l1 = val + size_t(c + 1) * size_t(m_s);
          const double* l2 = val + size_t(c + 2) * size_t(m_s);
          const double* l3 = val + size_t(c + 3) * size_t(m_s);
          for (idx r = width; r < m_s; ++r) {
            const double wr = wv[rows[r]];
            a0 -= l0[r] * wr;
            a1 -= l1[r] * wr;
            a2 -= l2[r] * wr;
            a3 -= l3[r] * wr;
          }
          wv[s + c + 0] = a0; wv[s + c + 1] = a1; wv[s + c + 2] = a2; wv[s + c + 3] = a3;
        }
        for (; c < width; ++c) {
          double acc = wv[s + c];
          const double* col_l = val + size_t(c) * size_t(m_s);
          for (idx r = width; r < m_s; ++r) acc -= col_l[r] * wv[rows[r]];
          wv[s + c] = acc;
        }
      }
      // 2) Solve dense unit upper-triangular diagonal block [width-1..0]
      for (idx c = width - 1; c >= 0; --c) {
        double acc = wv[s + c];
        const double* col_l = val + size_t(c) * size_t(m_s);
        for (idx r = c + 1; r < width; ++r) acc -= col_l[r] * wv[s + r];
        wv[s + c] = acc;
      }
    }
  }

  LdlOptions opt_;
  idx n_ = 0;
  bool use_simplicial_ = false;
  std::vector<idx> perm_, pinv_, parent_, map_, analyzed_p_, analyzed_i_;
  Csc C_;

  // Simplicial CSC storage (used when use_simplicial_ == true)
  std::vector<size_t> L_p_;
  std::vector<idx> L_i_;
  std::vector<double> L_x_;
  // One nonzero L(row, col): its place in L_x_ and the end of its column. The first of `width` references
  // whose columns hold the same rows from here on is processed together with the others.
  struct RowRef { size_t at = 0, stop = 0; idx col = 0, width = 1; };
  std::vector<size_t> row_ptr_;
  std::vector<RowRef> row_ref_;
  std::vector<idx> diag_src_, low_ptr_, low_row_, low_src_;
  // Filled only when reorder_solves_ is set.
  bool reorder_solves_ = false;
  std::vector<size_t> row_at_;
  std::vector<idx> row_col_, by_depth_;

  // Supernode symbolic & numeric storage (used when use_simplicial_ == false)
  size_t total_L_nnz_ = 0;
  size_t total_sn_val_ = 0;
  std::vector<idx> sn_col_, col_to_sn_, sn_row_ptr_, sn_rows_;
  std::vector<uint8_t> sn_off_contig_;
  std::vector<size_t> sn_val_off_, c_to_sn_val_;
  std::vector<double> sn_val_;

  std::vector<double> D_, sign_;
  std::vector<idx> neg_raw_pivots_;
  int regularized_ = 0;
  double min_raw_pivot_ = std::numeric_limits<double>::infinity();
  bool factored_ = false;

  // Reusable workspaces (mutable so solve() / solve_raw() remain const & allocation-free)
  mutable std::vector<double> ws_Cx_, ws_sign_, ws_sn_val_, ws_L_x_, ws_D_;
  mutable std::vector<idx> ws_neg_raw_;
  // Simplicial numeric workspace (dense image of the current column)
  mutable std::vector<double> ws_col_;
  // Supernodal numeric workspaces
  mutable std::vector<idx> ws_row_map_, ws_upd_head_, ws_upd_next_, ws_next_ptr_, ws_rel_;
  mutable std::vector<double> ws_W_, ws_T_;
  // Solve / IR workspaces
  mutable std::vector<double> ws_wb_, ws_wx_, ws_r_, ws_dx_, ws_trial_, ws_next_r_;
  mutable std::vector<DoubleDouble> ws_dd_;
};

}  // namespace qc::sp
