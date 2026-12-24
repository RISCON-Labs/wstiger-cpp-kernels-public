// SPDX-License-Identifier: MIT OR Apache-2.0
// qc/qp_pipm.hpp (v6.14) - Zero-dependency C++20 Sparse Proximal Interior-Point QP Solver
//
// Solves general convex quadratic programs in unified form:
//   minimize    1/2 x' P x + q' x
//   subject to  l <= A x <= u
//
// Core algorithmic components (100% general-purpose, zero external dependencies):
//   1. Early-exit certified signed sparse LDL' nonconvexity witness detection
//   2. Exact 1-pass fixed-variable elimination + box-bound merging + single-row two-sided
//      general inequality representation (zero duplicate +g/-g rows)
//   3. Modified Ruiz equilibration (proper unblocked box-bound rescaling, scale_cost=false default)
//   4. True Proximal Interior-Point Method (IP-PMM / PIQP):
//        - Three-stage adaptive proximal regularization (1e-6/1e-4 -> 1e-10 -> 1e-13 -> 1e-15)
//        - Exact proximal box folding + symmetric inequality scaling gamma_i = min(1, sqrt(W_i))
//        - Separate primal/dual step lengths + safeguarded Mehrotra predictor-corrector
//        - Gondzio Multiple Centrality Corrections (MCC, zero-IR cheap solves)
//        - Portable Dekker-Knuth Double-Double residuals & iterative refinement (0-ULP deterministic)
//   5. Unscaled Double-Double Fixed-Box Active-Set Equality KKT Polish (with drop-retry)
//   6. Exact unscaled qpbenchmark stopping (Sterbenz-Neumaier + plain double) guaranteeing
//      zero false_solved, plus scale-invariant Farkas infeasibility certificates.
#pragma once
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "qc/qp_pipm.hpp requires IEEE-754 NaN/Inf semantics; do not build with -ffast-math or -ffinite-math-only"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "qc/ldl.hpp"
#include "qc/qp_admm.hpp"
#include "qc/sparse.hpp"

namespace qc::sp {

enum class PipmStatus {
  Solved,
  PrimalInfeasible,
  DualInfeasible,
  Nonconvex,
  MaxIters,
  NumericalFailure
};

struct PipmSettings {
  double tol_primal = 1e-9;     // unscaled primal residual target (qpbenchmark)
  double tol_dual = 1e-9;       // unscaled dual residual target (qpbenchmark)
  double tol_gap = 1e-9;        // unscaled absolute duality gap target (qpbenchmark)
  double tol_rel = 0.0;         // optional relative tolerance (0 => strict qpbenchmark abs tol)
  double inf_bound = 1e19;      // bounds with |b| >= inf_bound treated as infinite
  double psd_rel_tol = 1e-5;    // relative negative-curvature witness threshold (tolerates 6-digit SIF noise)
  double time_limit_s = 1000.0; // per-problem wall-clock guard (<=0 disables)
  int max_iter = 250;
  int ruiz_iters = 10;
  int kkt_refine_steps = 8;
  int max_mcc = 2;              // max Gondzio multiple centrality corrections per iteration
  bool scale_cost = false;      // matches PIQP default: avoids distorting unscaled dual/gap criteria
  bool polish = true;
  bool check_psd = true;
  int strategy = 0;             // 0 = fast pass, then robust pass only on failure; 1 = fast only; 2 = robust only
  Ordering ordering = Ordering::Amd;
};

struct PipmResult {
  PipmStatus status = PipmStatus::MaxIters;
  bool converged = false;
  bool nonconvex = false;
  bool numerical_failure = false;
  std::vector<double> x;        // primal solution (length n)
  std::vector<double> y;        // dual multipliers for l <= Ax <= u (length m)
  int iters = 0;
  double primal_res = std::numeric_limits<double>::infinity();
  double dual_res = std::numeric_limits<double>::infinity();
  double duality_gap = std::numeric_limits<double>::infinity();
  double rel_primal_res = std::numeric_limits<double>::infinity();
  double rel_dual_res = std::numeric_limits<double>::infinity();
  double obj = std::numeric_limits<double>::quiet_NaN();
  double mu = std::numeric_limits<double>::infinity();
  size_t kkt_n = 0;
  size_t kkt_nnz = 0;
  size_t L_nnz = 0;
};

namespace detail {

inline double neumaier_dot(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0.0, c = 0.0;
  const size_t n = a.size();
  for (size_t i = 0; i < n; ++i) {
    const double t = a[i] * b[i];
    const double u = s + t;
    if (std::fabs(s) >= std::fabs(t)) c += (s - u) + t;
    else c += (t - u) + s;
    s = u;
  }
  return s + c;
}

inline double pairwise_dot_range(const double* a, const double* b, size_t lo, size_t hi) {
  const size_t len = hi - lo;
  if (len <= 32) {
    double s = 0.0;
    for (size_t i = lo; i < hi; ++i) s += a[i] * b[i];
    return s;
  }
  const size_t mid = lo + (len >> 1);
  return pairwise_dot_range(a, b, lo, mid) + pairwise_dot_range(a, b, mid, hi);
}

inline double pairwise_dot(const std::vector<double>& a, const std::vector<double>& b) {
  return pairwise_dot_range(a.data(), b.data(), 0, a.size());
}

inline double plain_dot(const std::vector<double>& a, const std::vector<double>& b) {
  return pairwise_dot(a, b);
}

// Clang's cost model keeps loops with divisions scalar on two-lane targets, although vector code is faster
// there. Only for loops whose iterations are independent, so the results are the same either way.
#if defined(__clang__) && !defined(__OPTIMIZE_SIZE__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"  // sanitizer builds cannot follow the hint
#define QC_VECTORIZE _Pragma("clang loop vectorize(enable)")
#else
#define QC_VECTORIZE
#endif

// Largest |v[i]|, NaN entries ignored; four independent lanes, the maximum does not depend on the order.
inline double vec_inf_norm(const std::vector<double>& v) {
  double lane[4] = {0.0, 0.0, 0.0, 0.0};
  const double* const x = v.data();
  const size_t len = v.size(), whole = len - len % 4;
  for (size_t i = 0; i < whole; i += 4) {
    for (size_t k = 0; k < 4; ++k) {
      const double ax = std::fabs(x[i + k]);
      lane[k] = ax > lane[k] ? ax : lane[k];
    }
  }
  double m = std::max(std::max(lane[0], lane[1]), std::max(lane[2], lane[3]));
  for (size_t i = whole; i < len; ++i) {
    const double ax = std::fabs(x[i]);
    if (ax > m) m = ax;
  }
  return m;
}

// Largest step a in [0, 1] with v + a dv >= 0. The minimum of a set does not depend on the order: a NaN
// ratio never compares smaller, and a zero of either sign leaves as +0.0. Entries without a bound keep
// dv = 0 and never limit the step.
inline double max_step(const std::vector<double>& v, const std::vector<double>& dv) {
  double lane[4] = {1.0, 1.0, 1.0, 1.0};
  const double* const x = v.data();
  const double* const dx = dv.data();
  const size_t len = v.size(), whole = len - len % 4;
  for (size_t i = 0; i < whole; i += 4) {
    for (size_t k = 0; k < 4; ++k) {
      const double ratio = -x[i + k] / dx[i + k];
      const double least = ratio < lane[k] ? ratio : lane[k];
      lane[k] = dx[i + k] < 0.0 ? least : lane[k];
    }
  }
  double a = std::min(std::min(lane[0], lane[1]), std::min(lane[2], lane[3]));
  for (size_t i = whole; i < len; ++i)
    if (dx[i] < 0.0) a = std::min(a, -x[i] / dx[i]);
  return std::max(0.0, a);
}

// Loops over one side of a family of bounds: slack s, multiplier z, residual r, complementarity target c.
// z is zero exactly where this side has no bound (elsewhere it starts at 1 or more and is floored above
// zero, or is NaN); such entries keep their values, and their steps and targets are zero.

// rhs += (z r - c) / den for an upper bound, (c - z r) / den for a lower one.
template <bool Upper>
inline void add_bound_rhs(size_t len, const double* z, const double* r, const double* c, const double* den,
                          double* __restrict__ rhs) {
  QC_VECTORIZE
  for (size_t i = 0; i < len; ++i) {
    const double term = (Upper ? z[i] * r[i] - c[i] : c[i] - z[i] * r[i]) / den[i];
    const double sum = rhs[i] + term;
    rhs[i] = z[i] != 0.0 ? sum : rhs[i];
  }
}

// Step of z for the step dx of the bounded quantity.
template <bool Upper>
inline void multiplier_steps(size_t len, const double* z, const double* r, const double* c, const double* den,
                             const double* dx, double* __restrict__ dz) {
  QC_VECTORIZE
  for (size_t i = 0; i < len; ++i) {
    const double dzi = (z[i] * ((Upper ? dx[i] : -dx[i]) - r[i]) + c[i]) / den[i];
    dz[i] = z[i] != 0.0 ? dzi : 0.0;
  }
}

// Step of s for the steps of dx and z, in the form that is stable for z >= s or for z < s.
template <bool Upper>
inline void slack_steps(size_t len, const double* s, const double* z, const double* r, const double* c, double dlt,
                        const double* dx, const double* dz, double* __restrict__ ds) {
  QC_VECTORIZE
  for (size_t i = 0; i < len; ++i) {
    const double by_z = (c[i] - s[i] * dz[i]) / z[i];
    const double by_x = r[i] - (Upper ? dx[i] : -dx[i]) + dlt * dz[i];
    const double dsi = z[i] >= s[i] ? by_z : by_x;
    ds[i] = z[i] != 0.0 ? dsi : 0.0;
  }
}

// c = -s z - w clamp(ds dz, -cap, cap) + sig_mu
inline void corrector_target(size_t len, const double* s, const double* z, const double* ds, const double* dz,
                             double w, double cap, double sig_mu, double* __restrict__ c) {
  QC_VECTORIZE
  for (size_t i = 0; i < len; ++i) {
    const double p = ds[i] * dz[i];
    const double clamped = p < -cap ? -cap : (cap < p ? cap : p);
    const double ci = -s[i] * z[i] - w * (w != 0.0 ? clamped : 0.0) + sig_mu;
    c[i] = z[i] != 0.0 ? ci : 0.0;
  }
}

// Moves products (s + ap ds)(z + ad dz) outside [0.1, 10] target towards that interval.
inline void centrality_target(size_t len, const double* s, const double* ds, const double* z, const double* dz,
                              double ap, double ad, double target, double* __restrict__ c) {
  const double lo = 0.1 * target, hi = 10.0 * target;
  QC_VECTORIZE
  for (size_t i = 0; i < len; ++i) {
    const double v = (s[i] + ap * ds[i]) * (z[i] + ad * dz[i]);
    const double raise = std::min(lo - v, 10.0 * target);
    const double lower = std::max(hi - v, -0.5 * target);
    const double ci = v < lo ? raise : (v > hi ? lower : 0.0);
    c[i] = z[i] != 0.0 ? ci : 0.0;
  }
}

// v = max(floor, v + a dv) for a slack or a multiplier. Without a bound a slack stays 1 because dv = 0.
inline void advance_positive(double a, const std::vector<double>& dv, double floor, std::vector<double>& v) {
  const double* const d = dv.data();
  double* const x = v.data();
  const size_t len = v.size();
  QC_VECTORIZE
  for (size_t i = 0; i < len; ++i) {
    const double next = std::max(floor, x[i] + a * d[i]);
    x[i] = x[i] != 0.0 ? next : x[i];
  }
}

#if defined(__clang__) && !defined(__OPTIMIZE_SIZE__)
#pragma clang diagnostic pop
#endif
#undef QC_VECTORIZE

inline void sum_into(const std::vector<double>& a, const std::vector<double>& b, std::vector<double>& out) {
  for (size_t i = 0; i < out.size(); ++i) out[i] = a[i] + b[i];
}

inline double vec_l2_norm(const std::vector<double>& v) {
  double s = 0.0;
  for (double x : v) s += x * x;
  return std::sqrt(s);
}

inline void symv_upper_dd(const Csc& K, const double* v, std::vector<DoubleDouble>& y_dd) {
  const idx n = K.n;
  for (idx i = 0; i < n; ++i) y_dd[size_t(i)] = {0.0, 0.0};
  for (idx j = 0; j < n; ++j) {
    const double vj = v[size_t(j)];
    for (idx k = K.p[size_t(j)]; k < K.p[size_t(j) + 1]; ++k) {
      const idx r = K.i[size_t(k)];
      const double val = K.x[size_t(k)];
      if (vj != 0.0) dd_acc_prod(y_dd[size_t(r)], val, vj);
      if (r != j) {
        const double vr = v[size_t(r)];
        if (vr != 0.0) dd_acc_prod(y_dd[size_t(j)], val, vr);
      }
    }
  }
}

inline void gaxpy_dd(const Csc& M, const double* x, std::vector<DoubleDouble>& y_dd) {
  for (idx j = 0; j < M.n; ++j) {
    const double xj = x[size_t(j)];
    if (xj == 0.0) continue;
    for (idx k = M.p[size_t(j)]; k < M.p[size_t(j) + 1]; ++k) {
      dd_acc_prod(y_dd[size_t(M.i[size_t(k)])], M.x[size_t(k)], xj);
    }
  }
}

inline void gatxpy_dd(const Csc& M, const double* y, std::vector<DoubleDouble>& out_dd) {
  for (idx j = 0; j < M.n; ++j) {
    DoubleDouble acc = out_dd[size_t(j)];
    for (idx k = M.p[size_t(j)]; k < M.p[size_t(j) + 1]; ++k) {
      dd_acc_prod(acc, M.x[size_t(k)], y[size_t(M.i[size_t(k)])]);
    }
    out_dd[size_t(j)] = acc;
  }
}

// Machine-certified negative-curvature witness verification directly on original P_upper.
inline bool verify_neg_curvature_witness(const Csc& P_upper, const std::vector<double>& w_in,
                                         double scale_P, double psd_rel_tol) {
  const idx n = P_upper.n;
  double wn = 0.0;
  for (idx j = 0; j < n; ++j) {
    if (!std::isfinite(w_in[size_t(j)])) return false;
    wn = std::max(wn, std::fabs(w_in[size_t(j)]));
  }
  if (!(wn > 0.0) || !std::isfinite(wn)) return false;
  std::vector<double> w(size_t(n), 0.0);
  for (idx j = 0; j < n; ++j) w[size_t(j)] = w_in[size_t(j)] / wn;

  double q_s = 0.0, q_c = 0.0, bound = 0.0;
  auto add_q = [&](double term) {
    const double u = q_s + term;
    if (std::fabs(q_s) >= std::fabs(term)) q_c += (q_s - u) + term;
    else q_c += (term - u) + q_s;
    q_s = u;
  };
  for (idx j = 0; j < n; ++j) {
    const double wj = w[size_t(j)];
    if (wj == 0.0) continue;
    for (idx k = P_upper.p[size_t(j)]; k < P_upper.p[size_t(j) + 1]; ++k) {
      const idx i = P_upper.i[size_t(k)];
      const double v = P_upper.x[size_t(k)];
      const double wi = w[size_t(i)];
      if (wi == 0.0) continue;
      const double mult = (i == j) ? 1.0 : 2.0;
      add_q(mult * v * wi * wj);
      bound += mult * std::fabs(v) * std::fabs(wi) * std::fabs(wj);
    }
  }
  const double qP = q_s + q_c;
  if (!std::isfinite(qP) || !std::isfinite(bound)) return false;
  constexpr double kEps = std::numeric_limits<double>::epsilon();
  const double rel_thr = std::max(64.0 * kEps, psd_rel_tol);
  return qP < -rel_thr * std::max(bound, scale_P);
}

inline bool detect_nonconvex_certified(const Csc& P_upper, Ordering ordering, double psd_rel_tol) {
  const idx n = P_upper.n;
  if (n == 0 || P_upper.nnz() == 0) return false;

  double scale_P = 0.0;
  bool has_offdiag = false;
  std::vector<double> pdiag(size_t(n), 0.0);
  std::vector<double> off_abs_sum(size_t(n), 0.0);
  std::vector<idx> off_partner(size_t(n), -1);
  std::vector<double> off_val(size_t(n), 0.0);
  for (idx j = 0; j < n; ++j) {
    for (idx k = P_upper.p[size_t(j)]; k < P_upper.p[size_t(j) + 1]; ++k) {
      const idx i = P_upper.i[size_t(k)];
      const double v = P_upper.x[size_t(k)];
      const double av = std::fabs(v);
      if (av > scale_P) scale_P = av;
      if (i == j) {
        pdiag[size_t(j)] = v;
      } else if (v != 0.0) {
        has_offdiag = true;
        off_abs_sum[size_t(i)] += av;
        off_abs_sum[size_t(j)] += av;
        if (off_partner[size_t(i)] < 0) { off_partner[size_t(i)] = j; off_val[size_t(i)] = v; }
        if (off_partner[size_t(j)] < 0) { off_partner[size_t(j)] = i; off_val[size_t(j)] = v; }
      }
    }
  }
  if (!(scale_P > 0.0)) return false;

  bool gershgorin_psd = true;
  bool all_pos_diag = true;
  for (idx j = 0; j < n; ++j) {
    if (pdiag[size_t(j)] < -std::max(1e-12, psd_rel_tol) * scale_P) {
      std::vector<double> w(size_t(n), 0.0);
      w[size_t(j)] = 1.0;
      if (verify_neg_curvature_witness(P_upper, w, scale_P, psd_rel_tol)) return true;
    }
    if (pdiag[size_t(j)] == 0.0 && off_partner[size_t(j)] >= 0) {
      const idx i = off_partner[size_t(j)];
      const double b = off_val[size_t(j)];
      const double a = pdiag[size_t(i)];
      std::vector<double> w(size_t(n), 0.0);
      w[size_t(i)] = 1.0;
      w[size_t(j)] = ((b > 0.0) ? -1.0 : 1.0) * (std::fabs(a) + 1.0) / std::fabs(b);
      if (verify_neg_curvature_witness(P_upper, w, scale_P, psd_rel_tol)) return true;
    }
    if (pdiag[size_t(j)] < off_abs_sum[size_t(j)]) gershgorin_psd = false;
    if (!(pdiag[size_t(j)] > 0.0)) all_pos_diag = false;
  }

  // Diagonal or symmetric diagonally dominant matrices (Gershgorin) are provably PSD in O(nnz).
  if (!has_offdiag || gershgorin_psd) return false;

  // Scaled Gershgorin check on D^{-1/2} P D^{-1/2}: if diagonally dominant, P is provably PSD in O(nnz).
  if (all_pos_diag) {
    std::vector<double> inv_sd(size_t(n), 0.0), s_off(size_t(n), 0.0);
    for (idx j = 0; j < n; ++j) inv_sd[size_t(j)] = 1.0 / std::sqrt(pdiag[size_t(j)]);
    for (idx j = 0; j < n; ++j) {
      const double sj = inv_sd[size_t(j)];
      for (idx k = P_upper.p[size_t(j)]; k < P_upper.p[size_t(j) + 1]; ++k) {
        const idx i = P_upper.i[size_t(k)];
        if (i != j) {
          const double sav = std::fabs(P_upper.x[size_t(k)]) * inv_sd[size_t(i)] * sj;
          s_off[size_t(i)] += sav;
          s_off[size_t(j)] += sav;
        }
      }
    }
    bool scaled_dd_psd = true;
    for (idx j = 0; j < n; ++j) {
      if (!(s_off[size_t(j)] <= 1.0 - 1e-12)) { scaled_dd_psd = false; break; }
    }
    if (scaled_dd_psd) return false;
  }

  if (n > 8000 || P_upper.nnz() > 300000) return false;

  // Fast blocked supernodal LDL' certificate for positive-diagonal matrices:
  // if zero pivots are regularized (every D[k] >= 1e-13 * scale_P > 0), P is provably strictly PD (hence PSD)!
  // If negative raw pivots appear, attempt immediate witness certification; otherwise fall through to
  // exact zero-pivot-aware simplicial checker below (preserves 100% of rank-deficient leak detection).
  std::vector<idx> amd;  // amd_order(P_upper), shared by the two checks below
  if (all_pos_diag) {
    try {
      Ldl ldl_psd;
      LdlOptions lpo;
      const bool dense_p = (n >= 64) && (size_t(P_upper.nnz()) * 6 >= size_t(n) * size_t(n + 1));
      lpo.ordering = dense_p ? Ordering::Natural : ordering;
      lpo.pivot_eps = 1e-13 * scale_P;
      lpo.pivot_delta = 1e-11 * scale_P;
      lpo.refine_steps = 0;
      if (lpo.ordering == Ordering::Amd) amd = amd_order(P_upper);
      ldl_psd.analyze(P_upper, lpo, amd.empty() ? nullptr : &amd);
      if (ldl_psd.factor_fast(P_upper.x, {}, lpo.pivot_eps, lpo.pivot_delta)) {
        if (ldl_psd.regularized() == 0) return false;
        const auto& negs = ldl_psd.negative_raw_pivots();
        const size_t n_try = std::min<size_t>(negs.size(), 4);
        std::vector<double> x_wit;
        for (size_t t = 0; t < n_try; ++t) {
          if (ldl_psd.solve_unit_upper_transpose_prefix(negs[t], x_wit) &&
              verify_neg_curvature_witness(P_upper, x_wit, scale_P, psd_rel_tol)) {
            return true;
          }
        }
      }
    } catch (...) {
      // Fall through to exact simplicial checker
    }
  }

  std::vector<idx> perm;
  switch (ordering) {
    case Ordering::Natural: perm = natural_order(n); break;
    case Ordering::Rcm: perm = rcm_order(P_upper); break;
    case Ordering::MinDegree: perm = min_degree_order(P_upper); break;
    case Ordering::Amd: perm = amd.empty() ? amd_order(P_upper) : std::move(amd); break;
  }
  Csc C = permute_upper(P_upper, perm);

  // Column-by-column (left-looking) LDL' of the permuted Hessian S = P(perm, perm) that finds its
  // own structure on the way and stops at the first direction of negative curvature.
  //
  // After columns 0..j-1 are eliminated, let S^(j) be the Schur complement. For any v supported on
  // {j..n-1}, solving L(0:j,0:j)' x_head = -L(j:n,0:j)' v extends v to a vector x with
  // x' S x = v' S^(j) v, so negative curvature of S^(j) lifts to negative curvature of P.
  //  * S^(j)(j,j) < 0:                     v = e_j.
  //  * S^(j)(j,j) = 0, S^(j)(r,j) = s != 0: with d = S^(j)(r,r), v = e_r + t e_j has the value
  //    d + 2 s t. Among directions scaled to max-norm 1 the most negative value is reached at
  //    t = -sign(s) max(1, d / |s|), where it is at most -s^2 / max(|s|, d).
  // A column with a zero pivot is left out of L. Rounding never decides the answer: a direction
  // counts only if verify_neg_curvature_witness() confirms it on the original matrix.
  const Csc S_low = transpose(C);  // column j holds S(r, j) for r >= j, rows ascending
  const double zero_tol = 1e-13 * scale_P;
  const double neg_tol = -std::max(1e-12, psd_rel_tol) * scale_P;
  const double coupling_tol = std::max(1e-8, psd_rel_tol) * scale_P;
  constexpr size_t kMaxLEntries = 4000000;

  std::vector<idx> l_row;       // rows of L, ascending within a column
  std::vector<double> l_val;
  std::vector<size_t> l_beg(size_t(n) + 1, 0);
  std::vector<double> pivots(size_t(n), 0.0);
  std::vector<double> schur_diag(size_t(n), 0.0);  // running diagonal of S^(j)
  for (idx j = 0; j < n; ++j) {
    const idx first = S_low.p[size_t(j)];
    if (first < S_low.p[size_t(j) + 1] && S_low.i[size_t(first)] == j) schur_diag[size_t(j)] = S_low.x[size_t(first)];
  }
  // Finished columns wait in the list of the next row they contribute to.
  std::vector<idx> waiting(size_t(n), -1), wait_link(size_t(n), -1);
  std::vector<size_t> next_entry(size_t(n), 0);
  std::vector<double> col(size_t(n), 0.0);
  std::vector<idx> seen_in(size_t(n), -1), rows;

  auto lift_and_verify = [&](idx j, std::vector<double>& v) -> bool {
    for (idx c = j - 1; c >= 0; --c) {
      double dot = 0.0;
      for (size_t q = l_beg[size_t(c)]; q < l_beg[size_t(c) + 1]; ++q) dot += l_val[q] * v[size_t(l_row[q])];
      if (!std::isfinite(dot)) return false;
      v[size_t(c)] = -dot;
    }
    std::vector<double> x_wit(size_t(n), 0.0);
    for (idx c = 0; c < n; ++c) x_wit[size_t(perm[size_t(c)])] = v[size_t(c)];
    return verify_neg_curvature_witness(P_upper, x_wit, scale_P, psd_rel_tol);
  };

  for (idx j = 0; j < n; ++j) {
    l_beg[size_t(j) + 1] = l_beg[size_t(j)];
    rows.clear();
    auto touch = [&](idx r) {
      if (seen_in[size_t(r)] != j) { seen_in[size_t(r)] = j; rows.push_back(r); }
    };
    for (idx p = S_low.p[size_t(j)]; p < S_low.p[size_t(j) + 1]; ++p) {
      const idx r = S_low.i[size_t(p)];
      if (r == j) continue;
      touch(r);
      col[size_t(r)] = S_low.x[size_t(p)];
    }
    for (idx c = waiting[size_t(j)]; c != -1;) {
      const idx following = wait_link[size_t(c)];
      const size_t at = next_entry[size_t(c)];  // l_row[at] == j
      const size_t stop = l_beg[size_t(c) + 1];
      const double mult = l_val[at] * pivots[size_t(c)];
      for (size_t q = at + 1; q < stop; ++q) {
        touch(l_row[q]);
        col[size_t(l_row[q])] -= l_val[q] * mult;
      }
      if (at + 1 < stop) {
        const size_t r = size_t(l_row[at + 1]);
        next_entry[size_t(c)] = at + 1;
        wait_link[size_t(c)] = waiting[r];
        waiting[r] = c;
      }
      c = following;
    }

    const double d_j = schur_diag[size_t(j)];
    if (!std::isfinite(d_j)) return false;
    if (d_j < neg_tol) {
      std::vector<double> v(size_t(n), 0.0);
      v[size_t(j)] = 1.0;
      return lift_and_verify(j, v);
    }
    if (d_j <= zero_tol) {
      idx best_row = -1;
      double best_drop = 0.0, best_t = 0.0;
      for (idx r : rows) {
        const double s = col[size_t(r)];
        col[size_t(r)] = 0.0;
        if (!std::isfinite(s)) return false;
        const double as = std::fabs(s);
        if (!(as > coupling_tol)) continue;
        const double ratio = std::max(1.0, schur_diag[size_t(r)] / as);
        const double drop = as / ratio;
        if (drop > best_drop) {
          best_drop = drop;
          best_row = r;
          best_t = (s > 0.0) ? -ratio : ratio;
        }
      }
      if (best_row >= 0) {
        std::vector<double> v(size_t(n), 0.0);
        v[size_t(best_row)] = 1.0;
        v[size_t(j)] = best_t;
        if (lift_and_verify(j, v)) return true;
      }
      continue;
    }

    if (l_row.size() + rows.size() > kMaxLEntries) return false;
    std::sort(rows.begin(), rows.end());
    pivots[size_t(j)] = d_j;
    for (idx r : rows) {
      const double u = col[size_t(r)];
      col[size_t(r)] = 0.0;
      const double l = u / d_j;
      if (!std::isfinite(l)) return false;
      schur_diag[size_t(r)] -= l * u;
      l_row.push_back(r);
      l_val.push_back(l);
    }
    l_beg[size_t(j) + 1] = l_row.size();
    if (!rows.empty()) {
      next_entry[size_t(j)] = l_beg[size_t(j)];
      wait_link[size_t(j)] = waiting[size_t(rows.front())];
      waiting[size_t(rows.front())] = j;
    }
  }
  return false;
}

struct UnscaledMetrics {
  double primal_res = 0.0;
  double dual_res = 0.0;
  double dual_sign_viol = 0.0;
  double duality_gap = 0.0;
  double rel_primal = 0.0;
  double rel_dual = 0.0;
  double obj = 0.0;
  bool finite = true;
};

struct UnscaledScratch {
  std::vector<double> Px, Aty, Ax;
  std::vector<DoubleDouble> Px_dd, Aty_dd, Ax_dd;
  void resize(idx n, idx m, bool dd = false) {
    Px.resize(size_t(n));
    Aty.resize(size_t(n));
    Ax.resize(size_t(m));
    if (dd) {
      Px_dd.resize(size_t(n));
      Aty_dd.resize(size_t(n));
      Ax_dd.resize(size_t(m));
    }
  }
};

// Deterministic 0-ULP Right-Preconditioned GMRES (2-pass Kahan-Parlett MGS + Givens).
// Solves A * x = r0 (zero initial guess) using right preconditioner z = M^{-1} v.
// Returns true if a finite correction dx_out was produced; sets out_rel_est to final Hessenberg residual / beta.
template <typename ApplyA, typename ApplyMinv>
inline bool gmres_right_precond(
    idx N, int m_max, const std::vector<double>& r0,
    ApplyA&& apply_A, ApplyMinv&& apply_Minv,
    std::vector<double>& dx_out, double tol_rel, double* out_rel_est = nullptr) {
  dx_out.assign(size_t(N), 0.0);
  const double beta = vec_l2_norm(r0);
  if (!std::isfinite(beta) || !(beta > 0.0) || m_max <= 0 || N <= 0) {
    if (out_rel_est) *out_rel_est = 0.0;
    return false;
  }
  const int m = std::min(m_max, int(N));
  std::vector<std::vector<double>> V(size_t(m + 1), std::vector<double>(size_t(N), 0.0));
  std::vector<std::vector<double>> Z(size_t(m), std::vector<double>(size_t(N), 0.0));
  std::vector<double> H(size_t(m + 1) * size_t(m), 0.0);
  std::vector<double> cs(size_t(m), 0.0), sn(size_t(m), 0.0);
  std::vector<double> g(size_t(m + 1), 0.0);
  std::vector<double> w(size_t(N), 0.0);

  for (idx i = 0; i < N; ++i) V[0][size_t(i)] = r0[size_t(i)] / beta;
  g[0] = beta;

  int k_done = 0;
  for (int j = 0; j < m; ++j) {
    if (!apply_Minv(V[size_t(j)], Z[size_t(j)])) break;
    if (!apply_A(Z[size_t(j)], w)) break;

    // 2-pass Modified Gram-Schmidt (DGKS) for full orthogonality on ill-conditioned Krylov subspaces
    for (int pass = 0; pass < 2; ++pass) {
      for (int i = 0; i <= j; ++i) {
        double h_ij = 0.0;
        const double* vi = V[size_t(i)].data();
        double* wp = w.data();
        for (idx t = 0; t < N; ++t) h_ij += vi[t] * wp[t];
        if (!std::isfinite(h_ij)) return false;
        H[size_t(i) * size_t(m) + size_t(j)] += h_ij;
        for (idx t = 0; t < N; ++t) wp[t] -= h_ij * vi[t];
      }
    }
    const double h_next = vec_l2_norm(w);
    if (!std::isfinite(h_next)) break;
    H[size_t(j + 1) * size_t(m) + size_t(j)] = h_next;
    if (h_next > 1e-30 * beta) {
      for (idx t = 0; t < N; ++t) V[size_t(j + 1)][size_t(t)] = w[size_t(t)] / h_next;
    }

    // Apply previous Givens rotations to column j of H
    for (int i = 0; i < j; ++i) {
      const double h0 = H[size_t(i) * size_t(m) + size_t(j)];
      const double h1 = H[size_t(i + 1) * size_t(m) + size_t(j)];
      H[size_t(i) * size_t(m) + size_t(j)] = cs[size_t(i)] * h0 + sn[size_t(i)] * h1;
      H[size_t(i + 1) * size_t(m) + size_t(j)] = -sn[size_t(i)] * h0 + cs[size_t(i)] * h1;
    }
    const double a = H[size_t(j) * size_t(m) + size_t(j)];
    const double b = H[size_t(j + 1) * size_t(m) + size_t(j)];
    const double r = std::hypot(a, b);
    if (!(r > 1e-300) || !std::isfinite(r)) break;
    cs[size_t(j)] = a / r;
    sn[size_t(j)] = b / r;
    H[size_t(j) * size_t(m) + size_t(j)] = r;
    H[size_t(j + 1) * size_t(m) + size_t(j)] = 0.0;
    const double gj = g[size_t(j)];
    g[size_t(j)] = cs[size_t(j)] * gj;
    g[size_t(j + 1)] = -sn[size_t(j)] * gj;
    k_done = j + 1;

    if (std::fabs(g[size_t(j + 1)]) <= tol_rel * beta || h_next <= 1e-30 * beta) break;
  }
  if (k_done == 0) return false;

  // Back-substitute upper-triangular H[0..k_done-1, 0..k_done-1] * y = g[0..k_done-1]
  std::vector<double> y(size_t(k_done), 0.0);
  for (int i = k_done - 1; i >= 0; --i) {
    double s = g[size_t(i)];
    for (int j = i + 1; j < k_done; ++j) s -= H[size_t(i) * size_t(m) + size_t(j)] * y[size_t(j)];
    const double diag = H[size_t(i) * size_t(m) + size_t(i)];
    if (!(std::fabs(diag) > 1e-300)) return false;
    y[size_t(i)] = s / diag;
    if (!std::isfinite(y[size_t(i)])) return false;
  }
  for (int j = 0; j < k_done; ++j) {
    const double yj = y[size_t(j)];
    const double* zj = Z[size_t(j)].data();
    for (idx t = 0; t < N; ++t) dx_out[size_t(t)] += yj * zj[t];
  }
  for (double v : dx_out) if (!std::isfinite(v)) return false;
  if (out_rel_est) *out_rel_est = std::fabs(g[size_t(k_done)]) / beta;
  return true;
}

inline UnscaledMetrics eval_unscaled_metrics_buf(
    const Csc& P_upper, const std::vector<double>& q,
    const Csc& A, const std::vector<double>& l, const std::vector<double>& u,
    const std::vector<double>& x, const std::vector<double>& y,
    double inf_bound, UnscaledScratch& sc, bool high_prec = false) {
  UnscaledMetrics out;
  const idx n = P_upper.n;
  const idx m = A.m;
  for (double v : x) if (!std::isfinite(v)) { out.finite = false; return out; }
  for (double v : y) if (!std::isfinite(v)) { out.finite = false; return out; }

  sc.resize(n, m, high_prec);
  if (high_prec) {
    if (n > 0) {
      symv_upper_dd(P_upper, x.data(), sc.Px_dd);
      for (idx j = 0; j < n; ++j) sc.Px[size_t(j)] = sc.Px_dd[size_t(j)].hi + sc.Px_dd[size_t(j)].lo;
    }
    for (idx i = 0; i < m; ++i) sc.Ax_dd[size_t(i)] = {0.0, 0.0};
    for (idx j = 0; j < n; ++j) sc.Aty_dd[size_t(j)] = {0.0, 0.0};
    if (m > 0 && n > 0) {
      gaxpy_dd(A, x.data(), sc.Ax_dd);
      gatxpy_dd(A, y.data(), sc.Aty_dd);
    }
    for (idx i = 0; i < m; ++i) sc.Ax[size_t(i)] = sc.Ax_dd[size_t(i)].hi + sc.Ax_dd[size_t(i)].lo;
    for (idx j = 0; j < n; ++j) sc.Aty[size_t(j)] = sc.Aty_dd[size_t(j)].hi + sc.Aty_dd[size_t(j)].lo;
  } else {
    std::fill(sc.Px.begin(), sc.Px.end(), 0.0);
    std::fill(sc.Aty.begin(), sc.Aty.end(), 0.0);
    std::fill(sc.Ax.begin(), sc.Ax.end(), 0.0);
    if (n > 0) symv_upper(P_upper, x.data(), sc.Px.data());
    if (m > 0 && n > 0) {
      gaxpy(A, x.data(), sc.Ax.data());
      gatxpy(A, y.data(), sc.Aty.data());
    }
  }

  double rp = 0.0, sign_viol = 0.0, norm_ax = 0.0, norm_b = 0.0;
  double dual_bnd_s = 0.0, dual_bnd_c = 0.0;
  DoubleDouble bnd_dd = {0.0, 0.0};
  auto neumaier_add = [](double& s_val, double& c_val, double term) {
    const double t = s_val + term;
    if (std::fabs(s_val) >= std::fabs(term)) c_val += (s_val - t) + term;
    else c_val += (term - t) + s_val;
    s_val = t;
  };
  auto add_bnd = [&](double a_val, double b_val) {
    const double term = a_val * b_val;
    neumaier_add(dual_bnd_s, dual_bnd_c, term);
    dd_acc_prod(bnd_dd, a_val, b_val);
  };

  for (idx i = 0; i < m; ++i) {
    const double axi = sc.Ax[size_t(i)];
    const double li = l[size_t(i)];
    const double ui = u[size_t(i)];
    const double yi = y[size_t(i)];
    if (!std::isfinite(axi)) { out.finite = false; return out; }
    norm_ax = std::max(norm_ax, std::fabs(axi));
    const bool has_l = (li > -inf_bound);
    const bool has_u = (ui < inf_bound);
    if (has_l) {
      double viol_l = li - axi;
      if (high_prec) {
        const DoubleDouble dl = dd_add({li, 0.0}, {-sc.Ax_dd[size_t(i)].hi, -sc.Ax_dd[size_t(i)].lo});
        viol_l = std::max(viol_l, dl.hi + dl.lo);
      }
      rp = std::max(rp, viol_l);
      norm_b = std::max(norm_b, std::fabs(li));
    }
    if (has_u) {
      double viol_u = axi - ui;
      if (high_prec) {
        const DoubleDouble du = dd_add(sc.Ax_dd[size_t(i)], {-ui, 0.0});
        viol_u = std::max(viol_u, du.hi + du.lo);
      }
      rp = std::max(rp, viol_u);
      norm_b = std::max(norm_b, std::fabs(ui));
    }
    if (!has_u && yi > 0.0) sign_viol = std::max(sign_viol, yi);
    if (!has_l && yi < 0.0) sign_viol = std::max(sign_viol, -yi);

    if (has_u && yi > 0.0) add_bnd(ui, yi);
    if (has_l && yi < 0.0) add_bnd(li, yi);
  }

  double rd = 0.0, norm_px = 0.0, norm_q = 0.0, norm_aty = 0.0;
  DoubleDouble xPx_dd = {0.0, 0.0}, qx_dd = {0.0, 0.0};
  for (idx j = 0; j < n; ++j) {
    const double rj_fp = sc.Px[size_t(j)] + q[size_t(j)] + sc.Aty[size_t(j)];
    double rj_abs = std::fabs(rj_fp);
    if (high_prec) {
      const DoubleDouble rj_dd = dd_add(dd_add_d(sc.Px_dd[size_t(j)], q[size_t(j)]), sc.Aty_dd[size_t(j)]);
      const double rj_v = rj_dd.hi + rj_dd.lo;
      if (!std::isfinite(rj_v)) { out.finite = false; return out; }
      rj_abs = std::max(rj_abs, std::fabs(rj_v));
      dd_acc_prod(xPx_dd, x[size_t(j)], sc.Px_dd[size_t(j)].hi);
      dd_acc_prod(xPx_dd, x[size_t(j)], sc.Px_dd[size_t(j)].lo);
    } else {
      dd_acc_prod(xPx_dd, x[size_t(j)], sc.Px[size_t(j)]);
    }
    if (!std::isfinite(rj_fp)) { out.finite = false; return out; }
    rd = std::max(rd, rj_abs);
    norm_px = std::max(norm_px, std::fabs(sc.Px[size_t(j)]));
    norm_q = std::max(norm_q, std::fabs(q[size_t(j)]));
    norm_aty = std::max(norm_aty, std::fabs(sc.Aty[size_t(j)]));
    dd_acc_prod(qx_dd, q[size_t(j)], x[size_t(j)]);
  }

  // Exact 106-bit Double-Double 3-term gap (matches 50-digit exact Decimal & Python math.fsum)
  const DoubleDouble gap_dd_sum = dd_add(dd_add(xPx_dd, qx_dd), bnd_dd);
  const double gap_dd = std::fabs(gap_dd_sum.hi + gap_dd_sum.lo);

  // Fail-closed C11 verifier mirror (Neumaier dot on compensated Px + qx + bnd with Sterbenz 3-term sum)
  // guarantees c11_fs == 0 while avoiding extra O(nnz(P)) product-rounding drift.
  const double xPx_n = neumaier_dot(x, sc.Px);
  const double qx_n = neumaier_dot(q, x);
  const double bnd_n = dual_bnd_s + dual_bnd_c;
  double t0 = xPx_n, t1 = qx_n, t2 = bnd_n;
  if (std::fabs(t0) < std::fabs(t1)) std::swap(t0, t1);
  if (std::fabs(t1) < std::fabs(t2)) std::swap(t1, t2);
  if (std::fabs(t0) < std::fabs(t1)) std::swap(t0, t1);
  double gs = t0 + t1;
  double gc = (t0 - gs) + t1;
  double gs2 = gs + t2;
  gc += (std::fabs(gs) >= std::fabs(t2)) ? ((gs - gs2) + t2) : ((t2 - gs2) + gs);
  const double gap_c11 = std::fabs(gs2 + gc);

  const double gap = std::max(gap_dd, gap_c11);
  const double obj = 0.5 * (xPx_dd.hi + xPx_dd.lo) + (qx_dd.hi + qx_dd.lo);
  if (!std::isfinite(obj) || !std::isfinite(gap)) { out.finite = false; return out; }

  out.primal_res = rp;
  out.dual_res = rd;
  out.dual_sign_viol = sign_viol;
  out.duality_gap = gap;
  out.rel_primal = rp / std::max({1.0, norm_ax, norm_b});
  out.rel_dual = rd / std::max({1.0, norm_px, norm_q, norm_aty});
  out.obj = obj;
  return out;
}

inline UnscaledMetrics eval_unscaled_metrics(
    const Csc& P_upper, const std::vector<double>& q,
    const Csc& A, const std::vector<double>& l, const std::vector<double>& u,
    const std::vector<double>& x, const std::vector<double>& y,
    double inf_bound) {
  UnscaledScratch sc;
  return eval_unscaled_metrics_buf(P_upper, q, A, l, u, x, y, inf_bound, sc);
}

}  // namespace detail

namespace detail {
inline PipmResult solve_qp_pipm_pass(
    const Csc& P_upper, const std::vector<double>& q,
    const Csc& A, const std::vector<double>& l, const std::vector<double>& u,
    const PipmSettings& s = {}) {
  validate_csc(P_upper, true);
  validate_csc(A, false);
  validate_ordering(s.ordering);

  const idx n_orig = P_upper.n;
  const idx m_orig = A.m;
  if (A.n != n_orig) throw std::invalid_argument("pipm: A column count != P dimension");
  if (!size_matches_idx(q.size(), n_orig)) throw std::invalid_argument("pipm: q size != P dimension");
  if (!size_matches_idx(l.size(), m_orig) || !size_matches_idx(u.size(), m_orig))
    throw std::invalid_argument("pipm: l/u size != A row count");
  if (s.max_iter < 1) throw std::invalid_argument("pipm: max_iter must be >= 1");
  if (!(s.tol_primal >= 0.0) || !std::isfinite(s.tol_primal) ||
      !(s.tol_dual >= 0.0) || !std::isfinite(s.tol_dual) ||
      !(s.tol_gap >= 0.0) || !std::isfinite(s.tol_gap))
    throw std::invalid_argument("pipm: tolerances must be finite and non-negative");

  const auto t_start = std::chrono::steady_clock::now();
  // Robust pass: v6.11 precision policy (earlier 106-bit residuals, full KKT refinement).
  const bool robust = (s.strategy == 2);

  PipmResult res;
  res.x.assign(size_t(n_orig), 0.0);
  res.y.assign(size_t(m_orig), 0.0);

  for (idx i = 0; i < m_orig; ++i) {
    if (std::isnan(l[size_t(i)]) || std::isnan(u[size_t(i)]) || l[size_t(i)] > u[size_t(i)])
      throw std::invalid_argument("pipm: invalid bounds (NaN or l[i] > u[i])");
  }
  for (double v : q) if (!std::isfinite(v)) { res.status = PipmStatus::NumericalFailure; res.numerical_failure = true; return res; }
  for (double v : P_upper.x) if (!std::isfinite(v)) { res.status = PipmStatus::NumericalFailure; res.numerical_failure = true; return res; }
  for (double v : A.x) if (!std::isfinite(v)) { res.status = PipmStatus::NumericalFailure; res.numerical_failure = true; return res; }

  if (n_orig == 0) {
    for (idx i = 0; i < m_orig; ++i) {
      if ((l[size_t(i)] > -s.inf_bound && l[size_t(i)] > 1e-12) ||
          (u[size_t(i)] < s.inf_bound && u[size_t(i)] < -1e-12)) {
        res.status = PipmStatus::PrimalInfeasible;
        return res;
      }
    }
    res.status = PipmStatus::Solved;
    res.converged = true;
    res.primal_res = res.dual_res = res.duality_gap = res.rel_primal_res = res.rel_dual_res = res.obj = res.mu = 0.0;
    return res;
  }

  // 1. Fail-closed certified convexity check
  if (s.check_psd && detail::detect_nonconvex_certified(P_upper, s.ordering, s.psd_rel_tol)) {
    res.status = PipmStatus::Nonconvex;
    res.nonconvex = true;
    return res;
  }

  // 2. Exact 1-pass general presolve:
  //    - Merge all 1-nnz rows into tightest variable bounds
  //    - Eliminate fixed variables with exact Double-Double dual recovery
  //    - Keep multi-nnz equalities in Ae, and multi-nnz (1- or 2-sided) inequalities as ONE row in G
  std::vector<idx> row_nnz(size_t(m_orig), 0);
  std::vector<idx> row_single_col(size_t(m_orig), -1);
  std::vector<double> row_single_val(size_t(m_orig), 0.0);
  for (idx j = 0; j < n_orig; ++j) {
    for (idx k = A.p[size_t(j)]; k < A.p[size_t(j) + 1]; ++k) {
      const idx r = A.i[size_t(k)];
      const double v = A.x[size_t(k)];
      if (v != 0.0) {
        ++row_nnz[size_t(r)];
        row_single_col[size_t(r)] = j;
        row_single_val[size_t(r)] = v;
      }
    }
  }

  std::vector<char> orig_has_ub(size_t(n_orig), 0), orig_has_lb(size_t(n_orig), 0);
  std::vector<double> orig_ub_x(size_t(n_orig), s.inf_bound), orig_lb_x(size_t(n_orig), -s.inf_bound);
  std::vector<idx> orig_ub_row(size_t(n_orig), -1), orig_lb_row(size_t(n_orig), -1);
  std::vector<double> orig_ub_coef(size_t(n_orig), 1.0), orig_lb_coef(size_t(n_orig), 1.0);

  for (idx i = 0; i < m_orig; ++i) {
    const double li = l[size_t(i)];
    const double ui = u[size_t(i)];
    const bool hl = (li > -s.inf_bound);
    const bool hu = (ui < s.inf_bound);
    if (!hl && !hu) continue;

    if (row_nnz[size_t(i)] == 0) {
      if ((hl && li > 1e-12) || (hu && ui < -1e-12)) {
        res.status = PipmStatus::PrimalInfeasible;
        return res;
      }
      continue;
    }

    if (row_nnz[size_t(i)] == 1) {
      const idx j = row_single_col[size_t(i)];
      const double a = row_single_val[size_t(i)];
      auto apply_ub = [&](double cand) {
        if (!orig_has_ub[size_t(j)] || cand < orig_ub_x[size_t(j)]) {
          orig_has_ub[size_t(j)] = 1; orig_ub_x[size_t(j)] = cand;
          orig_ub_row[size_t(j)] = i; orig_ub_coef[size_t(j)] = a;
        }
      };
      auto apply_lb = [&](double cand) {
        if (!orig_has_lb[size_t(j)] || cand > orig_lb_x[size_t(j)]) {
          orig_has_lb[size_t(j)] = 1; orig_lb_x[size_t(j)] = cand;
          orig_lb_row[size_t(j)] = i; orig_lb_coef[size_t(j)] = a;
        }
      };
      if (a > 0.0) {
        if (hu) apply_ub(ui / a);
        if (hl) apply_lb(li / a);
      } else {
        if (hl) apply_ub(li / a);
        if (hu) apply_lb(ui / a);
      }
    }
  }

  std::vector<char> is_fixed(size_t(n_orig), 0);
  std::vector<double> x_fixed(size_t(n_orig), 0.0);
  std::vector<idx> orig_to_red(size_t(n_orig), -1);
  std::vector<idx> red_to_orig;
  std::vector<idx> fixed_vars;
  red_to_orig.reserve(size_t(n_orig));

  for (idx j = 0; j < n_orig; ++j) {
    if (orig_has_lb[size_t(j)] && orig_has_ub[size_t(j)]) {
      const double tol_b = 1e-12 * std::max(1.0, std::max(std::fabs(orig_lb_x[size_t(j)]), std::fabs(orig_ub_x[size_t(j)])));
      if (orig_lb_x[size_t(j)] > orig_ub_x[size_t(j)] + tol_b) {
        res.status = PipmStatus::PrimalInfeasible;
        return res;
      }
      if (orig_ub_x[size_t(j)] - orig_lb_x[size_t(j)] <= tol_b) {
        is_fixed[size_t(j)] = 1;
        x_fixed[size_t(j)] = 0.5 * (orig_lb_x[size_t(j)] + orig_ub_x[size_t(j)]);
        fixed_vars.push_back(j);
        continue;
      }
    }
    orig_to_red[size_t(j)] = idx(red_to_orig.size());
    red_to_orig.push_back(j);
  }

  const idx n = idx(red_to_orig.size());
  detail::UnscaledScratch u_scratch;

  auto recover_fixed_duals = [&](const std::vector<double>& x_full, std::vector<double>& y_full) {
    if (fixed_vars.empty()) return;
    std::vector<DoubleDouble> grad_dd(size_t(n_orig), {0.0, 0.0});
    for (idx j = 0; j < n_orig; ++j) {
      const double xj = x_full[size_t(j)];
      for (idx k = P_upper.p[size_t(j)]; k < P_upper.p[size_t(j) + 1]; ++k) {
        const idx r = P_upper.i[size_t(k)];
        const double v = P_upper.x[size_t(k)];
        if (xj != 0.0 && is_fixed[size_t(r)]) dd_acc_prod(grad_dd[size_t(r)], v, xj);
        if (r != j && is_fixed[size_t(j)]) {
          const double xr = x_full[size_t(r)];
          if (xr != 0.0) dd_acc_prod(grad_dd[size_t(j)], v, xr);
        }
      }
    }
    for (idx j : fixed_vars) {
      DoubleDouble acc = dd_add_d(grad_dd[size_t(j)], q[size_t(j)]);
      for (idx k = A.p[size_t(j)]; k < A.p[size_t(j) + 1]; ++k) {
        dd_acc_prod(acc, A.x[size_t(k)], y_full[size_t(A.i[size_t(k)])]);
      }
      const double net_dual = -(acc.hi + acc.lo);
      if (net_dual >= 0.0) {
        if (orig_ub_row[size_t(j)] >= 0) y_full[size_t(orig_ub_row[size_t(j)])] += net_dual / orig_ub_coef[size_t(j)];
      } else {
        if (orig_lb_row[size_t(j)] >= 0) y_full[size_t(orig_lb_row[size_t(j)])] += net_dual / orig_lb_coef[size_t(j)];
      }
    }
  };

  if (n == 0) {
    res.x = x_fixed;
    res.y.assign(size_t(m_orig), 0.0);
    recover_fixed_duals(res.x, res.y);
    auto met = detail::eval_unscaled_metrics_buf(P_upper, q, A, l, u, res.x, res.y, s.inf_bound, u_scratch);
    res.iters = 0; res.mu = 0.0;
    res.primal_res = met.primal_res; res.dual_res = met.dual_res;
    res.duality_gap = met.duality_gap; res.rel_primal_res = met.rel_primal;
    res.rel_dual_res = met.rel_dual; res.obj = met.obj;
    if (!met.finite) { res.status = PipmStatus::NumericalFailure; res.numerical_failure = true; return res; }
    if (met.primal_res > std::max(s.tol_primal, 1e-9)) { res.status = PipmStatus::PrimalInfeasible; return res; }
    if (met.primal_res <= s.tol_primal && met.dual_res <= s.tol_dual &&
        met.dual_sign_viol <= s.tol_dual && met.duality_gap <= s.tol_gap) {
      res.status = PipmStatus::Solved; res.converged = true;
    } else {
      res.status = PipmStatus::MaxIters;
    }
    return res;
  }

  // Build reduced P_red, q_red in O(nnz) directly (orig_to_red preserves strict column & row order!)
  std::vector<DoubleDouble> q_red_dd(size_t(n), {0.0, 0.0});
  for (idx rj = 0; rj < n; ++rj) q_red_dd[size_t(rj)] = {q[size_t(red_to_orig[size_t(rj)])], 0.0};

  Csc P_red;
  P_red.m = n;
  P_red.n = n;
  P_red.p.assign(size_t(n) + 1, 0);
  P_red.i.reserve(size_t(P_upper.nnz()));
  P_red.x.reserve(size_t(P_upper.nnz()));
  for (idx j = 0; j < n_orig; ++j) {
    const idx rj = orig_to_red[size_t(j)];
    for (idx k = P_upper.p[size_t(j)]; k < P_upper.p[size_t(j) + 1]; ++k) {
      const idx i = P_upper.i[size_t(k)];
      const double v = P_upper.x[size_t(k)];
      if (v == 0.0) continue;
      const idx ri = orig_to_red[size_t(i)];
      if (ri >= 0 && rj >= 0) {
        // Since i <= j and orig_to_red is strictly increasing on free vars, ri <= rj strictly sorted!
        P_red.i.push_back(ri);
        P_red.x.push_back(v);
      } else if (ri >= 0 && is_fixed[size_t(j)]) {
        dd_acc_prod(q_red_dd[size_t(ri)], v, x_fixed[size_t(j)]);
      } else if (rj >= 0 && is_fixed[size_t(i)]) {
        dd_acc_prod(q_red_dd[size_t(rj)], v, x_fixed[size_t(i)]);
      }
    }
    if (rj >= 0) P_red.p[size_t(rj) + 1] = idx(P_red.i.size());
  }
  std::vector<double> q_red(size_t(n), 0.0);
  for (idx rj = 0; rj < n; ++rj) q_red[size_t(rj)] = q_red_dd[size_t(rj)].hi + q_red_dd[size_t(rj)].lo;

  std::vector<DoubleDouble> shift_dd(size_t(m_orig), {0.0, 0.0});
  std::vector<idx> rem_nnz(size_t(m_orig), 0);
  for (idx j = 0; j < n_orig; ++j) {
    const bool fx = (is_fixed[size_t(j)] != 0);
    const double xfj = x_fixed[size_t(j)];
    for (idx k = A.p[size_t(j)]; k < A.p[size_t(j) + 1]; ++k) {
      const idx r = A.i[size_t(k)];
      const double v = A.x[size_t(k)];
      if (v == 0.0) continue;
      if (fx) dd_acc_prod(shift_dd[size_t(r)], v, xfj);
      else ++rem_nnz[size_t(r)];
    }
  }

  std::vector<idx> eq_orig_row;
  std::vector<double> b_e;
  std::vector<idx> orig_to_eq(size_t(m_orig), -1);

  std::vector<idx> g_orig_row;
  std::vector<char> has_gu, has_gl;
  std::vector<double> hu_g, hl_g;
  std::vector<idx> orig_to_g(size_t(m_orig), -1);

  for (idx i = 0; i < m_orig; ++i) {
    if (row_nnz[size_t(i)] <= 1) continue;
    const double li = l[size_t(i)];
    const double ui = u[size_t(i)];
    const bool hl = (li > -s.inf_bound);
    const bool hu = (ui < s.inf_bound);
    if (!hl && !hu) continue;

    const double sh = shift_dd[size_t(i)].hi + shift_dd[size_t(i)].lo;
    const double li_eff = hl ? (li - sh) : -s.inf_bound;
    const double ui_eff = hu ? (ui - sh) : s.inf_bound;

    if (rem_nnz[size_t(i)] == 0) {
      const double tol_z = 1e-9 * std::max(1.0, std::max(hl ? std::fabs(li) : 0.0, hu ? std::fabs(ui) : 0.0));
      if ((hl && li_eff > tol_z) || (hu && ui_eff < -tol_z)) {
        res.status = PipmStatus::PrimalInfeasible;
        return res;
      }
      continue;
    }

    const double bscale = std::max(1.0, std::max(hl ? std::fabs(li_eff) : 0.0, hu ? std::fabs(ui_eff) : 0.0));
    const bool is_eq = (hl && hu && (ui_eff - li_eff) <= 1e-12 * bscale);
    if (is_eq) {
      orig_to_eq[size_t(i)] = idx(eq_orig_row.size());
      eq_orig_row.push_back(i);
      b_e.push_back(0.5 * (li_eff + ui_eff));
    } else {
      orig_to_g[size_t(i)] = idx(g_orig_row.size());
      g_orig_row.push_back(i);
      has_gu.push_back(hu ? 1 : 0);
      has_gl.push_back(hl ? 1 : 0);
      hu_g.push_back(ui_eff);
      hl_g.push_back(li_eff);
    }
  }

  const idx m_eq = idx(eq_orig_row.size());
  const idx m_g = idx(g_orig_row.size());

  // Direct O(nnz) CSC filter into Ae and G (orig_to_eq / orig_to_g preserve strict sorted row order!)
  Csc Ae, G;
  Ae.m = m_eq; Ae.n = n; Ae.p.assign(size_t(n) + 1, 0);
  G.m = m_g; G.n = n; G.p.assign(size_t(n) + 1, 0);
  for (idx j = 0; j < n_orig; ++j) {
    const idx rj = orig_to_red[size_t(j)];
    if (rj < 0) continue;
    for (idx k = A.p[size_t(j)]; k < A.p[size_t(j) + 1]; ++k) {
      const idx r = A.i[size_t(k)];
      const double v = A.x[size_t(k)];
      if (v == 0.0) continue;
      const idx ei = orig_to_eq[size_t(r)];
      if (ei >= 0) { Ae.i.push_back(ei); Ae.x.push_back(v); }
      else {
        const idx gi = orig_to_g[size_t(r)];
        if (gi >= 0) { G.i.push_back(gi); G.x.push_back(v); }
      }
    }
    Ae.p[size_t(rj) + 1] = idx(Ae.i.size());
    G.p[size_t(rj) + 1] = idx(G.i.size());
  }

  std::vector<char> has_ub(size_t(n), 0), has_lb(size_t(n), 0);
  std::vector<double> ub_x(size_t(n), s.inf_bound), lb_x(size_t(n), -s.inf_bound);
  std::vector<idx> ub_row(size_t(n), -1), lb_row(size_t(n), -1);
  std::vector<double> ub_coef(size_t(n), 1.0), lb_coef(size_t(n), 1.0);
  idx n_bu = 0, n_bl = 0, n_gu = 0, n_gl = 0;
  for (idx rj = 0; rj < n; ++rj) {
    const idx oj = red_to_orig[size_t(rj)];
    has_ub[size_t(rj)] = orig_has_ub[size_t(oj)];
    has_lb[size_t(rj)] = orig_has_lb[size_t(oj)];
    ub_x[size_t(rj)] = orig_ub_x[size_t(oj)];
    lb_x[size_t(rj)] = orig_lb_x[size_t(oj)];
    ub_row[size_t(rj)] = orig_ub_row[size_t(oj)];
    lb_row[size_t(rj)] = orig_lb_row[size_t(oj)];
    ub_coef[size_t(rj)] = orig_ub_coef[size_t(oj)];
    lb_coef[size_t(rj)] = orig_lb_coef[size_t(oj)];
    if (has_ub[size_t(rj)]) ++n_bu;
    if (has_lb[size_t(rj)]) ++n_bl;
  }
  for (idx i = 0; i < m_g; ++i) {
    if (has_gu[size_t(i)]) ++n_gu;
    if (has_gl[size_t(i)]) ++n_gl;
  }
  const idx m_ineq_total = n_bu + n_bl + n_gu + n_gl;

  // 3. True Modified Ruiz Equilibration (no box-bound clamp; scale_cost=false default!)
  Csc Ps = P_red;
  std::vector<double> qs = q_red;
  Csc Aes = Ae;
  std::vector<double> bes = b_e;
  Csc Gs = G;
  std::vector<double> hus = hu_g;
  std::vector<double> hls = hl_g;
  std::vector<double> ubs = ub_x;
  std::vector<double> lbs = lb_x;

  std::vector<double> D(size_t(n), 1.0);
  std::vector<double> Ee(size_t(m_eq), 1.0);
  std::vector<double> Eg(size_t(m_g), 1.0);
  double c_scale = 1.0;

  if (s.ruiz_iters > 0) {
    std::vector<double> d_step(size_t(n), 1.0);
    std::vector<double> ee_step(size_t(m_eq), 1.0);
    std::vector<double> eg_step(size_t(m_g), 1.0);

    for (int it = 0; it < s.ruiz_iters; ++it) {
      std::fill(d_step.begin(), d_step.end(), 0.0);
      std::fill(ee_step.begin(), ee_step.end(), 0.0);
      std::fill(eg_step.begin(), eg_step.end(), 0.0);

      for (idx j = 0; j < n; ++j) {
        for (idx k = Ps.p[size_t(j)]; k < Ps.p[size_t(j) + 1]; ++k) {
          const idx i = Ps.i[size_t(k)];
          const double av = std::fabs(Ps.x[size_t(k)]);
          if (av > d_step[size_t(j)]) d_step[size_t(j)] = av;
          if (av > d_step[size_t(i)]) d_step[size_t(i)] = av;
        }
        for (idx k = Aes.p[size_t(j)]; k < Aes.p[size_t(j) + 1]; ++k) {
          const idx i = Aes.i[size_t(k)];
          const double av = std::fabs(Aes.x[size_t(k)]);
          if (av > d_step[size_t(j)]) d_step[size_t(j)] = av;
          if (av > ee_step[size_t(i)]) ee_step[size_t(i)] = av;
        }
        for (idx k = Gs.p[size_t(j)]; k < Gs.p[size_t(j) + 1]; ++k) {
          const idx i = Gs.i[size_t(k)];
          const double av = std::fabs(Gs.x[size_t(k)]);
          if (av > d_step[size_t(j)]) d_step[size_t(j)] = av;
          if (av > eg_step[size_t(i)]) eg_step[size_t(i)] = av;
        }
      }

      double max_dev = 0.0;
      for (idx j = 0; j < n; ++j) {
        const double v = (d_step[size_t(j)] > 1e-12) ? (1.0 / std::sqrt(d_step[size_t(j)])) : 1.0;
        double step = std::clamp(v, 1e-4, 1e4);
        const double d_new = std::clamp(D[size_t(j)] * step, 1e-8, 1e8);
        step = d_new / D[size_t(j)];
        d_step[size_t(j)] = step;
        D[size_t(j)] = d_new;
        max_dev = std::max(max_dev, std::fabs(step - 1.0));
      }
      for (idx i = 0; i < m_eq; ++i) {
        const double v = (ee_step[size_t(i)] > 1e-12) ? (1.0 / std::sqrt(ee_step[size_t(i)])) : 1.0;
        double step = std::clamp(v, 1e-4, 1e4);
        const double e_new = std::clamp(Ee[size_t(i)] * step, 1e-8, 1e8);
        step = e_new / Ee[size_t(i)];
        ee_step[size_t(i)] = step;
        Ee[size_t(i)] = e_new;
        max_dev = std::max(max_dev, std::fabs(step - 1.0));
      }
      for (idx i = 0; i < m_g; ++i) {
        const double v = (eg_step[size_t(i)] > 1e-12) ? (1.0 / std::sqrt(eg_step[size_t(i)])) : 1.0;
        double step = std::clamp(v, 1e-4, 1e4);
        const double e_new = std::clamp(Eg[size_t(i)] * step, 1e-8, 1e8);
        step = e_new / Eg[size_t(i)];
        eg_step[size_t(i)] = step;
        Eg[size_t(i)] = e_new;
        max_dev = std::max(max_dev, std::fabs(step - 1.0));
      }

      for (idx j = 0; j < n; ++j) {
        const double dj = d_step[size_t(j)];
        qs[size_t(j)] *= dj;
        if (has_ub[size_t(j)]) ubs[size_t(j)] /= dj;
        if (has_lb[size_t(j)]) lbs[size_t(j)] /= dj;
        for (idx k = Ps.p[size_t(j)]; k < Ps.p[size_t(j) + 1]; ++k)
          Ps.x[size_t(k)] *= d_step[size_t(Ps.i[size_t(k)])] * dj;
        for (idx k = Aes.p[size_t(j)]; k < Aes.p[size_t(j) + 1]; ++k)
          Aes.x[size_t(k)] *= ee_step[size_t(Aes.i[size_t(k)])] * dj;
        for (idx k = Gs.p[size_t(j)]; k < Gs.p[size_t(j) + 1]; ++k)
          Gs.x[size_t(k)] *= eg_step[size_t(Gs.i[size_t(k)])] * dj;
      }
      for (idx i = 0; i < m_eq; ++i) bes[size_t(i)] *= ee_step[size_t(i)];
      for (idx i = 0; i < m_g; ++i) {
        if (has_gu[size_t(i)]) hus[size_t(i)] *= eg_step[size_t(i)];
        if (has_gl[size_t(i)]) hls[size_t(i)] *= eg_step[size_t(i)];
      }

      if (s.scale_cost) {
        double sum_p = 0.0;
        idx nz_p_cols = 0;
        for (idx j = 0; j < n; ++j) {
          double col_m = 0.0;
          for (idx k = Ps.p[size_t(j)]; k < Ps.p[size_t(j) + 1]; ++k)
            col_m = std::max(col_m, std::fabs(Ps.x[size_t(k)]));
          if (col_m > 0.0) { sum_p += col_m; ++nz_p_cols; }
        }
        const double mean_p = (nz_p_cols > 0) ? (sum_p / double(nz_p_cols)) : 0.0;
        const double q_inf = detail::vec_inf_norm(qs);
        const double g_cost = std::max(mean_p, q_inf);
        if (g_cost > 1e-8) {
          const double cs_raw = std::clamp(1.0 / g_cost, 1e-4, 1e4);
          const double c_new = std::clamp(c_scale * cs_raw, 1e-6, 1e6);
          const double cs = c_new / c_scale;
          c_scale = c_new;
          for (double& v : Ps.x) v *= cs;
          for (double& v : qs) v *= cs;
          max_dev = std::max(max_dev, std::fabs(cs - 1.0));
        }
      }
      if (!robust && it >= 2 && max_dev < 1e-3) break;
    }
  }

  // 4. Build SQD KKT sparsity pattern ONCE in guaranteed O(nnz) (zero triplet sorting!)
  // Upper triangle blocks:
  //   cols [0 .. n-1]:          Ps (upper tri) with explicit diagonal (j, j) last in each col
  //   cols [n .. n+m_eq-1]:     Aes^T (row j < n) + diagonal (n+i, n+i) = -1.0
  //   cols [n+m_eq .. N_kkt-1]: Gs^T  (row j < n) + diagonal (n+m_eq+i, n+m_eq+i) = -1.0
  const idx N_kkt = n + m_eq + m_g;
  Csc K;
  K.m = N_kkt;
  K.n = N_kkt;
  K.p.assign(size_t(N_kkt) + 1, 0);
  // Count entries per column of K
  for (idx j = 0; j < n; ++j) {
    const idx c0 = Ps.p[size_t(j)], c1 = Ps.p[size_t(j) + 1];
    const bool has_diag = (c1 > c0 && Ps.i[size_t(c1 - 1)] == j);
    K.p[size_t(j) + 1] = (c1 - c0) + (has_diag ? 0 : 1);
  }
  for (idx j = 0; j < n; ++j) {
    for (idx k = Aes.p[size_t(j)]; k < Aes.p[size_t(j) + 1]; ++k)
      ++K.p[size_t(n + Aes.i[size_t(k)]) + 1];
    for (idx k = Gs.p[size_t(j)]; k < Gs.p[size_t(j) + 1]; ++k)
      ++K.p[size_t(n + m_eq + Gs.i[size_t(k)]) + 1];
  }
  for (idx i = 0; i < m_eq; ++i) ++K.p[size_t(n + i) + 1];
  for (idx i = 0; i < m_g; ++i) ++K.p[size_t(n + m_eq + i) + 1];
  for (idx j = 0; j < N_kkt; ++j) K.p[size_t(j) + 1] += K.p[size_t(j)];

  const size_t k_nnz = size_t(K.p[size_t(N_kkt)]);
  K.i.resize(k_nnz);
  K.x.resize(k_nnz);
  // Fill cols [0 .. n-1] from Ps
  for (idx j = 0; j < n; ++j) {
    const idx c0 = Ps.p[size_t(j)], c1 = Ps.p[size_t(j) + 1];
    idx dst = K.p[size_t(j)];
    for (idx k = c0; k < c1; ++k, ++dst) {
      K.i[size_t(dst)] = Ps.i[size_t(k)];
      K.x[size_t(dst)] = Ps.x[size_t(k)];
    }
    if (c1 == c0 || Ps.i[size_t(c1 - 1)] != j) {
      K.i[size_t(dst)] = j;
      K.x[size_t(dst)] = 0.0;
    }
  }
  // Fill cols [n .. N_kkt-1] by streaming j = 0..n-1 (rows strictly sorted!) then appending diagonal -1.0
  {
    std::vector<idx> wp(size_t(m_eq + m_g), 0);
    for (idx i = 0; i < m_eq + m_g; ++i) wp[size_t(i)] = K.p[size_t(n + i)];
    for (idx j = 0; j < n; ++j) {
      for (idx k = Aes.p[size_t(j)]; k < Aes.p[size_t(j) + 1]; ++k) {
        const idx ei = Aes.i[size_t(k)];
        const idx dst = wp[size_t(ei)]++;
        K.i[size_t(dst)] = j;
        K.x[size_t(dst)] = Aes.x[size_t(k)];
      }
      for (idx k = Gs.p[size_t(j)]; k < Gs.p[size_t(j) + 1]; ++k) {
        const idx gi = Gs.i[size_t(k)];
        const idx dst = wp[size_t(m_eq + gi)]++;
        K.i[size_t(dst)] = j;
        K.x[size_t(dst)] = Gs.x[size_t(k)];
      }
    }
    for (idx i = 0; i < m_eq + m_g; ++i) {
      const idx dst = wp[size_t(i)]++;
      K.i[size_t(dst)] = n + i;
      K.x[size_t(dst)] = -1.0;
    }
  }
  std::vector<idx> diag_pos(size_t(N_kkt), -1);
  std::vector<double> base_p_diag(size_t(n), 0.0);
  for (idx j = 0; j < N_kkt; ++j) {
    diag_pos[size_t(j)] = K.p[size_t(j) + 1] - 1;
    if (j < n) base_p_diag[size_t(j)] = K.x[size_t(diag_pos[size_t(j)])];
  }
  std::vector<double> base_g_kkt_x;
  std::vector<idx> g_kkt_row, g_kkt_pos;
  base_g_kkt_x.reserve(size_t(Gs.nnz()));
  g_kkt_row.reserve(size_t(Gs.nnz()));
  g_kkt_pos.reserve(size_t(Gs.nnz()));
  for (idx i = 0; i < m_g; ++i) {
    const idx col = n + m_eq + i;
    const idx c_end = diag_pos[size_t(col)];
    for (idx p = K.p[size_t(col)]; p < c_end; ++p) {
      g_kkt_pos.push_back(p);
      g_kkt_row.push_back(i);
      base_g_kkt_x.push_back(K.x[size_t(p)]);
    }
  }

  std::vector<double> signs(size_t(N_kkt), 1.0);
  for (idx i = n; i < N_kkt; ++i) signs[size_t(i)] = -1.0;

  LdlOptions lo;
  lo.ordering = s.ordering;
  lo.pivot_eps = 1e-14;
  lo.pivot_delta = 1e-12;
  lo.refine_steps = 0;
  Ldl ldl;
  ldl.analyze(K, lo);
  res.kkt_n = size_t(N_kkt);
  res.kkt_nnz = size_t(K.nnz());
  res.L_nnz = ldl.nnz_L();

  auto unscale_solution = [&](const std::vector<double>& xs, const std::vector<double>& nus,
                              const std::vector<double>& zgus, const std::vector<double>& zgls,
                              const std::vector<double>& zbus, const std::vector<double>& zbls,
                              std::vector<double>& x_out, std::vector<double>& y_out) {
    x_out.assign(size_t(n_orig), 0.0);
    for (idx j : fixed_vars) x_out[size_t(j)] = x_fixed[size_t(j)];
    for (idx rj = 0; rj < n; ++rj) x_out[size_t(red_to_orig[size_t(rj)])] = D[size_t(rj)] * xs[size_t(rj)];

    y_out.assign(size_t(m_orig), 0.0);
    const double inv_c = 1.0 / c_scale;
    for (idx ei = 0; ei < m_eq; ++ei)
      y_out[size_t(eq_orig_row[size_t(ei)])] = inv_c * Ee[size_t(ei)] * nus[size_t(ei)];
    for (idx gi = 0; gi < m_g; ++gi) {
      double z_net = 0.0;
      if (has_gu[size_t(gi)]) z_net += zgus[size_t(gi)];
      if (has_gl[size_t(gi)]) z_net -= zgls[size_t(gi)];
      y_out[size_t(g_orig_row[size_t(gi)])] = inv_c * Eg[size_t(gi)] * z_net;
    }
    for (idx rj = 0; rj < n; ++rj) {
      if (has_ub[size_t(rj)] && ub_row[size_t(rj)] >= 0) {
        const double zu_u = inv_c * zbus[size_t(rj)] / D[size_t(rj)];
        y_out[size_t(ub_row[size_t(rj)])] += zu_u / ub_coef[size_t(rj)];
      }
      if (has_lb[size_t(rj)] && lb_row[size_t(rj)] >= 0) {
        const double zl_u = inv_c * zbls[size_t(rj)] / D[size_t(rj)];
        y_out[size_t(lb_row[size_t(rj)])] -= zl_u / lb_coef[size_t(rj)];
      }
    }
    recover_fixed_duals(x_out, y_out);
  };

  std::vector<double> W_box(size_t(n), 0.0);
  std::vector<double> W_g(size_t(m_g), 1.0), gamma_g(size_t(m_g), 1.0), D_g(size_t(m_g), 1.0);
  std::vector<double> tmp_k(size_t(N_kkt), 0.0), res_k(size_t(N_kkt), 0.0), corr_k(size_t(N_kkt), 0.0);
  std::vector<double> trial_k(size_t(N_kkt), 0.0), next_r_k(size_t(N_kkt), 0.0);
  std::vector<DoubleDouble> dd_k(size_t(N_kkt), {0.0, 0.0});
  double cur_rho = 1e-6;
  double cur_delta = 1e-4;
  double cur_max_diag = 1.0;

  auto factor_kkt_prox = [&](double rho_val, double delta_val, double piv_eps, double piv_delta) -> bool {
    cur_rho = rho_val;
    cur_delta = delta_val;
    double md = std::max(1.0, delta_val);
    for (idx j = 0; j < n; ++j) {
      const double dj = base_p_diag[size_t(j)] + rho_val + W_box[size_t(j)];
      K.x[size_t(diag_pos[size_t(j)])] = dj;
      const double ad = std::fabs(dj);
      if (ad > md) md = ad;
    }
    for (idx i = 0; i < m_eq; ++i)
      K.x[size_t(diag_pos[size_t(n + i)])] = -delta_val;
    for (idx i = 0; i < m_g; ++i) {
      const double dgi = D_g[size_t(i)];
      K.x[size_t(diag_pos[size_t(n + m_eq + i)])] = -dgi;
      if (dgi > md) md = dgi;
    }
    cur_max_diag = md;
    const size_t n_gk = g_kkt_pos.size();
    for (size_t t = 0; t < n_gk; ++t)
      K.x[size_t(g_kkt_pos[t])] = gamma_g[size_t(g_kkt_row[t])] * base_g_kkt_x[t];
    return ldl.factor_fast(K.x, signs, piv_eps, piv_delta);
  };

  auto solve_kkt_prox = [&](const std::vector<double>& rhs, std::vector<double>& sol,
                            bool allow_dd, int max_steps, double* out_rel_res = nullptr,
                            bool force_tight_dd = false, double fp64_tol_override = 0.0) -> bool {
    if (!ldl.solve_raw_into(rhs, sol)) return false;
    if (max_steps <= 0) {
      if (out_rel_res) *out_rel_res = 0.0;
      return true;
    }

    auto calc_res = [&](const std::vector<double>& cand, std::vector<double>& r_out, bool dd) -> double {
      double rn2 = 0.0;
      if (dd) {
        detail::symv_upper_dd(K, cand.data(), dd_k);
        for (idx i = 0; i < N_kkt; ++i) {
          const DoubleDouble diff = dd_add({rhs[size_t(i)], 0.0}, {-dd_k[size_t(i)].hi, -dd_k[size_t(i)].lo});
          const double ri = diff.hi + diff.lo;
          if (!std::isfinite(ri)) return std::numeric_limits<double>::quiet_NaN();
          r_out[size_t(i)] = ri;
          rn2 += ri * ri;
        }
      } else {
        std::fill(tmp_k.begin(), tmp_k.end(), 0.0);
        symv_upper(K, cand.data(), tmp_k.data());
        for (idx i = 0; i < N_kkt; ++i) {
          const double ri = rhs[size_t(i)] - tmp_k[size_t(i)];
          if (!std::isfinite(ri)) return std::numeric_limits<double>::quiet_NaN();
          r_out[size_t(i)] = ri;
          rn2 += ri * ri;
        }
      }
      return std::sqrt(rn2);
    };

    const double bn = std::max(1.0, detail::vec_l2_norm(rhs));
    // Phase 1: Always check cheap FP64 residual first unless force_tight_dd (ultra_finetune).
    // Respects tolerance-aware fp64_tol_override so low/mid tolerances and early IPM steps avoid wasted IR.
    const double default_fp64_thr = allow_dd ? ((N_kkt > 20000) ? 1e-11 : 1e-12) : 1e-10;
    const double target_fp64 = (force_tight_dd ? 1e-14 : ((!robust && fp64_tol_override > 0.0) ? fp64_tol_override : default_fp64_thr)) * bn;
    bool cur_dd = force_tight_dd && allow_dd;
    double rn = calc_res(sol, res_k, cur_dd);
    if (!std::isfinite(rn)) return false;
    double target_r = cur_dd ? (1e-14 * bn) : target_fp64;
    if (rn <= target_r) {
      if (out_rel_res) *out_rel_res = rn / bn;
      return true;
    }

    // Refine in current precision (fast FP64 first); if FP64 stalls above target_r and allow_dd, escalate ONCE to DD!
    int steps_done = 0;
    while (steps_done < max_steps && rn > target_r) {
      if (!ldl.solve_raw_into(res_k, corr_k)) break;
      ++steps_done;
      bool ok = true;
      for (idx i = 0; i < N_kkt; ++i) {
        trial_k[size_t(i)] = sol[size_t(i)] + corr_k[size_t(i)];
        if (!std::isfinite(trial_k[size_t(i)])) { ok = false; break; }
      }
      if (!ok) break;
      const double rn_new = calc_res(trial_k, next_r_k, cur_dd);
      const double imp_thr = cur_dd ? 0.9 : 0.5;
      if (std::isfinite(rn_new) && rn_new < imp_thr * rn) {
        sol.swap(trial_k);
        res_k.swap(next_r_k);
        rn = rn_new;
      } else if (!cur_dd && allow_dd) {
        // Genuine FP64 cancellation floor reached: escalate lazily to 106-bit Dekker Double-Double!
        cur_dd = true;
        target_r = 1e-14 * bn;
        rn = calc_res(sol, res_k, true);
        if (!std::isfinite(rn) || rn <= target_r) break;
      } else {
        break;
      }
    }

    // Compact Right-Preconditioned GMRES fallback ONLY when DD IR stalled above 1e-9*bn
    // on a regularized factor (resolves perturbed-nullspace eigenvalues > 1 without wasting solves).
    if (allow_dd && rn > 1e-9 * bn && ldl.regularized() > 0 && N_kkt <= 25000) {
      if (!cur_dd) {
        cur_dd = true;
        rn = calc_res(sol, res_k, true);
      }
      if (std::isfinite(rn) && rn > 1e-11 * bn) {
        auto apply_K = [&](const std::vector<double>& z, std::vector<double>& w) -> bool {
          std::fill(w.begin(), w.end(), 0.0);
          symv_upper(K, z.data(), w.data());
          for (double v : w) if (!std::isfinite(v)) return false;
          return true;
        };
        auto apply_M = [&](const std::vector<double>& v, std::vector<double>& z) -> bool {
          return ldl.solve_raw_into(v, z);
        };
        std::vector<double> dx_gmres;
        if (detail::gmres_right_precond(N_kkt, 10, res_k, apply_K, apply_M, dx_gmres, 1e-12)) {
          bool ok = true;
          for (idx i = 0; i < N_kkt; ++i) {
            trial_k[size_t(i)] = sol[size_t(i)] + dx_gmres[size_t(i)];
            if (!std::isfinite(trial_k[size_t(i)])) { ok = false; break; }
          }
          if (ok) {
            const double rn_g = calc_res(trial_k, next_r_k, true);
            if (std::isfinite(rn_g) && rn_g < rn) {
              sol.swap(trial_k);
              res_k.swap(next_r_k);
              rn = rn_g;
            }
          }
        }
      }
    }
    if (out_rel_res) *out_rel_res = rn / bn;
    return true;
  };

  auto verify_primal_infeas_vec = [&](const std::vector<double>& vy) -> bool {
    const double nv = detail::vec_inf_norm(vy);
    if (!(nv > 1e-12) || !std::isfinite(nv)) return false;
    for (idx i = 0; i < m_orig; ++i) {
      if (!std::isfinite(vy[size_t(i)])) return false;
      if (u[size_t(i)] >= s.inf_bound && vy[size_t(i)] > 1e-9 * nv) return false;
      if (l[size_t(i)] <= -s.inf_bound && vy[size_t(i)] < -1e-9 * nv) return false;
    }
    std::vector<double> Aty_c(size_t(n_orig), 0.0);
    gatxpy(A, vy.data(), Aty_c.data());
    const double aty_inf = detail::vec_inf_norm(Aty_c);
    double cert_s = 0.0, cert_c = 0.0;
    for (idx i = 0; i < m_orig; ++i) {
      double term = 0.0;
      if (vy[size_t(i)] > 0.0 && u[size_t(i)] < s.inf_bound) term = u[size_t(i)] * vy[size_t(i)];
      else if (vy[size_t(i)] < 0.0 && l[size_t(i)] > -s.inf_bound) term = l[size_t(i)] * vy[size_t(i)];
      const double t = cert_s + term;
      if (std::fabs(cert_s) >= std::fabs(term)) cert_c += (cert_s - t) + term;
      else cert_c += (term - t) + cert_s;
      cert_s = t;
    }
    const double cert = cert_s + cert_c;
    const double ref_scale = std::min(nv, std::fabs(cert));
    return std::isfinite(cert) && cert < -1e-5 * nv && aty_inf <= 1e-8 * ref_scale;
  };

  auto verify_dual_infeas_vec = [&](const std::vector<double>& vx) -> bool {
    const double nx = detail::vec_inf_norm(vx);
    if (!(nx > 1e-12) || !std::isfinite(nx)) return false;
    for (double v : vx) if (!std::isfinite(v)) return false;
    std::vector<double> Px_c(size_t(n_orig), 0.0), Ax_c(size_t(m_orig), 0.0);
    symv_upper(P_upper, vx.data(), Px_c.data());
    gaxpy(A, vx.data(), Ax_c.data());
    const double px_inf = detail::vec_inf_norm(Px_c);
    const double qx_c = detail::neumaier_dot(q, vx);
    double rec_viol = 0.0;
    for (idx i = 0; i < m_orig; ++i) {
      if (u[size_t(i)] < s.inf_bound) rec_viol = std::max(rec_viol, Ax_c[size_t(i)]);
      if (l[size_t(i)] > -s.inf_bound) rec_viol = std::max(rec_viol, -Ax_c[size_t(i)]);
    }
    const double ref_scale = std::min(nx, std::fabs(qx_c));
    return std::isfinite(qx_c) && qx_c < -1e-5 * nx &&
           px_inf <= 1e-8 * ref_scale && rec_viol <= 1e-8 * ref_scale;
  };

  // safety = 0.90 (with exact Sterbenz-Neumaier + plain_dot max) guarantees 0 false_solved while avoiding
  // false MaxIters on solutions that already satisfy <= 9e-10!
  auto check_tol = [&](const detail::UnscaledMetrics& met) -> bool {
    if (!met.finite) return false;
    const double p_bar = std::max(s.tol_primal, s.tol_rel * (met.primal_res / std::max(met.rel_primal, 1e-30)));
    const double d_bar = std::max(s.tol_dual, s.tol_rel * (met.dual_res / std::max(met.rel_dual, 1e-30)));
    const double g_bar = std::max(s.tol_gap, s.tol_rel * std::max(1.0, std::fabs(met.obj)));
    const double safety_pd = (s.tol_rel == 0.0) ? 0.90 : 1.0;
    const double safety_g = (s.tol_rel == 0.0) ? 0.95 : 1.0;
    return met.primal_res <= safety_pd * p_bar && met.dual_res <= safety_pd * d_bar &&
           met.dual_sign_viol <= safety_pd * d_bar && met.duality_gap <= safety_g * g_bar;
  };

  std::vector<double> xs(size_t(n), 0.0), nus(size_t(m_eq), 0.0);
  std::vector<double> zgus(size_t(m_g), 0.0), sgus(size_t(m_g), 1.0);
  std::vector<double> zgls(size_t(m_g), 0.0), sgls(size_t(m_g), 1.0);
  std::vector<double> zbus(size_t(n), 0.0), sbus(size_t(n), 1.0);
  std::vector<double> zbls(size_t(n), 0.0), sbls(size_t(n), 1.0);
  std::vector<double> rhs(size_t(N_kkt), 0.0), sol(size_t(N_kkt), 0.0);

  // 5. Equality-only / unconstrained QP directly (m_ineq_total == 0)
  if (m_ineq_total == 0) {
    std::fill(W_box.begin(), W_box.end(), 0.0);
    for (idx j = 0; j < n; ++j) rhs[size_t(j)] = -qs[size_t(j)];
    for (idx i = 0; i < m_eq; ++i) rhs[size_t(n + i)] = bes[size_t(i)];

    double best_eq_score = std::numeric_limits<double>::infinity();
    std::vector<double> best_eq_x(size_t(n_orig), 0.0), best_eq_y(size_t(m_orig), 0.0);
    detail::UnscaledMetrics best_eq_met;
    bool any_ok = false;

    const double eq_rhs_scale = std::max({1.0, detail::vec_inf_norm(qs), detail::vec_inf_norm(bes)});
    const double eq_min_tol = std::min({s.tol_primal, s.tol_dual, s.tol_gap});
    const bool eq_need_hp = robust ? (s.tol_rel == 0.0 || eq_min_tol < 1e-7) : (eq_min_tol < 1e-6);
    const double eq_fp64_tol = (eq_min_tol >= 1e-4) ? 1e-10 : 1e-12;

    for (double reg_try : {1e-13, 1e-11, 1e-9, 1e-7}) {
      if (!factor_kkt_prox(reg_try, reg_try, 1e-14, 1e-12)) continue;
      // FP64-first lazy DD: fast tolerance-scaled IR before checking unscaled stopping.
      if (!solve_kkt_prox(rhs, sol, true, 8, nullptr, false, eq_fp64_tol)) continue;
      for (idx j = 0; j < n; ++j) xs[size_t(j)] = sol[size_t(j)];
      for (idx i = 0; i < m_eq; ++i) nus[size_t(i)] = sol[size_t(n + i)];

      // Fast check before outer DD polish: FP64 first, certify with 106-bit Dekker when needed!
      std::vector<double> tx, ty;
      unscale_solution(xs, nus, zgus, zgls, zbus, zbls, tx, ty);
      auto met0 = detail::eval_unscaled_metrics_buf(P_upper, q, A, l, u, tx, ty, s.inf_bound, u_scratch, false);
      if (met0.finite && check_tol(met0)) {
        const double sp0 = (met0.rel_primal > 1e-30) ? (met0.primal_res / met0.rel_primal) : 1.0;
        const double sd0 = (met0.rel_dual > 1e-30) ? (met0.dual_res / met0.rel_dual) : 1.0;
        const bool cert_eq = eq_need_hp || (1e-10 * std::max({sp0, sd0, std::fabs(met0.obj), 1.0}) >= 0.01 * eq_min_tol);
        if (cert_eq) {
          met0 = detail::eval_unscaled_metrics_buf(P_upper, q, A, l, u, tx, ty, s.inf_bound, u_scratch, true);
        }
        if (met0.finite && check_tol(met0)) {
          any_ok = true;
          best_eq_score = std::max({met0.primal_res, met0.dual_res, met0.dual_sign_viol, met0.duality_gap});
          best_eq_x = std::move(tx);
          best_eq_y = std::move(ty);
          best_eq_met = met0;
          break;
        }
      }

      std::vector<DoubleDouble> rx_dd(size_t(n), {0.0, 0.0}), re_dd(size_t(m_eq), {0.0, 0.0});
      std::vector<double> r_eq(size_t(N_kkt), 0.0), dx_eq(size_t(N_kkt), 0.0);
      for (int pp = 0; pp < 4; ++pp) {
        detail::symv_upper_dd(Ps, xs.data(), rx_dd);
        if (m_eq > 0) {
          detail::gatxpy_dd(Aes, nus.data(), rx_dd);
          for (idx i = 0; i < m_eq; ++i) re_dd[size_t(i)] = {0.0, 0.0};
          detail::gaxpy_dd(Aes, xs.data(), re_dd);
        }
        double mr = 0.0;
        for (idx j = 0; j < n; ++j) {
          const DoubleDouble d = dd_add({-qs[size_t(j)], 0.0}, {-rx_dd[size_t(j)].hi, -rx_dd[size_t(j)].lo});
          r_eq[size_t(j)] = d.hi + d.lo;
          mr = std::max(mr, std::fabs(r_eq[size_t(j)]));
        }
        for (idx i = 0; i < m_eq; ++i) {
          const DoubleDouble d = dd_add({bes[size_t(i)], 0.0}, {-re_dd[size_t(i)].hi, -re_dd[size_t(i)].lo});
          r_eq[size_t(n + i)] = d.hi + d.lo;
          mr = std::max(mr, std::fabs(r_eq[size_t(n + i)]));
        }
        if (mr < 1e-14 * eq_rhs_scale) break;
        if (!solve_kkt_prox(r_eq, dx_eq, true, 6, nullptr, false)) break;
        for (idx j = 0; j < n; ++j) xs[size_t(j)] += dx_eq[size_t(j)];
        for (idx i = 0; i < m_eq; ++i) nus[size_t(i)] += dx_eq[size_t(n + i)];
      }
      unscale_solution(xs, nus, zgus, zgls, zbus, zbls, tx, ty);
      auto met = detail::eval_unscaled_metrics_buf(P_upper, q, A, l, u, tx, ty, s.inf_bound, u_scratch, true);
      if (!met.finite) continue;
      any_ok = true;
      const double sc = std::max({met.primal_res, met.dual_res, met.dual_sign_viol, met.duality_gap});
      if (sc < best_eq_score) {
        best_eq_score = sc;
        best_eq_x = std::move(tx);
        best_eq_y = std::move(ty);
        best_eq_met = met;
      }
      if (check_tol(met)) break;
    }

    res.iters = 1; res.mu = 0.0;
    if (!any_ok) { res.status = PipmStatus::NumericalFailure; res.numerical_failure = true; return res; }
    res.x = std::move(best_eq_x); res.y = std::move(best_eq_y);
    res.primal_res = best_eq_met.primal_res; res.dual_res = best_eq_met.dual_res;
    res.duality_gap = best_eq_met.duality_gap; res.rel_primal_res = best_eq_met.rel_primal;
    res.rel_dual_res = best_eq_met.rel_dual; res.obj = best_eq_met.obj;
    if (check_tol(best_eq_met)) {
      res.status = PipmStatus::Solved; res.converged = true;
    } else if (best_eq_met.primal_res > 1e-4 && verify_primal_infeas_vec(res.y)) {
      res.status = PipmStatus::PrimalInfeasible;
    } else if (best_eq_met.dual_res > 1e-4 && verify_dual_infeas_vec(res.x)) {
      res.status = PipmStatus::DualInfeasible;
    } else {
      res.status = PipmStatus::MaxIters;
    }
    return res;
  }

  // 6. Proximal Mehrotra Starting Point
  for (idx j = 0; j < n; ++j)
    W_box[size_t(j)] = double(int(has_ub[size_t(j)]) + int(has_lb[size_t(j)]));
  for (idx i = 0; i < m_g; ++i) {
    const double wi = double(int(has_gu[size_t(i)]) + int(has_gl[size_t(i)]));
    W_g[size_t(i)] = wi;
    gamma_g[size_t(i)] = 1.0;
    D_g[size_t(i)] = 1.0 / wi + 1e-4;
  }
  double rho = 1e-6;
  double delta = 1e-4;
  if (!factor_kkt_prox(rho, delta, 1e-13, 1e-11)) {
    if (!factor_kkt_prox(1e-4, 1e-2, 1e-12, 1e-10)) {
      res.status = PipmStatus::NumericalFailure; res.numerical_failure = true; return res;
    }
  }
  for (idx j = 0; j < n; ++j) {
    double rj = -qs[size_t(j)];
    if (has_ub[size_t(j)]) rj += ubs[size_t(j)];
    if (has_lb[size_t(j)]) rj += lbs[size_t(j)];
    rhs[size_t(j)] = rj;
  }
  for (idx i = 0; i < m_eq; ++i) rhs[size_t(n + i)] = bes[size_t(i)];
  for (idx i = 0; i < m_g; ++i) {
    double b = 0.0;
    if (has_gu[size_t(i)]) b += hus[size_t(i)];
    if (has_gl[size_t(i)]) b += hls[size_t(i)];
    rhs[size_t(n + m_eq + i)] = b / W_g[size_t(i)];
  }
  if (!solve_kkt_prox(rhs, sol, false, 2)) {
    res.status = PipmStatus::NumericalFailure; res.numerical_failure = true; return res;
  }
  for (idx j = 0; j < n; ++j) xs[size_t(j)] = sol[size_t(j)];
  for (idx i = 0; i < m_eq; ++i) nus[size_t(i)] = sol[size_t(n + i)];

  std::vector<double> Gx(size_t(m_g), 0.0);
  if (m_g > 0) gaxpy(Gs, xs.data(), Gx.data());

  double min_s = 0.0, min_z = 0.0;
  for (idx i = 0; i < m_g; ++i) {
    const double z_net = sol[size_t(n + m_eq + i)];
    if (has_gu[size_t(i)]) {
      sgus[size_t(i)] = hus[size_t(i)] - Gx[size_t(i)];
      zgus[size_t(i)] = has_gl[size_t(i)] ? std::max(z_net, -sgus[size_t(i)]) : z_net;
      min_s = std::min(min_s, sgus[size_t(i)]);
      min_z = std::min(min_z, zgus[size_t(i)]);
    }
    if (has_gl[size_t(i)]) {
      sgls[size_t(i)] = Gx[size_t(i)] - hls[size_t(i)];
      zgls[size_t(i)] = has_gu[size_t(i)] ? std::max(-z_net, -sgls[size_t(i)]) : (-z_net);
      min_s = std::min(min_s, sgls[size_t(i)]);
      min_z = std::min(min_z, zgls[size_t(i)]);
    }
  }
  for (idx j = 0; j < n; ++j) {
    if (has_ub[size_t(j)]) {
      sbus[size_t(j)] = ubs[size_t(j)] - xs[size_t(j)];
      zbus[size_t(j)] = -sbus[size_t(j)];
      min_s = std::min(min_s, sbus[size_t(j)]);
      min_z = std::min(min_z, zbus[size_t(j)]);
    }
    if (has_lb[size_t(j)]) {
      sbls[size_t(j)] = xs[size_t(j)] - lbs[size_t(j)];
      zbls[size_t(j)] = -sbls[size_t(j)];
      min_s = std::min(min_s, sbls[size_t(j)]);
      min_z = std::min(min_z, zbls[size_t(j)]);
    }
  }

  const double ds0 = std::max(-1.5 * min_s, 0.0) + 1.0;
  const double dz0 = std::max(-1.5 * min_z, 0.0) + 1.0;
  // Standard Mehrotra (1992) starting-point shift for normal/moderate residuals (ds0, dz0 <= 2e4,
  // ds0*dz0 <= 2e8): eliminates the s=1.0 trap (ap~0.001 for 25+ iters on 1e3-1e4 scaled QPs)
  // while preventing astronomical mu_0 >> 1e8 launches on extreme-scale problems (e.g. BOYD2).
  if (ds0 <= 2e4 && dz0 <= 2e4 && ds0 * dz0 <= 2e8) {
    double sz_sum = 0.0, s_sum = 0.0, z_sum = 0.0;
    auto shift0 = [&](double& sv, double& zv) {
      sv += ds0; zv += dz0;
      sz_sum += sv * zv; s_sum += sv; z_sum += zv;
    };
    for (idx i = 0; i < m_g; ++i) {
      if (has_gu[size_t(i)]) shift0(sgus[size_t(i)], zgus[size_t(i)]);
      if (has_gl[size_t(i)]) shift0(sgls[size_t(i)], zgls[size_t(i)]);
    }
    for (idx j = 0; j < n; ++j) {
      if (has_ub[size_t(j)]) shift0(sbus[size_t(j)], zbus[size_t(j)]);
      if (has_lb[size_t(j)]) shift0(sbls[size_t(j)], zbls[size_t(j)]);
    }
    const double ds1 = (z_sum > 1e-12) ? std::min(0.5 * sz_sum / z_sum, 1e4) : 0.0;
    const double dz1 = (s_sum > 1e-12) ? std::min(0.5 * sz_sum / s_sum, 1e4) : 0.0;
    for (idx i = 0; i < m_g; ++i) {
      if (has_gu[size_t(i)]) { sgus[size_t(i)] += ds1; zgus[size_t(i)] += dz1; }
      if (has_gl[size_t(i)]) { sgls[size_t(i)] += ds1; zgls[size_t(i)] += dz1; }
    }
    for (idx j = 0; j < n; ++j) {
      if (has_ub[size_t(j)]) { sbus[size_t(j)] += ds1; zbus[size_t(j)] += dz1; }
      if (has_lb[size_t(j)]) { sbls[size_t(j)] += ds1; zbls[size_t(j)] += dz1; }
    }
  } else {
    for (idx i = 0; i < m_g; ++i) {
      if (has_gu[size_t(i)]) { sgus[size_t(i)] = std::max(sgus[size_t(i)], 1.0); zgus[size_t(i)] = std::max(zgus[size_t(i)], 1.0); }
      if (has_gl[size_t(i)]) { sgls[size_t(i)] = std::max(sgls[size_t(i)], 1.0); zgls[size_t(i)] = std::max(zgls[size_t(i)], 1.0); }
    }
    for (idx j = 0; j < n; ++j) {
      if (has_ub[size_t(j)]) { sbus[size_t(j)] = std::max(sbus[size_t(j)], 1.0); zbus[size_t(j)] = std::max(zbus[size_t(j)], 1.0); }
      if (has_lb[size_t(j)]) { sbls[size_t(j)] = std::max(sbls[size_t(j)], 1.0); zbls[size_t(j)] = std::max(zbls[size_t(j)], 1.0); }
    }
  }

  struct Step {
    std::vector<double> dx, dnu, dzgu, dsgu, dzgl, dsgl, dzbu, dsbu, dzbl, dsbl;
    void resize(idx n_, idx me_, idx mg_) {
      dx.assign(size_t(n_), 0.0); dnu.assign(size_t(me_), 0.0);
      dzgu.assign(size_t(mg_), 0.0); dsgu.assign(size_t(mg_), 0.0);
      dzgl.assign(size_t(mg_), 0.0); dsgl.assign(size_t(mg_), 0.0);
      dzbu.assign(size_t(n_), 0.0); dsbu.assign(size_t(n_), 0.0);
      dzbl.assign(size_t(n_), 0.0); dsbl.assign(size_t(n_), 0.0);
    }
  };
  Step aff, step, fb, mcc;
  aff.resize(n, m_eq, m_g);
  step.resize(n, m_eq, m_g);
  fb.resize(n, m_eq, m_g);
  mcc.resize(n, m_eq, m_g);

  std::vector<double> rx(size_t(n), 0.0), re(size_t(m_eq), 0.0);
  std::vector<double> rgu(size_t(m_g), 0.0), rgl(size_t(m_g), 0.0);
  std::vector<double> rbu(size_t(n), 0.0), rbl(size_t(n), 0.0);
  std::vector<double> Pxs(size_t(n), 0.0), Aetnu(size_t(n), 0.0), Gtz(size_t(n), 0.0);
  std::vector<double> Aex(size_t(m_eq), 0.0), z_net_g(size_t(m_g), 0.0), Gdx(size_t(m_g), 0.0);
  std::vector<DoubleDouble> dd_x(size_t(n), {0.0, 0.0}), dd_eq(size_t(m_eq), {0.0, 0.0}), dd_g(size_t(m_g), {0.0, 0.0});

  std::vector<double> rmu_bu(size_t(n), 0.0), rmu_bl(size_t(n), 0.0);
  std::vector<double> rmu_gu(size_t(m_g), 0.0), rmu_gl(size_t(m_g), 0.0);
  std::vector<double> w_gu(size_t(m_g), 0.0), w_gl(size_t(m_g), 0.0);
  // Precomputed per-iteration sqrt denominators for 1-sided/2-sided inequality RHS (eliminates repeated std::sqrt!)
  std::vector<double> denom_g_c(size_t(m_g), 1.0), fac_g_two(size_t(m_g), 1.0);
  std::vector<double> den_bu(size_t(n), 1.0), den_bl(size_t(n), 1.0);  // s + delta z of the box bounds
  const std::vector<double> zeros(size_t(std::max(n, m_g)), 0.0);

  std::vector<double> best_x(size_t(n_orig), 0.0), best_y(size_t(m_orig), 0.0);
  std::vector<double> best_xs, best_nus, best_zgus, best_zgls, best_sgus, best_sgls, best_zbus, best_zbls, best_sbus, best_sbls;
  double best_score = std::numeric_limits<double>::infinity();
  detail::UnscaledMetrics best_met;


  auto compute_step_lengths = [&](const Step& st, double& o_ap, double& o_ad) {
    o_ap = 1.0; o_ad = 1.0;
    const auto limit = [](double& a, const std::vector<double>& v, const std::vector<double>& dv) {
      a = std::min(a, detail::max_step(v, dv));
    };
    if (n_gu > 0) { limit(o_ap, sgus, st.dsgu); limit(o_ad, zgus, st.dzgu); }
    if (n_gl > 0) { limit(o_ap, sgls, st.dsgl); limit(o_ad, zgls, st.dzgl); }
    if (n_bu > 0) { limit(o_ap, sbus, st.dsbu); limit(o_ad, zbus, st.dzbu); }
    if (n_bl > 0) { limit(o_ap, sbls, st.dsbl); limit(o_ad, zbls, st.dzbl); }
  };

  auto solve_prox_dir = [&](double res_w,
                            const std::vector<double>& c_bu, const std::vector<double>& c_bl,
                            const std::vector<double>& c_gu, const std::vector<double>& c_gl,
                            bool use_dd, int ir_steps,
                            Step& out, double& o_ap, double& o_ad,
                            double* out_rel_res = nullptr,
                            bool force_tight_dd = false,
                            double fp64_tol_override = 0.0) -> bool {
    const double dlt = cur_delta;
    const bool has_res = (res_w != 0.0);
    const double* const r_bu = has_res ? rbu.data() : zeros.data();
    const double* const r_bl = has_res ? rbl.data() : zeros.data();
    const double* const r_gu = has_res ? rgu.data() : zeros.data();
    const double* const r_gl = has_res ? rgl.data() : zeros.data();
    if (has_res) std::copy(rx.begin(), rx.end(), rhs.begin());
    else std::fill(rhs.begin(), rhs.begin() + n, 0.0);
    if (n_bu > 0) detail::add_bound_rhs<true>(size_t(n), zbus.data(), r_bu, c_bu.data(), den_bu.data(), rhs.data());
    if (n_bl > 0) detail::add_bound_rhs<false>(size_t(n), zbls.data(), r_bl, c_bl.data(), den_bl.data(), rhs.data());
    if (has_res) {
      for (idx i = 0; i < m_eq; ++i) rhs[size_t(n + i)] = re[size_t(i)];
    } else {
      for (idx i = 0; i < m_eq; ++i) rhs[size_t(n + i)] = 0.0;
    }
    for (idx i = 0; i < m_g; ++i) {
      const bool hu = (has_gu[size_t(i)] != 0);
      const bool hl = (has_gl[size_t(i)] != 0);
      if (hu && !hl) {
        const double rgu_i = r_gu[i];
        rhs[size_t(n + m_eq + i)] = gamma_g[size_t(i)] * rgu_i - c_gu[size_t(i)] / denom_g_c[size_t(i)];
      } else if (!hu && hl) {
        const double rgl_i = r_gl[i];
        rhs[size_t(n + m_eq + i)] = -gamma_g[size_t(i)] * rgl_i + c_gl[size_t(i)] / denom_g_c[size_t(i)];
      } else {
        double bz = 0.0;
        if (hu) {
          const double rgu_i = r_gu[i];
          bz += (c_gu[size_t(i)] - zgus[size_t(i)] * rgu_i) / (sgus[size_t(i)] + dlt * zgus[size_t(i)]);
        }
        if (hl) {
          const double rgl_i = r_gl[i];
          bz -= (c_gl[size_t(i)] - zgls[size_t(i)] * rgl_i) / (sgls[size_t(i)] + dlt * zgls[size_t(i)]);
        }
        rhs[size_t(n + m_eq + i)] = -fac_g_two[size_t(i)] * bz;
      }
    }

    if (!solve_kkt_prox(rhs, sol, use_dd, ir_steps, out_rel_res, force_tight_dd, fp64_tol_override)) return false;

    for (idx j = 0; j < n; ++j) out.dx[size_t(j)] = sol[size_t(j)];
    for (idx i = 0; i < m_eq; ++i) out.dnu[size_t(i)] = sol[size_t(n + i)];

    if (m_g > 0) {
      std::fill(Gdx.begin(), Gdx.end(), 0.0);
      gaxpy(Gs, out.dx.data(), Gdx.data());
      for (idx i = 0; i < m_g; ++i) {
        const bool hu = (has_gu[size_t(i)] != 0);
        const bool hl = (has_gl[size_t(i)] != 0);
        const double dz_net = gamma_g[size_t(i)] * sol[size_t(n + m_eq + i)];
        if (hu && !hl) {
          out.dzgu[size_t(i)] = dz_net;
        } else if (!hu && hl) {
          out.dzgl[size_t(i)] = -dz_net;
        } else {
          double dzu = 0.0, dzl = 0.0;
          if (w_gu[size_t(i)] >= w_gl[size_t(i)]) {
            dzl = (zgls[size_t(i)] * (-Gdx[size_t(i)] - r_gl[i]) + c_gl[size_t(i)]) / (sgls[size_t(i)] + dlt * zgls[size_t(i)]);
            dzu = dz_net + dzl;
          } else {
            dzu = (zgus[size_t(i)] * (Gdx[size_t(i)] - r_gu[i]) + c_gu[size_t(i)]) / (sgus[size_t(i)] + dlt * zgus[size_t(i)]);
            dzl = dzu - dz_net;
          }
          out.dzgu[size_t(i)] = dzu;
          out.dzgl[size_t(i)] = dzl;
        }
      }
      if (n_gu > 0)
        detail::slack_steps<true>(size_t(m_g), sgus.data(), zgus.data(), r_gu, c_gu.data(), dlt, Gdx.data(), out.dzgu.data(), out.dsgu.data());
      if (n_gl > 0)
        detail::slack_steps<false>(size_t(m_g), sgls.data(), zgls.data(), r_gl, c_gl.data(), dlt, Gdx.data(), out.dzgl.data(), out.dsgl.data());
    }

    if (n_bu > 0) {
      detail::multiplier_steps<true>(size_t(n), zbus.data(), r_bu, c_bu.data(), den_bu.data(), out.dx.data(), out.dzbu.data());
      detail::slack_steps<true>(size_t(n), sbus.data(), zbus.data(), r_bu, c_bu.data(), dlt, out.dx.data(), out.dzbu.data(), out.dsbu.data());
    }
    if (n_bl > 0) {
      detail::multiplier_steps<false>(size_t(n), zbls.data(), r_bl, c_bl.data(), den_bl.data(), out.dx.data(), out.dzbl.data());
      detail::slack_steps<false>(size_t(n), sbls.data(), zbls.data(), r_bl, c_bl.data(), dlt, out.dx.data(), out.dzbl.data(), out.dsbl.data());
    }

    compute_step_lengths(out, o_ap, o_ad);
    return true;
  };

  auto check_farkas_cert = [&](const std::vector<double>& x_c, const std::vector<double>& y_c,
                               const detail::UnscaledMetrics& met) -> PipmStatus {
    if (detail::vec_inf_norm(y_c) > 1e8 && met.primal_res > 1e-3 && verify_primal_infeas_vec(y_c))
      return PipmStatus::PrimalInfeasible;
    if (detail::vec_inf_norm(x_c) > 1e8 && met.dual_res > 1e-3 && verify_dual_infeas_vec(x_c))
      return PipmStatus::DualInfeasible;
    return PipmStatus::MaxIters;
  };

  // Main Proximal Interior-Point Loop
  const double min_tol = std::min({s.tol_primal, s.tol_dual, s.tol_gap});
  const double eff_tol = std::max({s.tol_primal, s.tol_dual, s.tol_gap, s.tol_rel > 0.0 ? 1e-6 : 0.0});
  rho = 1e-6;
  delta = 1e-4;
  double rho_floor = 1e-10;
  double delta_floor = 1e-10;
  int pr_no_imp = 0, dr_no_imp = 0, best_no_imp = 0;
  double prev_pr_s = std::numeric_limits<double>::infinity();
  double prev_dr_s = std::numeric_limits<double>::infinity();
  double prev_mu = std::numeric_limits<double>::infinity();
  int stall_count = 0;
  bool finetune_mode = false;
  bool ultra_finetune = false;
  const bool large_problem = (N_kkt > 20000);
  double last_corr_rel = 1.0;
  double max_D_scale = 1.0, max_E_scale = 1.0;
  for (double dv : D) if (dv > max_D_scale) max_D_scale = dv;
  for (double ev : Ee) if (ev > max_E_scale) max_E_scale = ev;
  for (double ev : Eg) if (ev > max_E_scale) max_E_scale = ev;

  for (int it = 0; it <= s.max_iter; ++it) {
    if (it > 0 && s.time_limit_s > 0.0) {
      const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      if (el >= s.time_limit_s) break;
    }

    // Compute mu first so we know whether to use Double-Double SpMV for residuals!
    double mu_acc = 0.0;
    for (idx i = 0; i < m_g; ++i) {
      if (has_gu[size_t(i)]) mu_acc += sgus[size_t(i)] * zgus[size_t(i)];
      if (has_gl[size_t(i)]) mu_acc += sgls[size_t(i)] * zgls[size_t(i)];
    }
    for (idx j = 0; j < n; ++j) {
      if (has_ub[size_t(j)]) mu_acc += sbus[size_t(j)] * zbus[size_t(j)];
      if (has_lb[size_t(j)]) mu_acc += sbls[size_t(j)] * zbls[size_t(j)];
    }
    const double mu = mu_acc / double(m_ineq_total);
    if (!std::isfinite(mu)) {
      res.status = PipmStatus::NumericalFailure;
      res.numerical_failure = true;
      break;
    }

    const bool use_dd_res = robust ? (finetune_mode || mu < 1e-6) : (min_tol < 1e-4) &&
        (ultra_finetune ||
         (finetune_mode && (pr_no_imp >= 2 || dr_no_imp >= 2)) ||
         (min_tol < 1e-7 && mu < 1e-9));

    if (m_g > 0) {
      for (idx i = 0; i < m_g; ++i) {
        double zn = 0.0;
        if (has_gu[size_t(i)]) zn += zgus[size_t(i)];
        if (has_gl[size_t(i)]) zn -= zgls[size_t(i)];
        z_net_g[size_t(i)] = zn;
      }
    }

    double dr_s = 0.0, pr_s = 0.0;
    if (use_dd_res) {
      // Double-Double scaled residuals: completely eliminates 2^-27 cancellation floors (BOYD1, HUESTIS)!
      detail::symv_upper_dd(Ps, xs.data(), dd_x);
      if (m_eq > 0) detail::gatxpy_dd(Aes, nus.data(), dd_x);
      if (m_g > 0) detail::gatxpy_dd(Gs, z_net_g.data(), dd_x);
      for (idx j = 0; j < n; ++j) {
        DoubleDouble acc = dd_add_d(dd_x[size_t(j)], qs[size_t(j)]);
        if (has_ub[size_t(j)]) acc = dd_add_d(acc, zbus[size_t(j)]);
        if (has_lb[size_t(j)]) acc = dd_add_d(acc, -zbls[size_t(j)]);
        rx[size_t(j)] = -(acc.hi + acc.lo);
        dr_s = std::max(dr_s, std::fabs(rx[size_t(j)]));
      }
      if (m_eq > 0) {
        for (idx i = 0; i < m_eq; ++i) dd_eq[size_t(i)] = {0.0, 0.0};
        detail::gaxpy_dd(Aes, xs.data(), dd_eq);
        for (idx i = 0; i < m_eq; ++i) {
          const DoubleDouble diff = dd_add({bes[size_t(i)], 0.0}, {-dd_eq[size_t(i)].hi, -dd_eq[size_t(i)].lo});
          re[size_t(i)] = diff.hi + diff.lo;
          pr_s = std::max(pr_s, std::fabs(re[size_t(i)]));
        }
      }
      if (m_g > 0) {
        for (idx i = 0; i < m_g; ++i) dd_g[size_t(i)] = {0.0, 0.0};
        detail::gaxpy_dd(Gs, xs.data(), dd_g);
        for (idx i = 0; i < m_g; ++i) {
          if (has_gu[size_t(i)]) {
            DoubleDouble diff = dd_add({hus[size_t(i)], 0.0}, {-dd_g[size_t(i)].hi, -dd_g[size_t(i)].lo});
            diff = dd_add_d(diff, -sgus[size_t(i)]);
            rgu[size_t(i)] = diff.hi + diff.lo;
            pr_s = std::max(pr_s, std::fabs(rgu[size_t(i)]));
          }
          if (has_gl[size_t(i)]) {
            DoubleDouble diff = dd_add_d(dd_g[size_t(i)], -hls[size_t(i)]);
            diff = dd_add_d(diff, -sgls[size_t(i)]);
            rgl[size_t(i)] = diff.hi + diff.lo;
            pr_s = std::max(pr_s, std::fabs(rgl[size_t(i)]));
          }
        }
      }
    } else {
      std::fill(Pxs.begin(), Pxs.end(), 0.0);
      symv_upper(Ps, xs.data(), Pxs.data());
      std::fill(Aetnu.begin(), Aetnu.end(), 0.0);
      if (m_eq > 0) gatxpy(Aes, nus.data(), Aetnu.data());
      std::fill(Gtz.begin(), Gtz.end(), 0.0);
      if (m_g > 0) gatxpy(Gs, z_net_g.data(), Gtz.data());

      for (idx j = 0; j < n; ++j) {
        double rj = -(Pxs[size_t(j)] + qs[size_t(j)] + Aetnu[size_t(j)] + Gtz[size_t(j)]);
        if (has_ub[size_t(j)]) rj -= zbus[size_t(j)];
        if (has_lb[size_t(j)]) rj += zbls[size_t(j)];
        rx[size_t(j)] = rj;
      }
      dr_s = detail::vec_inf_norm(rx);
      if (m_eq > 0) {
        std::fill(Aex.begin(), Aex.end(), 0.0);
        gaxpy(Aes, xs.data(), Aex.data());
        for (idx i = 0; i < m_eq; ++i) re[size_t(i)] = bes[size_t(i)] - Aex[size_t(i)];
        pr_s = detail::vec_inf_norm(re);
      }
      if (m_g > 0) {
        std::fill(Gx.begin(), Gx.end(), 0.0);
        gaxpy(Gs, xs.data(), Gx.data());
        for (idx i = 0; i < m_g; ++i) {
          if (has_gu[size_t(i)]) {
            rgu[size_t(i)] = hus[size_t(i)] - Gx[size_t(i)] - sgus[size_t(i)];
            pr_s = std::max(pr_s, std::fabs(rgu[size_t(i)]));
          }
          if (has_gl[size_t(i)]) {
            rgl[size_t(i)] = Gx[size_t(i)] - hls[size_t(i)] - sgls[size_t(i)];
            pr_s = std::max(pr_s, std::fabs(rgl[size_t(i)]));
          }
        }
      }
    }
    for (idx j = 0; j < n; ++j) {
      if (has_ub[size_t(j)]) rbu[size_t(j)] = ubs[size_t(j)] - xs[size_t(j)] - sbus[size_t(j)];
      if (has_lb[size_t(j)]) rbl[size_t(j)] = xs[size_t(j)] - lbs[size_t(j)] - sbls[size_t(j)];
    }
    pr_s = std::max({pr_s, detail::vec_inf_norm(rbu), detail::vec_inf_norm(rbl)});
    if (!std::isfinite(pr_s) || !std::isfinite(dr_s)) {
      res.status = PipmStatus::NumericalFailure;
      res.numerical_failure = true;
      break;
    }

    const double lb_pr = pr_s / max_E_scale;
    const double lb_dr = dr_s / std::max(1e-30, c_scale * max_D_scale);
    const double est_gap = (mu * double(m_ineq_total)) / std::max(1e-30, c_scale);
    const double tol_cap = std::max(eff_tol, 1e-12);
    const bool near_tol = robust
        ? ((std::max(lb_pr, lb_dr) < 100.0 * eff_tol && est_gap < 1000.0 * eff_tol) ||
           (std::max({pr_s, dr_s, mu}) < std::max(1e-3, 100.0 * eff_tol)))
        :
        (std::max(lb_pr, lb_dr) < 25.0 * tol_cap && est_gap < 50.0 * tol_cap) ||
        (std::max(pr_s, dr_s) < 10.0 * tol_cap && mu < 50.0 * tol_cap);
    const bool do_unscaled = robust
        ? ((it == 0 && std::max({pr_s, dr_s, mu}) < 1.0) || (it == s.max_iter) || near_tol || finetune_mode || (it % 8 == 0))
        : (it == 0 && std::max({pr_s, dr_s, mu}) < 1e-2) ||
                             (it == s.max_iter) || near_tol ||
                             (ultra_finetune && (it % 2 == 0)) ||
                             (it > 0 && (it % 8 == 0));
    if (do_unscaled) {
      unscale_solution(xs, nus, zgus, zgls, zbus, zbls, res.x, res.y);
      // FP64-first unscaled check; escalate to 106-bit Dekker ONLY when stagnating in DD mode
      // or to fail-closed certify convergence when scale/tolerance warrants 106-bit verification.
      const bool base_hp = robust
          ? (finetune_mode || (s.tol_rel == 0.0 && (mu < 1e-6 || near_tol)) || (min_tol < 1e-7 && mu < 1e-5))
          : use_dd_res;
      auto met = detail::eval_unscaled_metrics_buf(P_upper, q, A, l, u, res.x, res.y, s.inf_bound, u_scratch, base_hp);
      if (!met.finite) {
        res.status = PipmStatus::NumericalFailure;
        res.numerical_failure = true;
        break;
      }

      if (!robust && check_tol(met) && !base_hp) {
        const double sp_est = (met.rel_primal > 1e-30) ? (met.primal_res / met.rel_primal) : 1.0;
        const double sd_est = (met.rel_dual > 1e-30) ? (met.dual_res / met.rel_dual) : 1.0;
        const double sc_est = std::max({sp_est, sd_est, std::fabs(met.obj), 1.0});
        const bool need_cert_dd = (min_tol < 1e-6) || (1e-10 * sc_est >= 0.01 * min_tol);
        if (need_cert_dd) {
          met = detail::eval_unscaled_metrics_buf(P_upper, q, A, l, u, res.x, res.y, s.inf_bound, u_scratch, true);
          if (!met.finite) {
            res.status = PipmStatus::NumericalFailure;
            res.numerical_failure = true;
            break;
          }
        }
      }

      const double sc_now = std::max({met.primal_res, met.dual_res, met.dual_sign_viol, met.duality_gap});
      if (sc_now < 0.98 * best_score) {
        best_no_imp = 0;
      } else if (mu < 1e-12 && best_score < 1e-1) {
        ++best_no_imp;
      }
      if (sc_now < best_score) {
        best_score = sc_now;
        best_x = res.x;
        best_y = res.y;
        best_met = met;
        if (s.polish && sc_now < 1e-1) {
          best_xs = xs; best_nus = nus;
          best_zgus = zgus; best_zgls = zgls; best_sgus = sgus; best_sgls = sgls;
          best_zbus = zbus; best_zbls = zbls; best_sbus = sbus; best_sbls = sbls;
        }
      }

      res.iters = it; res.mu = mu;
      res.primal_res = met.primal_res; res.dual_res = met.dual_res;
      res.duality_gap = met.duality_gap; res.rel_primal_res = met.rel_primal;
      res.rel_dual_res = met.rel_dual; res.obj = met.obj;

      if (check_tol(met)) {
        res.status = PipmStatus::Solved;
        res.converged = true;
        return res;
      }

      // Early stagnation exit to Polish: once ultra_finetune (rho/delta=1e-15) is active,
      // complementarity is ~0 (mu < 1e-12), and unscaled best_score has plateaued, go straight to Polish!
      if (ultra_finetune && mu < 1e-12 && best_score < 1e-1 &&
          best_no_imp >= (large_problem ? 10 : 18)) {
        break;
      }

      if (it >= 6) {
        const PipmStatus fk = check_farkas_cert(res.x, res.y, met);
        if (fk == PipmStatus::PrimalInfeasible || fk == PipmStatus::DualInfeasible) {
          res.status = fk;
          return res;
        }
      }
    }

    if (it == s.max_iter) break;

    // Three-stage proximal regularization update with its own thresholds; shrinking rho/delta with mu and
    // fine-tuning on stalls follows the published IP-PMM and PIQP methods (NEVER drops rho/delta prematurely while pr_s >> 1!)
    if (it > 0) {
      if (pr_s >= 0.95 * prev_pr_s) ++pr_no_imp; else pr_no_imp = 0;
      if (dr_s >= 0.95 * prev_dr_s) ++dr_no_imp; else dr_no_imp = 0;
      if (!finetune_mode && (((pr_no_imp >= 6 || dr_no_imp >= 6) && std::max(pr_s, dr_s) < 1e-2) ||
                             (mu < 1e-7 && std::max(pr_s, dr_s) < 1e-1))) {
        finetune_mode = true;
        rho_floor = 1e-13;
        delta_floor = 1e-13;
      }
      if (finetune_mode && !ultra_finetune &&
          mu < 1e-10 && std::max(pr_s, dr_s) < 1e-5 && (pr_no_imp >= 5 || dr_no_imp >= 5)) {
        ultra_finetune = true;
        rho_floor = 1e-15;
        delta_floor = 1e-15;
        best_no_imp = 0;
      }
      const double mu_ratio = (prev_mu > 1e-300) ? std::clamp(mu / prev_mu, 0.05, 1.0) : 1.0;
      if (dr_s < 0.95 * prev_dr_s || (mu < 0.5 * prev_mu && dr_s < 1e2)) {
        rho = std::max(rho_floor, rho * std::min(0.8, mu_ratio));
      } else if (finetune_mode && std::max(pr_s, dr_s) < 1e-2) {
        rho = std::max(rho_floor, rho * 0.5);
      }
      if (pr_s < 0.95 * prev_pr_s || (mu < 0.5 * prev_mu && pr_s < 1e2)) {
        delta = std::max(delta_floor, delta * std::min(0.8, mu_ratio));
      } else if (finetune_mode && std::max(pr_s, dr_s) < 1e-2) {
        delta = std::max(delta_floor, delta * 0.5);
      }
    }
    prev_pr_s = pr_s;
    prev_dr_s = dr_s;

    auto build_barriers_and_factor = [&](double r_try, double d_try) -> bool {
      // Without a bound s = 1 and z = 0, which adds +0.0 to a sum that is never negative.
      for (idx j = 0; j < n; ++j) den_bu[size_t(j)] = sbus[size_t(j)] + d_try * zbus[size_t(j)];
      for (idx j = 0; j < n; ++j) den_bl[size_t(j)] = sbls[size_t(j)] + d_try * zbls[size_t(j)];
      for (idx j = 0; j < n; ++j)
        W_box[size_t(j)] = zbus[size_t(j)] / den_bu[size_t(j)] + zbls[size_t(j)] / den_bl[size_t(j)];
      for (idx i = 0; i < m_g; ++i) {
        const bool hu = (has_gu[size_t(i)] != 0);
        const bool hl = (has_gl[size_t(i)] != 0);
        const double wu = hu ? (zgus[size_t(i)] / (sgus[size_t(i)] + d_try * zgus[size_t(i)])) : 0.0;
        const double wl = hl ? (zgls[size_t(i)] / (sgls[size_t(i)] + d_try * zgls[size_t(i)])) : 0.0;
        w_gu[size_t(i)] = wu;
        w_gl[size_t(i)] = wl;
        const double wg = std::max(wu + wl, 1e-300);
        W_g[size_t(i)] = wg;
        if (wg >= 1.0) {
          gamma_g[size_t(i)] = 1.0;
          D_g[size_t(i)] = 1.0 / wg;
          if (hu && !hl) denom_g_c[size_t(i)] = std::max(zgus[size_t(i)], 1e-300);
          else if (!hu && hl) denom_g_c[size_t(i)] = std::max(zgls[size_t(i)], 1e-300);
          else fac_g_two[size_t(i)] = D_g[size_t(i)];
        } else {
          const double g = std::sqrt(wg);
          gamma_g[size_t(i)] = g;
          D_g[size_t(i)] = 1.0;
          if (hu && !hl) {
            denom_g_c[size_t(i)] = std::max(std::sqrt(zgus[size_t(i)] * (sgus[size_t(i)] + d_try * zgus[size_t(i)])), 1e-300);
          } else if (!hu && hl) {
            denom_g_c[size_t(i)] = std::max(std::sqrt(zgls[size_t(i)] * (sgls[size_t(i)] + d_try * zgls[size_t(i)])), 1e-300);
          } else {
            fac_g_two[size_t(i)] = 1.0 / std::max(g, 1e-300);
          }
        }
      }
      // Regime-matched static-pivoting floor:
      // - Normal / finetune (rho,delta >= 1e-13): piv_eps=1e-14, piv_delta>=1e-12 catches rank-deficient noise cleanly.
      // - Ultra-finetune (rho,delta -> 1e-15): piv_eps=1e-15, piv_delta>=1e-14 avoids sub-eps_mach 1e-16 blowups
      //   while preserving full 1e-15 proximal precision on extreme-scale QPs.
      const double piv_eps = ultra_finetune ? 1e-15 : 1e-14;
      const double piv_delta = std::max(ultra_finetune ? 1e-14 : 1e-12,
                                        std::min(1e-10, 0.1 * std::min(r_try, d_try)));
      return factor_kkt_prox(r_try, d_try, piv_eps, piv_delta);
    };

    bool fac_ok = build_barriers_and_factor(rho, delta);
    if (!fac_ok) {
      for (int bump = 0; bump < 5 && !fac_ok; ++bump) {
        rho = std::min(rho * 100.0, 1e-2);
        delta = std::min(delta * 100.0, 1e-2);
        fac_ok = build_barriers_and_factor(rho, delta);
      }
      if (!fac_ok) {
        if (!(best_score < 1e-3)) { res.status = PipmStatus::NumericalFailure; res.numerical_failure = true; }
        break;
      }
    }

    // Tolerance-aware & condition-driven adaptive IR + lazy residual check:
    // Avoids wasted 106-bit Dekker IR at low/mid tolerances and eliminates redundant 0-IR KKT SpMVs
    // when unregularized LDL' already achieves < 1e-10 relative residual.
    const double min_piv = ldl.min_raw_pivot();
    const bool use_dd_ir = robust ? (finetune_mode || (ldl.regularized() > 0) || (mu < 1e-6)) : (min_tol >= 1e-4)
        ? (ultra_finetune || (finetune_mode && (pr_no_imp >= 2 || dr_no_imp >= 2)))
        : ((min_tol >= 1e-7)
               ? (ultra_finetune || (finetune_mode && (pr_no_imp >= 2 || dr_no_imp >= 2)) ||
                  (ldl.regularized() > 0 && mu < 1e-6))
               : (ultra_finetune || finetune_mode || (mu < 1e-7) ||
                  (ldl.regularized() > 0 && mu < 1e-4)));
    const double corr_fp64_tol = (min_tol >= 1e-4)
        ? ((mu > 1e-3) ? 1e-6 : 1e-8)
        : ((min_tol >= 1e-7)
               ? ((mu > 1e-2) ? 1e-7 : ((mu > 1e-5) ? 1e-9 : 1e-11))
               : ((mu > 1e-2) ? 1e-8 : ((mu > 1e-5) ? 1e-10 : ((N_kkt > 20000) ? 1e-11 : 1e-12))));
    const double pred_fp64_tol = (min_tol >= 1e-4)
        ? 1e-5
        : ((min_tol >= 1e-7)
               ? ((mu > 1e-3) ? 1e-6 : 1e-8)
               : ((mu > 1e-2) ? 1e-6 : ((mu > 1e-5) ? 1e-8 : 1e-10)));

    const bool well_cond = (ldl.regularized() == 0) &&
                           ((mu > 1e-4 && min_piv > 1e-7 && cur_max_diag <= 1e9 * std::min(1.0, min_piv)) ||
                            (min_piv > 1e-5 && cur_max_diag <= 1e7 * std::min(1.0, min_piv)));
    const bool clean_unreg = (ldl.regularized() == 0) && !finetune_mode && !ultra_finetune &&
                             (pr_no_imp == 0 && dr_no_imp == 0) && (min_piv > 1e-11);

    int pred_ir_steps = 0;
    if (well_cond || (clean_unreg && last_corr_rel < 1e-9)) {
      pred_ir_steps = 0;
    } else if (ldl.regularized() > 0) {
      pred_ir_steps = (min_tol >= 1e-4) ? 2 : (use_dd_ir ? std::min(s.kkt_refine_steps, 4) : 2);
    } else {
      pred_ir_steps = use_dd_ir ? std::min(s.kkt_refine_steps, 4) : 1;
    }

    int corr_ir_steps = 0;
    if (well_cond) {
      corr_ir_steps = 0;
    } else if (clean_unreg && last_corr_rel < 1e-10 && !near_tol &&
               (mu > std::max(1e-6, 10.0 * min_tol)) && (it % 3 != 1)) {
      corr_ir_steps = 0;
    } else if (use_dd_ir) {
      corr_ir_steps = s.kkt_refine_steps;
    } else if (ldl.regularized() > 0) {
      corr_ir_steps = (min_tol >= 1e-4) ? 3 : 4;
    } else {
      corr_ir_steps = (mu > 1e-4 || large_problem) ? 1 : 2;
    }
    if (robust) {
      pred_ir_steps = corr_ir_steps =
          use_dd_ir ? s.kkt_refine_steps : ((!well_cond) ? ((mu > 1e-4 || large_problem) ? 1 : 2) : 0);
    }

    // --- Step 6A: Affine-Scaling Predictor ---
    for (idx j = 0; j < n; ++j) {
      if (has_ub[size_t(j)]) rmu_bu[size_t(j)] = -sbus[size_t(j)] * zbus[size_t(j)];
      if (has_lb[size_t(j)]) rmu_bl[size_t(j)] = -sbls[size_t(j)] * zbls[size_t(j)];
    }
    for (idx i = 0; i < m_g; ++i) {
      if (has_gu[size_t(i)]) rmu_gu[size_t(i)] = -sgus[size_t(i)] * zgus[size_t(i)];
      if (has_gl[size_t(i)]) rmu_gl[size_t(i)] = -sgls[size_t(i)] * zgls[size_t(i)];
    }

    double ap_aff = 1.0, ad_aff = 1.0, pred_rel = 0.0;
    bool pred_ok = solve_prox_dir(1.0, rmu_bu, rmu_bl, rmu_gu, rmu_gl, use_dd_ir, pred_ir_steps, aff, ap_aff, ad_aff, &pred_rel, ultra_finetune, pred_fp64_tol);
    // Safety net: if an unchecked raw predictor produced a tiny step, re-solve with IR before fallback.
    if (!robust && pred_ok && pred_ir_steps == 0 && std::min(ap_aff, ad_aff) < 1e-3 && it > 0) {
      double ap_chk = 1.0, ad_chk = 1.0, rel_chk = 0.0;
      if (solve_prox_dir(1.0, rmu_bu, rmu_bl, rmu_gu, rmu_gl, true, std::min(s.kkt_refine_steps, 4), fb, ap_chk, ad_chk, &rel_chk, false, pred_fp64_tol)) {
        if (std::min({1.0, ap_chk, ad_chk}) > std::min({1.0, ap_aff, ad_aff})) {
          std::swap(aff, fb);
          ap_aff = ap_chk; ad_aff = ad_chk; pred_rel = rel_chk;
        }
        last_corr_rel = std::max(last_corr_rel, rel_chk);
      }
    }
    // Conservative transient retry ONLY on hard solve failure or complete step collapse with regularized pivots
    // (never permanently inflates rho/delta on rank-deficient problems like QBRANDY/QE226/QFORPLAN!).
    if (!pred_ok || (ldl.regularized() > 0 && std::min(ap_aff, ad_aff) < 1e-7)) {
      for (double reg_fb : {1e-9, 1e-7, 1e-5}) {
        const double nr = std::max(rho, reg_fb);
        const double nd = std::max(delta, reg_fb);
        if (build_barriers_and_factor(nr, nd)) {
          double ap_t = 1.0, ad_t = 1.0, rel_t = 0.0;
          if (solve_prox_dir(1.0, rmu_bu, rmu_bl, rmu_gu, rmu_gl, true, s.kkt_refine_steps, fb, ap_t, ad_t, &rel_t, true)) {
            if (!pred_ok || std::min({1.0, ap_t, ad_t}) > 10.0 * std::min({1.0, ap_aff, ad_aff})) {
              std::swap(aff, fb);
              ap_aff = ap_t; ad_aff = ad_t; pred_rel = rel_t;
              pred_ok = true;
              break;
            }
          }
        }
      }
    }
    if (!pred_ok) {
      if (!(best_score < 1e-3)) { res.status = PipmStatus::NumericalFailure; res.numerical_failure = true; }
      break;
    }

    const double ap_aff_c = std::min(1.0, ap_aff);
    const double ad_aff_c = std::min(1.0, ad_aff);
    double mu_aff_acc = 0.0;
    for (idx i = 0; i < m_g; ++i) {
      if (has_gu[size_t(i)])
        mu_aff_acc += (sgus[size_t(i)] + ap_aff_c * aff.dsgu[size_t(i)]) * (zgus[size_t(i)] + ad_aff_c * aff.dzgu[size_t(i)]);
      if (has_gl[size_t(i)])
        mu_aff_acc += (sgls[size_t(i)] + ap_aff_c * aff.dsgl[size_t(i)]) * (zgls[size_t(i)] + ad_aff_c * aff.dzgl[size_t(i)]);
    }
    for (idx j = 0; j < n; ++j) {
      if (has_ub[size_t(j)])
        mu_aff_acc += (sbus[size_t(j)] + ap_aff_c * aff.dsbu[size_t(j)]) * (zbus[size_t(j)] + ad_aff_c * aff.dzbu[size_t(j)]);
      if (has_lb[size_t(j)])
        mu_aff_acc += (sbls[size_t(j)] + ap_aff_c * aff.dsbl[size_t(j)]) * (zbls[size_t(j)] + ad_aff_c * aff.dzbl[size_t(j)]);
    }
    const double mu_aff = std::max(0.0, mu_aff_acc / double(m_ineq_total));
    const double ratio = (mu > 1e-300) ? std::clamp(mu_aff / mu, 0.0, 1.0) : 0.0;
    const double sigma = std::clamp(ratio * ratio * ratio, 0.0, 0.999);
    const double sigma_mu = sigma * mu;

    // --- Step 6B: Safeguarded Mehrotra Corrector + Centering ---
    const double a_aff_min = std::min(ap_aff_c, ad_aff_c);
    const double meh_w = (a_aff_min < 1e-3) ? 0.0 : 1.0;
    const double dsz_cap = std::max(10.0 * mu, 1e-12);
    auto fill_corr_rhs = [&](double w_meh, double sig_mu) {
      const auto side = [&](const std::vector<double>& sv, const std::vector<double>& zv,
                            const std::vector<double>& dsv, const std::vector<double>& dzv, std::vector<double>& c) {
        detail::corrector_target(c.size(), sv.data(), zv.data(), dsv.data(), dzv.data(), w_meh, dsz_cap,
                                 sig_mu, c.data());
      };
      if (n_bu > 0) side(sbus, zbus, aff.dsbu, aff.dzbu, rmu_bu);
      if (n_bl > 0) side(sbls, zbls, aff.dsbl, aff.dzbl, rmu_bl);
      if (n_gu > 0) side(sgus, zgus, aff.dsgu, aff.dzgu, rmu_gu);
      if (n_gl > 0) side(sgls, zgls, aff.dsgl, aff.dzgl, rmu_gl);
    };

    fill_corr_rhs(meh_w, sigma_mu);
    double ap = 1.0, ad = 1.0, corr_rel = 0.0;
    bool corr_ok = solve_prox_dir(1.0, rmu_bu, rmu_bl, rmu_gu, rmu_gl, use_dd_ir, corr_ir_steps, step, ap, ad, &corr_rel, ultra_finetune, corr_fp64_tol);
    if (corr_ok && corr_ir_steps > 0) last_corr_rel = corr_rel;
    if (!corr_ok) {
      fill_corr_rhs(0.0, sigma_mu);
      corr_ok = solve_prox_dir(1.0, rmu_bu, rmu_bl, rmu_gu, rmu_gl, true, s.kkt_refine_steps, step, ap, ad, &corr_rel, true);
      if (corr_ok) last_corr_rel = corr_rel;
    }
    if (!corr_ok) { step = aff; ap = ap_aff; ad = ad_aff; }

    if (meh_w > 0.0 && std::min({1.0, ap, ad}) < 0.35 * a_aff_min && std::min({1.0, ap, ad}) < 0.5) {
      fill_corr_rhs(0.0, sigma_mu);
      double ap_fb = 1.0, ad_fb = 1.0;
      if (solve_prox_dir(1.0, rmu_bu, rmu_bl, rmu_gu, rmu_gl, use_dd_ir, corr_ir_steps, fb, ap_fb, ad_fb, nullptr, ultra_finetune, corr_fp64_tol)) {
        if (std::min({1.0, ap_fb, ad_fb}) > std::min({1.0, ap, ad})) {
          std::swap(step, fb); ap = ap_fb; ad = ad_fb;
        }
      }
    }
    if (std::min({1.0, ap, ad}) < 0.1 * a_aff_min && a_aff_min > 1e-4) {
      step = aff; ap = ap_aff; ad = ad_aff;
    }

    // --- Step 6C: Gondzio Multiple Centrality Corrections (MCC, zero IR — pure fast solve_raw!) ---
    if (s.max_mcc > 0 && std::min(ap, ad) < 0.9 && std::min(ap, ad) > 1e-6) {
      const double target = std::max(sigma_mu, 1e-16);
      for (int k_mcc = 0; k_mcc < s.max_mcc && std::min(ap, ad) < 0.95; ++k_mcc) {
        const double ap_t = std::min(1.0, ap + 0.15);
        const double ad_t = std::min(1.0, ad + 0.15);
        const auto side = [&](const std::vector<double>& sv, const std::vector<double>& dsv,
                              const std::vector<double>& zv, const std::vector<double>& dzv, std::vector<double>& c) {
          detail::centrality_target(c.size(), sv.data(), dsv.data(), zv.data(), dzv.data(), ap_t, ad_t, target,
                                    c.data());
        };
        if (n_bu > 0) side(sbus, step.dsbu, zbus, step.dzbu, rmu_bu);
        if (n_bl > 0) side(sbls, step.dsbl, zbls, step.dzbl, rmu_bl);
        if (n_gu > 0) side(sgus, step.dsgu, zgus, step.dzgu, rmu_gu);
        if (n_gl > 0) side(sgls, step.dsgl, zgls, step.dzgl, rmu_gl);
        double dummy_p = 0.0, dummy_d = 0.0;
        if (!solve_prox_dir(0.0, rmu_bu, rmu_bl, rmu_gu, rmu_gl, false, 0, mcc, dummy_p, dummy_d))
          break;

        // Entries without a bound are zero in both steps and stay zero.
        for (const auto part : {&Step::dx, &Step::dnu, &Step::dsbu, &Step::dzbu, &Step::dsbl, &Step::dzbl, &Step::dsgu,
                                &Step::dzgu, &Step::dsgl, &Step::dzgl})
          detail::sum_into(step.*part, mcc.*part, fb.*part);
        double ap_n = 1.0, ad_n = 1.0;
        compute_step_lengths(fb, ap_n, ad_n);
        if (std::min({1.0, ap_n, ad_n}) > std::min({1.0, ap, ad}) + 0.005) {
          std::swap(step, fb); ap = ap_n; ad = ad_n;
        } else {
          break;
        }
      }
    }

    const double tau = (mu > 1e-4) ? 0.99 : 0.995;
    double alpha_p = std::min(1.0, tau * ap);
    double alpha_d = std::min(1.0, tau * ad);
    // Gentle tail asymmetry clamp prevents (ap-ad)*P*dx oscillation once already near convergence
    if (finetune_mode && std::max(pr_s, dr_s) < 1e-6) {
      if (alpha_p > 10.0 * alpha_d && alpha_d > 1e-4) alpha_p = std::min(alpha_p, 10.0 * alpha_d);
      if (alpha_d > 10.0 * alpha_p && alpha_p > 1e-4) alpha_d = std::min(alpha_d, 10.0 * alpha_p);
    }
    constexpr double kPosFloor = 1e-150;

    for (idx j = 0; j < n; ++j) xs[size_t(j)] += alpha_p * step.dx[size_t(j)];
    for (idx i = 0; i < m_eq; ++i) nus[size_t(i)] += alpha_d * step.dnu[size_t(i)];
    const auto advance = [](double alpha, const std::vector<double>& dv, std::vector<double>& v) {
      detail::advance_positive(alpha, dv, kPosFloor, v);
    };
    if (n_gu > 0) { advance(alpha_p, step.dsgu, sgus); advance(alpha_d, step.dzgu, zgus); }
    if (n_gl > 0) { advance(alpha_p, step.dsgl, sgls); advance(alpha_d, step.dzgl, zgls); }
    if (n_bu > 0) { advance(alpha_p, step.dsbu, sbus); advance(alpha_d, step.dzbu, zbus); }
    if (n_bl > 0) { advance(alpha_p, step.dsbl, sbls); advance(alpha_d, step.dzbl, zbls); }

    if (std::max(alpha_p, alpha_d) < 1e-8 && mu >= 0.99 * prev_mu) {
      if (++stall_count >= 12) {
        unscale_solution(xs, nus, zgus, zgls, zbus, zbls, res.x, res.y);
        auto met_s = detail::eval_unscaled_metrics_buf(P_upper, q, A, l, u, res.x, res.y, s.inf_bound, u_scratch);
        if (met_s.finite) {
          const PipmStatus fk = check_farkas_cert(res.x, res.y, met_s);
          if (fk == PipmStatus::PrimalInfeasible || fk == PipmStatus::DualInfeasible) {
            res.status = fk; return res;
          }
          std::vector<double> dx_u, dy_u;
          unscale_solution(aff.dx, aff.dnu, aff.dzgu, aff.dzgl, aff.dzbu, aff.dzbl, dx_u, dy_u);
          if (met_s.primal_res > 1e-3 && verify_primal_infeas_vec(dy_u)) {
            res.status = PipmStatus::PrimalInfeasible; return res;
          }
          if (met_s.dual_res > 1e-3 && verify_dual_infeas_vec(dx_u)) {
            res.status = PipmStatus::DualInfeasible; return res;
          }
        }
        break;
      }
    } else {
      stall_count = 0;
    }
    prev_mu = mu;
  }

  if (!res.converged && !res.numerical_failure) {
    unscale_solution(xs, nus, zgus, zgls, zbus, zbls, res.x, res.y);
    auto met = detail::eval_unscaled_metrics_buf(P_upper, q, A, l, u, res.x, res.y, s.inf_bound, u_scratch, true);
    if (met.finite) {
      const double sc_now = std::max({met.primal_res, met.dual_res, met.dual_sign_viol, met.duality_gap});
      if (sc_now < best_score) {
        best_score = sc_now;
        best_x = res.x; best_y = res.y; best_met = met;
        if (s.polish && sc_now < 1e-1) {
          best_xs = xs; best_nus = nus;
          best_zgus = zgus; best_zgls = zgls; best_sgus = sgus; best_sgls = sgls;
          best_zbus = zbus; best_zbls = zbls; best_sbus = sbus; best_sbls = sbls;
        }
      }
      if (check_tol(met)) {
        res.primal_res = met.primal_res; res.dual_res = met.dual_res;
        res.duality_gap = met.duality_gap; res.rel_primal_res = met.rel_primal;
        res.rel_dual_res = met.rel_dual; res.obj = met.obj;
        res.status = PipmStatus::Solved; res.converged = true;
        return res;
      }
    }
  }

  // 7. Unscaled Double-Double Fixed-Box Active-Set Equality KKT Polish
  //    (Restarted Right-Preconditioned DD-GMRES + Active-Set Add/Drop refinement)
  // Eliminates active box bounds directly into fixed variables (exact 0.0 primal & stationarity error!),
  // solves the compact free-variable + active-equality KKT with Double-Double UNSCALED residual refinement
  // and Krylov GMRES (eliminating proximal regularization bias on rank-deficient / overdetermined faces),
  // and accepts ONLY if exact unscaled eval_unscaled_metrics strictly improves best_score.
  if (s.polish && !res.converged && !res.numerical_failure && best_score < 1e-1 && !best_xs.empty()) {
    const double el_now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    const bool have_time = (s.time_limit_s <= 0.0 || el_now < 0.95 * s.time_limit_s);
    if (have_time && n_orig <= 100000) {
      std::vector<int8_t> prev_box_act, prev_g_act;
      const int max_attempts = (n_orig > 5000) ? 2 : 4;
      static constexpr double kThetasLarge[] = {1e-2, 1e-5};
      static constexpr double kThetasSmall[] = {1e-2, 1e-4, 1e-6, 1e-8};
      const std::span<const double> thetas = (n_orig > 5000)
          ? std::span<const double>(kThetasLarge)
          : std::span<const double>(kThetasSmall);
      for (double theta : thetas) {
        if (s.time_limit_s > 0.0) {
          const double el_t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
          if (el_t >= 0.98 * s.time_limit_s) break;
        }
        // Active-set indicators in ORIGINAL coordinates:
        // box_act[j]: 0 = free, +1 = fixed at orig_ub_x[j], -1 = fixed at orig_lb_x[j], 2 = originally fixed
        std::vector<int8_t> box_act(size_t(n_orig), 0);
        for (idx j : fixed_vars) box_act[size_t(j)] = 2;
        for (idx rj = 0; rj < n; ++rj) {
          const idx oj = red_to_orig[size_t(rj)];
          const bool bu = has_ub[size_t(rj)] && (best_sbus[size_t(rj)] <= 1e-4) &&
                          (best_sbus[size_t(rj)] <= theta * best_zbus[size_t(rj)]) && (best_zbus[size_t(rj)] > 1e-16);
          const bool bl = has_lb[size_t(rj)] && (best_sbls[size_t(rj)] <= 1e-4) &&
                          (best_sbls[size_t(rj)] <= theta * best_zbls[size_t(rj)]) && (best_zbls[size_t(rj)] > 1e-16);
          if (bu && (!bl || best_zbus[size_t(rj)] >= best_zbls[size_t(rj)])) box_act[size_t(oj)] = 1;
          else if (bl) box_act[size_t(oj)] = -1;
        }
        // g_act[gi]: 0 = inactive, +1 = active upper (A_i x = u[orig]), -1 = active lower (A_i x = l[orig])
        std::vector<int8_t> g_act(size_t(m_g), 0);
        for (idx gi = 0; gi < m_g; ++gi) {
          const bool gu = has_gu[size_t(gi)] && (best_sgus[size_t(gi)] <= 1e-4) &&
                          (best_sgus[size_t(gi)] <= theta * best_zgus[size_t(gi)]) && (best_zgus[size_t(gi)] > 1e-16);
          const bool gl = has_gl[size_t(gi)] && (best_sgls[size_t(gi)] <= 1e-4) &&
                          (best_sgls[size_t(gi)] <= theta * best_zgls[size_t(gi)]) && (best_zgls[size_t(gi)] > 1e-16);
          if (gu && (!gl || best_zgus[size_t(gi)] >= best_zgls[size_t(gi)])) g_act[size_t(gi)] = 1;
          else if (gl) g_act[size_t(gi)] = -1;
        }
        // Skip duplicate active sets across theta values (eliminates redundant AMD/LDL/GMRES work!)
        if (box_act == prev_box_act && g_act == prev_g_act) continue;
        prev_box_act = box_act;
        prev_g_act = g_act;

        for (int attempt = 0; attempt < max_attempts; ++attempt) {
          std::vector<idx> free_vars;
          std::vector<idx> orig_to_free(size_t(n_orig), -1);
          std::vector<double> px(size_t(n_orig), 0.0);
          free_vars.reserve(size_t(n_orig));
          for (idx j = 0; j < n_orig; ++j) {
            if (box_act[size_t(j)] == 2) px[size_t(j)] = x_fixed[size_t(j)];
            else if (box_act[size_t(j)] == 1) px[size_t(j)] = orig_ub_x[size_t(j)];
            else if (box_act[size_t(j)] == -1) px[size_t(j)] = orig_lb_x[size_t(j)];
            else {
              orig_to_free[size_t(j)] = idx(free_vars.size());
              free_vars.push_back(j);
              px[size_t(j)] = best_x[size_t(j)];
            }
          }
          const idx nf = idx(free_vars.size());

          // Active original multi-nnz rows (equalities + active G rows)
          std::vector<idx> pol_rows;
          std::vector<int8_t> pol_row_kind;  // 0 = eq, +1 = G upper, -1 = G lower
          std::vector<idx> pol_row_gi;
          std::vector<double> pol_rhs_b;
          std::vector<idx> orig_to_pol(size_t(m_orig), -1);
          for (idx ei = 0; ei < m_eq; ++ei) {
            const idx oi = eq_orig_row[size_t(ei)];
            orig_to_pol[size_t(oi)] = idx(pol_rows.size());
            pol_rows.push_back(oi);
            pol_row_kind.push_back(0);
            pol_row_gi.push_back(-1);
            pol_rhs_b.push_back(0.5 * (l[size_t(oi)] + u[size_t(oi)]));
          }
          for (idx gi = 0; gi < m_g; ++gi) {
            if (g_act[size_t(gi)] == 0) continue;
            const idx oi = g_orig_row[size_t(gi)];
            orig_to_pol[size_t(oi)] = idx(pol_rows.size());
            pol_rows.push_back(oi);
            pol_row_kind.push_back(g_act[size_t(gi)]);
            pol_row_gi.push_back(gi);
            pol_rhs_b.push_back(g_act[size_t(gi)] > 0 ? u[size_t(oi)] : l[size_t(oi)]);
          }
          const idx mp = idx(pol_rows.size());
          const idx Np = nf + mp;
          if (Np == 0 || Np > 300000) break;

          // Build unscaled P_ff, A_pf and Double-Double fixed-variable RHS shifts
          std::vector<DoubleDouble> rhs_f_dd(size_t(nf), {0.0, 0.0});
          for (idx fj = 0; fj < nf; ++fj) rhs_f_dd[size_t(fj)] = {-q[size_t(free_vars[size_t(fj)])], 0.0};
          std::vector<DoubleDouble> rhs_p_dd(size_t(mp), {0.0, 0.0});
          for (idx pi = 0; pi < mp; ++pi) rhs_p_dd[size_t(pi)] = {pol_rhs_b[size_t(pi)], 0.0};

          std::vector<Triplet> pf_trips, ap_trips;
          for (idx j = 0; j < n_orig; ++j) {
            const idx fj = orig_to_free[size_t(j)];
            for (idx k = P_upper.p[size_t(j)]; k < P_upper.p[size_t(j) + 1]; ++k) {
              const idx i = P_upper.i[size_t(k)];
              const double v = P_upper.x[size_t(k)];
              if (v == 0.0) continue;
              const idx fi = orig_to_free[size_t(i)];
              if (fi >= 0 && fj >= 0) pf_trips.push_back({std::min(fi, fj), std::max(fi, fj), v});
              else if (fi >= 0 && fj < 0) dd_acc_prod(rhs_f_dd[size_t(fi)], -v, px[size_t(j)]);
              else if (fj >= 0 && fi < 0) dd_acc_prod(rhs_f_dd[size_t(fj)], -v, px[size_t(i)]);
            }
            for (idx k = A.p[size_t(j)]; k < A.p[size_t(j) + 1]; ++k) {
              const idx oi = A.i[size_t(k)];
              const idx pi = orig_to_pol[size_t(oi)];
              if (pi < 0) continue;
              const double v = A.x[size_t(k)];
              if (v == 0.0) continue;
              if (fj >= 0) ap_trips.push_back({pi, fj, v});
              else dd_acc_prod(rhs_p_dd[size_t(pi)], -v, px[size_t(j)]);
            }
          }
          Csc P_ff = from_triplets(nf, nf, std::move(pf_trips));
          Csc A_pf = from_triplets(mp, nf, std::move(ap_trips));

          // Light 5-iter Ruiz equilibration on (P_ff, A_pf) ONLY for factoring preconditioner
          std::vector<double> Df(size_t(nf), 1.0), Ep(size_t(mp), 1.0);
          Csc P_fs = P_ff, A_ps = A_pf;
          {
            std::vector<double> df_st(size_t(nf), 0.0), ep_st(size_t(mp), 0.0);
            for (int rit = 0; rit < 5; ++rit) {
              std::fill(df_st.begin(), df_st.end(), 0.0);
              std::fill(ep_st.begin(), ep_st.end(), 0.0);
              for (idx j = 0; j < nf; ++j) {
                for (idx k = P_fs.p[size_t(j)]; k < P_fs.p[size_t(j) + 1]; ++k) {
                  const double av = std::fabs(P_fs.x[size_t(k)]);
                  df_st[size_t(j)] = std::max(df_st[size_t(j)], av);
                  df_st[size_t(P_fs.i[size_t(k)])] = std::max(df_st[size_t(P_fs.i[size_t(k)])], av);
                }
                for (idx k = A_ps.p[size_t(j)]; k < A_ps.p[size_t(j) + 1]; ++k) {
                  const double av = std::fabs(A_ps.x[size_t(k)]);
                  df_st[size_t(j)] = std::max(df_st[size_t(j)], av);
                  ep_st[size_t(A_ps.i[size_t(k)])] = std::max(ep_st[size_t(A_ps.i[size_t(k)])], av);
                }
              }
              for (idx j = 0; j < nf; ++j) {
                const double v = (df_st[size_t(j)] > 1e-12) ? std::clamp(1.0 / std::sqrt(df_st[size_t(j)]), 1e-4, 1e4) : 1.0;
                const double dn = std::clamp(Df[size_t(j)] * v, 1e-8, 1e8);
                df_st[size_t(j)] = dn / Df[size_t(j)]; Df[size_t(j)] = dn;
              }
              for (idx i = 0; i < mp; ++i) {
                const double v = (ep_st[size_t(i)] > 1e-12) ? std::clamp(1.0 / std::sqrt(ep_st[size_t(i)]), 1e-4, 1e4) : 1.0;
                const double en = std::clamp(Ep[size_t(i)] * v, 1e-8, 1e8);
                ep_st[size_t(i)] = en / Ep[size_t(i)]; Ep[size_t(i)] = en;
              }
              for (idx j = 0; j < nf; ++j) {
                const double dj = df_st[size_t(j)];
                for (idx k = P_fs.p[size_t(j)]; k < P_fs.p[size_t(j) + 1]; ++k) P_fs.x[size_t(k)] *= df_st[size_t(P_fs.i[size_t(k)])] * dj;
                for (idx k = A_ps.p[size_t(j)]; k < A_ps.p[size_t(j) + 1]; ++k) A_ps.x[size_t(k)] *= ep_st[size_t(A_ps.i[size_t(k)])] * dj;
              }
            }
          }

          // Proximal-point regularized polish KKT preconditioner (safe static pivoting >= 1e-14 / 1e-11):
          // Well-conditioned even on rank-deficient / overdetermined active faces (mp > nf)!
          std::vector<Triplet> kt;
          kt.reserve(size_t(P_fs.nnz()) + size_t(A_ps.nnz()) + size_t(Np));
          for (idx j = 0; j < nf; ++j) {
            for (idx k = P_fs.p[size_t(j)]; k < P_fs.p[size_t(j) + 1]; ++k) kt.push_back({P_fs.i[size_t(k)], j, P_fs.x[size_t(k)]});
            kt.push_back({j, j, 0.0});
            for (idx k = A_ps.p[size_t(j)]; k < A_ps.p[size_t(j) + 1]; ++k) kt.push_back({j, nf + A_ps.i[size_t(k)], A_ps.x[size_t(k)]});
          }
          for (idx i = 0; i < mp; ++i) kt.push_back({nf + i, nf + i, -1.0});
          Csc K_pol = from_triplets(Np, Np, std::move(kt));
          std::vector<idx> pol_diag(size_t(Np), 0);
          std::vector<double> pol_base_p(size_t(nf), 0.0);
          for (idx j = 0; j < Np; ++j) {
            pol_diag[size_t(j)] = K_pol.p[size_t(j) + 1] - 1;
            if (j < nf) pol_base_p[size_t(j)] = K_pol.x[size_t(pol_diag[size_t(j)])];
          }
          std::vector<double> sp_pol(size_t(Np), 1.0);
          for (idx i = nf; i < Np; ++i) sp_pol[size_t(i)] = -1.0;

          Ldl ldl_pol;
          LdlOptions lpo;
          lpo.ordering = s.ordering;
          lpo.pivot_eps = 1e-14;
          lpo.pivot_delta = 1e-11;
          lpo.refine_steps = 0;
          bool pol_fac_ok = false;
          double used_pol_reg = 1e-8;
          try {
            ldl_pol.analyze(K_pol, lpo);
            for (double pol_reg : {1e-12, 1e-10, 1e-8, 1e-6}) {
              for (idx j = 0; j < nf; ++j) K_pol.x[size_t(pol_diag[size_t(j)])] = pol_base_p[size_t(j)] + pol_reg;
              for (idx i = 0; i < mp; ++i) K_pol.x[size_t(pol_diag[size_t(nf + i)])] = -pol_reg;
              if (ldl_pol.factor_fast(K_pol.x, sp_pol, 1e-14, 1e-11) && ldl_pol.regularized() == 0) {
                pol_fac_ok = true;
                used_pol_reg = pol_reg;
                break;
              }
            }
            if (!pol_fac_ok) {
              for (idx j = 0; j < nf; ++j) K_pol.x[size_t(pol_diag[size_t(j)])] = pol_base_p[size_t(j)] + 1e-8;
              for (idx i = 0; i < mp; ++i) K_pol.x[size_t(pol_diag[size_t(nf + i)])] = -1e-8;
              pol_fac_ok = ldl_pol.factor_fast(K_pol.x, sp_pol, 1e-14, 1e-11);
              used_pol_reg = 1e-8;
            }
          } catch (...) {
            pol_fac_ok = false;
          }
          if (!pol_fac_ok) break;

          // Monotone Unscaled Double-Double IR + Restarted Right-Preconditioned GMRES
          // Tracks BOTH scaled L2 norm AND exact unscaled max(|rf|, |rp|) so small Ruiz Df never masks dr!
          std::vector<double> xf(size_t(nf), 0.0), yp(size_t(mp), 0.0);
          for (idx fj = 0; fj < nf; ++fj) xf[size_t(fj)] = best_x[size_t(free_vars[size_t(fj)])];
          for (idx pi = 0; pi < mp; ++pi) yp[size_t(pi)] = best_y[size_t(pol_rows[size_t(pi)])];

          std::vector<DoubleDouble> r_f(size_t(nf), {0.0, 0.0}), r_p(size_t(mp), {0.0, 0.0});
          std::vector<double> dw_s(size_t(Np), 0.0), xf_try(size_t(nf), 0.0), yp_try(size_t(mp), 0.0);

          double pol_op_scale = 1.0;
          auto eval_pol_dd = [&](const std::vector<double>& cx, const std::vector<double>& cy,
                                 std::vector<double>& out_rhs_s, double& out_unsc_inf) -> double {
            detail::symv_upper_dd(P_ff, cx.data(), r_f);
            if (mp > 0) {
              detail::gatxpy_dd(A_pf, cy.data(), r_f);
              for (idx pi = 0; pi < mp; ++pi) r_p[size_t(pi)] = {0.0, 0.0};
              detail::gaxpy_dd(A_pf, cx.data(), r_p);
            }
            double l2_sq = 0.0;
            double uinf = 0.0;
            double op_s = 1.0;
            for (idx fj = 0; fj < nf; ++fj) {
              op_s = std::max(op_s, std::max(std::fabs(rhs_f_dd[size_t(fj)].hi), std::fabs(r_f[size_t(fj)].hi)));
              const DoubleDouble diff = dd_add(rhs_f_dd[size_t(fj)], {-r_f[size_t(fj)].hi, -r_f[size_t(fj)].lo});
              const double rf = diff.hi + diff.lo;
              if (!std::isfinite(rf)) { out_unsc_inf = std::numeric_limits<double>::infinity(); return std::numeric_limits<double>::infinity(); }
              uinf = std::max(uinf, std::fabs(rf));
              const double srf = Df[size_t(fj)] * rf;
              out_rhs_s[size_t(fj)] = srf;
              l2_sq += srf * srf;
            }
            for (idx pi = 0; pi < mp; ++pi) {
              op_s = std::max(op_s, std::max(std::fabs(rhs_p_dd[size_t(pi)].hi), std::fabs(r_p[size_t(pi)].hi)));
              const DoubleDouble diff = dd_add(rhs_p_dd[size_t(pi)], {-r_p[size_t(pi)].hi, -r_p[size_t(pi)].lo});
              const double rp = diff.hi + diff.lo;
              if (!std::isfinite(rp)) { out_unsc_inf = std::numeric_limits<double>::infinity(); return std::numeric_limits<double>::infinity(); }
              uinf = std::max(uinf, std::fabs(rp));
              const double srp = Ep[size_t(pi)] * rp;
              out_rhs_s[size_t(nf + pi)] = srp;
              l2_sq += srp * srp;
            }
            pol_op_scale = op_s;
            out_unsc_inf = uinf;
            return std::sqrt(l2_sq);
          };

          double cur_pol_unsc = 0.0;
          double cur_pol_res = eval_pol_dd(xf, yp, dw_s, cur_pol_unsc);
          const double init_pol_unsc = cur_pol_unsc;
          // Scale-aware FP64 ULP floor: never waste GMRES cycles trying to beat 4*eps_mach*||Px||!
          const double pol_stop_u = std::max(1e-13, 4.0 * 2.220446049250313e-16 * pol_op_scale);
          auto run_pol_ir = [&](int max_ir) {
            std::vector<double> sol_s(size_t(Np), 0.0), next_rhs_s(size_t(Np), 0.0);
            for (int pp = 0; pp < max_ir && std::isfinite(cur_pol_res) && cur_pol_unsc > pol_stop_u; ++pp) {
              if (!ldl_pol.solve_raw_into(dw_s, sol_s)) break;
              bool accepted = false;
              for (double slen : {1.0, 0.5, 0.25, 0.1}) {
                for (idx fj = 0; fj < nf; ++fj) xf_try[size_t(fj)] = xf[size_t(fj)] + slen * Df[size_t(fj)] * sol_s[size_t(fj)];
                for (idx pi = 0; pi < mp; ++pi) yp_try[size_t(pi)] = yp[size_t(pi)] + slen * Ep[size_t(pi)] * sol_s[size_t(nf + pi)];
                double next_unsc = 0.0;
                const double next_res = eval_pol_dd(xf_try, yp_try, next_rhs_s, next_unsc);
                const bool better = std::isfinite(next_res) &&
                                    ((next_unsc < cur_pol_unsc && next_res <= 1.2 * cur_pol_res) ||
                                     (next_res < 0.98 * cur_pol_res && next_unsc <= 1.05 * cur_pol_unsc));
                if (better) {
                  xf.swap(xf_try);
                  yp.swap(yp_try);
                  dw_s.swap(next_rhs_s);
                  cur_pol_res = next_res;
                  cur_pol_unsc = next_unsc;
                  accepted = true;
                  break;
                }
              }
              if (!accepted) break;
            }
          };

          auto run_pol_gmres = [&](int max_restarts) {
            if (Np > 60000) return;
            const int m_cyc = (Np <= 4000) ? 20 : 12;
            std::vector<double> z_xf(size_t(nf), 0.0), z_yp(size_t(mp), 0.0);
            std::vector<double> w_f(size_t(nf), 0.0), w_p(size_t(mp), 0.0);
            std::vector<double> d_sol(size_t(Np), 0.0), next_rhs_s(size_t(Np), 0.0);
            auto apply_Apol = [&](const std::vector<double>& z, std::vector<double>& w) -> bool {
              for (idx fj = 0; fj < nf; ++fj) z_xf[size_t(fj)] = Df[size_t(fj)] * z[size_t(fj)];
              for (idx pi = 0; pi < mp; ++pi) z_yp[size_t(pi)] = Ep[size_t(pi)] * z[size_t(nf + pi)];
              std::fill(w_f.begin(), w_f.end(), 0.0);
              if (nf > 0) symv_upper(P_ff, z_xf.data(), w_f.data());
              if (mp > 0 && nf > 0) {
                gatxpy(A_pf, z_yp.data(), w_f.data());
                std::fill(w_p.begin(), w_p.end(), 0.0);
                gaxpy(A_pf, z_xf.data(), w_p.data());
              } else {
                std::fill(w_p.begin(), w_p.end(), 0.0);
              }
              for (idx fj = 0; fj < nf; ++fj) {
                const double v = Df[size_t(fj)] * w_f[size_t(fj)];
                if (!std::isfinite(v)) return false;
                w[size_t(fj)] = v;
              }
              for (idx pi = 0; pi < mp; ++pi) {
                const double v = Ep[size_t(pi)] * w_p[size_t(pi)];
                if (!std::isfinite(v)) return false;
                w[size_t(nf + pi)] = v;
              }
              return true;
            };
            auto apply_Mpol = [&](const std::vector<double>& v, std::vector<double>& z) -> bool {
              return ldl_pol.solve_raw_into(v, z);
            };
            for (int cyc = 0; cyc < max_restarts && std::isfinite(cur_pol_res) && cur_pol_unsc > pol_stop_u; ++cyc) {
              if (!detail::gmres_right_precond(Np, m_cyc, dw_s, apply_Apol, apply_Mpol, d_sol, 1e-12)) break;
              bool accepted = false;
              for (double slen : {1.0, 0.5, 0.25}) {
                for (idx fj = 0; fj < nf; ++fj) xf_try[size_t(fj)] = xf[size_t(fj)] + slen * Df[size_t(fj)] * d_sol[size_t(fj)];
                for (idx pi = 0; pi < mp; ++pi) yp_try[size_t(pi)] = yp[size_t(pi)] + slen * Ep[size_t(pi)] * d_sol[size_t(nf + pi)];
                double next_unsc = 0.0;
                const double next_res = eval_pol_dd(xf_try, yp_try, next_rhs_s, next_unsc);
                const bool better = std::isfinite(next_res) &&
                                    ((next_unsc < 0.99 * cur_pol_unsc && next_res <= 1.2 * cur_pol_res) ||
                                     (next_res < 0.95 * cur_pol_res && next_unsc <= 1.05 * cur_pol_unsc));
                if (better) {
                  xf.swap(xf_try);
                  yp.swap(yp_try);
                  dw_s.swap(next_rhs_s);
                  cur_pol_res = next_res;
                  cur_pol_unsc = next_unsc;
                  accepted = true;
                  break;
                }
              }
              if (!accepted) break;
            }
          };

          // Phase 1: Fast DD Richardson IR (instant 1-3 steps on well-conditioned faces)
          run_pol_ir(12);
          // Phase 2: Restarted Right-Preconditioned DD-GMRES if unscaled residual still > pol_stop_u!
          const int pol_restarts = (Np > 5000) ? 2 : 4;
          if (cur_pol_unsc > pol_stop_u) {
            run_pol_gmres(pol_restarts);
          }
          // Phase 3: If preconditioner was too tight (e.g. 1e-12) and GMRES still stalled, retry with stable 1e-8 preconditioner!
          if (cur_pol_unsc > 10.0 * pol_stop_u && used_pol_reg < 1e-8 && cur_pol_unsc > 0.1 * init_pol_unsc) {
            for (idx j = 0; j < nf; ++j) K_pol.x[size_t(pol_diag[size_t(j)])] = pol_base_p[size_t(j)] + 1e-8;
            for (idx i = 0; i < mp; ++i) K_pol.x[size_t(pol_diag[size_t(nf + i)])] = -1e-8;
            if (ldl_pol.factor_fast(K_pol.x, sp_pol, 1e-14, 1e-11)) {
              run_pol_ir(6);
              if (cur_pol_unsc > pol_stop_u) run_pol_gmres(pol_restarts);
            }
          }

          // Assemble full unscaled (px, py) and recover exact Double-Double duals for ALL fixed/active-box vars!
          for (idx fj = 0; fj < nf; ++fj) px[size_t(free_vars[size_t(fj)])] = xf[size_t(fj)];
          std::vector<double> py(size_t(m_orig), 0.0);
          std::vector<std::pair<double, idx>> bad_g;
          for (idx pi = 0; pi < mp; ++pi) {
            const double v = yp[size_t(pi)];
            if (pol_row_kind[size_t(pi)] == 0) {
              py[size_t(pol_rows[size_t(pi)])] = v;
            } else if (pol_row_kind[size_t(pi)] > 0) {
              if (v < -1e-11) bad_g.push_back({v, pol_row_gi[size_t(pi)]});
              py[size_t(pol_rows[size_t(pi)])] = std::max(0.0, v);
            } else {
              if (v > 1e-11) bad_g.push_back({-v, pol_row_gi[size_t(pi)]});
              py[size_t(pol_rows[size_t(pi)])] = std::min(0.0, v);
            }
          }

          // Double-Double stationarity for every box-fixed variable
          std::vector<DoubleDouble> grad_b(size_t(n_orig), {0.0, 0.0});
          for (idx j = 0; j < n_orig; ++j) {
            const double xj = px[size_t(j)];
            for (idx k = P_upper.p[size_t(j)]; k < P_upper.p[size_t(j) + 1]; ++k) {
              const idx r = P_upper.i[size_t(k)];
              const double v = P_upper.x[size_t(k)];
              if (xj != 0.0 && box_act[size_t(r)] != 0) dd_acc_prod(grad_b[size_t(r)], v, xj);
              if (r != j && box_act[size_t(j)] != 0) {
                const double xr = px[size_t(r)];
                if (xr != 0.0) dd_acc_prod(grad_b[size_t(j)], v, xr);
              }
            }
          }
          std::vector<std::pair<double, idx>> bad_box;
          for (idx j = 0; j < n_orig; ++j) {
            if (box_act[size_t(j)] == 0) continue;
            DoubleDouble acc = dd_add_d(grad_b[size_t(j)], q[size_t(j)]);
            for (idx k = A.p[size_t(j)]; k < A.p[size_t(j) + 1]; ++k) {
              dd_acc_prod(acc, A.x[size_t(k)], py[size_t(A.i[size_t(k)])]);
            }
            const double net_dual = -(acc.hi + acc.lo);
            if (box_act[size_t(j)] == 2) {
              if (net_dual >= 0.0) {
                if (orig_ub_row[size_t(j)] >= 0) py[size_t(orig_ub_row[size_t(j)])] += net_dual / orig_ub_coef[size_t(j)];
              } else {
                if (orig_lb_row[size_t(j)] >= 0) py[size_t(orig_lb_row[size_t(j)])] += net_dual / orig_lb_coef[size_t(j)];
              }
            } else if (box_act[size_t(j)] == 1) {
              if (net_dual < -1e-11) bad_box.push_back({net_dual, j});
              const double zpos = std::max(0.0, net_dual);
              if (orig_ub_row[size_t(j)] >= 0) py[size_t(orig_ub_row[size_t(j)])] += zpos / orig_ub_coef[size_t(j)];
            } else if (box_act[size_t(j)] == -1) {
              if (net_dual > 1e-11) bad_box.push_back({-net_dual, j});
              const double zneg = std::min(0.0, net_dual);
              if (orig_lb_row[size_t(j)] >= 0) py[size_t(orig_lb_row[size_t(j)])] += zneg / orig_lb_coef[size_t(j)];
            }
          }

          auto pmet = detail::eval_unscaled_metrics_buf(P_upper, q, A, l, u, px, py, s.inf_bound, u_scratch, true);
          // Collect violated inactive bounds / G rows for active-set Add/Drop refinement BEFORE moving px!
          std::vector<std::pair<idx, int8_t>> add_box, add_g;
          if (attempt + 1 < max_attempts && pmet.finite) {
            for (idx fj = 0; fj < nf; ++fj) {
              const idx oj = free_vars[size_t(fj)];
              if (orig_ub_row[size_t(oj)] >= 0 && px[size_t(oj)] > orig_ub_x[size_t(oj)] + 1e-10) {
                add_box.push_back({oj, 1});
              } else if (orig_lb_row[size_t(oj)] >= 0 && px[size_t(oj)] < orig_lb_x[size_t(oj)] - 1e-10) {
                add_box.push_back({oj, -1});
              }
            }
            for (idx gi = 0; gi < m_g; ++gi) {
              if (g_act[size_t(gi)] != 0) continue;
              const idx oi = g_orig_row[size_t(gi)];
              const double axi = u_scratch.Ax[size_t(oi)];
              if (has_gu[size_t(gi)] && axi > u[size_t(oi)] + 1e-10) {
                add_g.push_back({gi, 1});
              } else if (has_gl[size_t(gi)] && axi < l[size_t(oi)] - 1e-10) {
                add_g.push_back({gi, -1});
              }
            }
          }

          if (pmet.finite) {
            const double psc = std::max({pmet.primal_res, pmet.dual_res, pmet.dual_sign_viol, pmet.duality_gap});
            if (psc < best_score) {
              best_score = psc;
              best_x = std::move(px);
              best_y = std::move(py);
              best_met = pmet;
              if (check_tol(best_met)) {
                res.x = best_x; res.y = best_y;
                res.primal_res = best_met.primal_res; res.dual_res = best_met.dual_res;
                res.duality_gap = best_met.duality_gap; res.rel_primal_res = best_met.rel_primal;
                res.rel_dual_res = best_met.rel_dual; res.obj = best_met.obj;
                res.status = PipmStatus::Solved;
                res.converged = true;
                return res;
              }
            }
          }

          // Active-set Add/Drop refinement: drop wrong-sign duals and add violated inactive constraints!
          if (attempt + 1 < max_attempts && (!bad_box.empty() || !bad_g.empty() || !add_box.empty() || !add_g.empty())) {
            for (const auto& bv : bad_box) box_act[size_t(bv.second)] = 0;
            for (const auto& bg : bad_g) g_act[size_t(bg.second)] = 0;
            for (const auto& ab : add_box) box_act[size_t(ab.first)] = ab.second;
            for (const auto& ag : add_g) g_act[size_t(ag.first)] = ag.second;
          } else {
            break;
          }
        }
      }
    }
  }

  if (!res.converged && std::isfinite(best_score)) {
    res.x = best_x;
    res.y = best_y;
    res.primal_res = best_met.primal_res;
    res.dual_res = best_met.dual_res;
    res.duality_gap = best_met.duality_gap;
    res.rel_primal_res = best_met.rel_primal;
    res.rel_dual_res = best_met.rel_dual;
    res.obj = best_met.obj;
    if (check_tol(best_met)) {
      res.status = PipmStatus::Solved;
      res.converged = true;
    }
  }
  return res;
}
}  // namespace detail

// Fast pass first; its converged answer is returned untouched. Only when it ends without a
// certified solution is the problem solved again with the robust precision policy, inside
// the same wall-clock budget.
inline PipmResult solve_qp_pipm(
    const Csc& P_upper, const std::vector<double>& q,
    const Csc& A, const std::vector<double>& l, const std::vector<double>& u,
    const PipmSettings& s = {}) {
  if (s.strategy < 0 || s.strategy > 2) throw std::invalid_argument("pipm: strategy must be 0, 1 or 2");
  const auto t0 = std::chrono::steady_clock::now();
  PipmResult fast = detail::solve_qp_pipm_pass(P_upper, q, A, l, u, s);
  if (s.strategy != 0 || fast.converged || fast.nonconvex ||
      (fast.status != PipmStatus::MaxIters && fast.status != PipmStatus::NumericalFailure))
    return fast;
  PipmSettings rs = s;
  rs.strategy = 2;
  if (s.time_limit_s > 0.0) {
    rs.time_limit_s = s.time_limit_s - std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (rs.time_limit_s <= 0.0) return fast;
  }
  PipmResult rob = detail::solve_qp_pipm_pass(P_upper, q, A, l, u, rs);
  const auto score = [](const PipmResult& r) {
    const double v = std::max({r.primal_res, r.dual_res, r.duality_gap});
    return std::isfinite(v) ? v : std::numeric_limits<double>::infinity();
  };
  const int total = fast.iters + rob.iters;
  PipmResult out = (rob.converged || score(rob) < score(fast)) ? std::move(rob) : std::move(fast);
  out.iters = total;
  return out;
}

}  // namespace qc::sp
