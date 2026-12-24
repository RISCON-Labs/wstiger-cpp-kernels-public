// SPDX-License-Identifier: MIT OR Apache-2.0
// Zero-dependency C-ABI implementation for Core 24 Sparse Proximal Interior-Point QP Solver (v6).
#include "core24_qp_capi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "qc/qp_pipm.hpp"

namespace {

using qc::sp::Csc;
using qc::sp::idx;
using qc::sp::Ordering;
using qc::sp::PipmResult;
using qc::sp::PipmSettings;
using qc::sp::PipmStatus;
using qc::sp::Triplet;

inline int32_t map_status(PipmStatus st) {
  switch (st) {
    case PipmStatus::Solved: return CORE24_SOLVED;
    case PipmStatus::PrimalInfeasible: return CORE24_PRIMAL_INFEASIBLE;
    case PipmStatus::DualInfeasible: return CORE24_DUAL_INFEASIBLE;
    case PipmStatus::Nonconvex: return CORE24_NONCONVEX;
    case PipmStatus::MaxIters: return CORE24_MAX_ITERS;
    case PipmStatus::NumericalFailure: return CORE24_NUMERICAL_FAILURE;
  }
  return CORE24_NUMERICAL_FAILURE;
}

inline PipmSettings to_cpp_settings(const Core24Settings* s) {
  PipmSettings out;
  if (!s) return out;
  out.tol_primal = s->tol_primal;
  out.tol_dual = s->tol_dual;
  out.tol_gap = s->tol_gap;
  out.tol_rel = s->tol_rel;
  out.inf_bound = s->inf_bound;
  out.time_limit_s = s->time_limit_s;
  out.psd_rel_tol = s->psd_rel_tol;
  out.max_iter = s->max_iter;
  out.max_mcc = s->max_mcc;
  out.kkt_refine_steps = s->kkt_refine_steps;
  out.ruiz_iters = s->ruiz_iters;
  out.polish = (s->polish != 0);
  out.strategy = s->strategy;
  switch (s->ordering) {
    case 0: out.ordering = Ordering::Natural; break;
    case 1: out.ordering = Ordering::Rcm; break;
    case 2: out.ordering = Ordering::MinDegree; break;
    default: out.ordering = Ordering::Amd; break;
  }
  return out;
}

// Input checks for the C API. A NaN bound would otherwise compare false and be dropped, and a row
// index outside the matrix would be used as an array index.
inline bool all_finite(const double* v, int32_t n) {
  return std::all_of(v, v + n, [](double a) { return std::isfinite(a); });
}
inline bool no_nan(const double* v, int32_t n) {
  return std::none_of(v, v + n, [](double a) { return std::isnan(a); });
}
inline bool csc_ok(int32_t rows, int32_t cols, const int32_t* p, const int32_t* i, const double* x) {
  if (!p || p[0] != 0) return false;
  for (int32_t j = 0; j < cols; ++j) if (p[j + 1] < p[j]) return false;
  const int32_t nnz = p[cols];
  if (nnz == 0) return true;
  if (!i || !x) return false;
  for (int32_t k = 0; k < nnz; ++k) if (i[k] < 0 || i[k] >= rows) return false;
  return all_finite(x, nnz);
}

// Extract sorted upper-triangular CSC from general/symmetric/upper-triangular CSC P in O(n + nnz)
// (zero sorting for sorted CSC inputs; falls back to triplet sort only if columns are unsorted).
inline Csc build_upper_P(int32_t n, const int32_t* Pp, const int32_t* Pi, const double* Px) {
  if (n == 0 || !Pp) {
    Csc P;
    P.m = n; P.n = n;
    P.p.assign(size_t(n) + 1, 0);
    return P;
  }
  const int32_t nnz = Pp[n];
  bool has_lower = false;
  bool cols_sorted = true;
  for (int32_t j = 0; j < n; ++j) {
    int32_t prev = -1;
    for (int32_t k = Pp[j]; k < Pp[j + 1]; ++k) {
      const int32_t i = Pi[k];
      if (i > j) has_lower = true;
      if (i <= prev) cols_sorted = false;
      prev = i;
    }
  }
  if (!has_lower && cols_sorted) {
    Csc P;
    P.m = n; P.n = n;
    P.p.assign(Pp, Pp + size_t(n) + 1);
    P.i.assign(Pi, Pi + size_t(nnz));
    P.x.assign(Px, Px + size_t(nnz));
    return P;
  }
  if (has_lower && cols_sorted) {
    // O(n + nnz) counting-transpose of strict lower triangle (i > j) + linear 2-way merge with upper (i <= j).
    // Because j scans 0..n-1 in increasing order, transposed lower columns are automatically strictly sorted!
    std::vector<int32_t> lt_p(size_t(n) + 1, 0);
    for (int32_t j = 0; j < n; ++j) {
      for (int32_t k = Pp[j]; k < Pp[j + 1]; ++k) {
        const int32_t i = Pi[k];
        if (i > j && Px[k] != 0.0) ++lt_p[size_t(i) + 1];
      }
    }
    for (int32_t j = 0; j < n; ++j) lt_p[size_t(j) + 1] += lt_p[size_t(j)];
    const int32_t lt_nnz = lt_p[size_t(n)];
    std::vector<int32_t> lt_i(static_cast<size_t>(lt_nnz), 0);
    std::vector<double> lt_x(static_cast<size_t>(lt_nnz), 0.0);
    std::vector<int32_t> wp(lt_p.begin(), lt_p.end() - 1);
    for (int32_t j = 0; j < n; ++j) {
      for (int32_t k = Pp[j]; k < Pp[j + 1]; ++k) {
        const int32_t i = Pi[k];
        const double v = Px[k];
        if (i > j && v != 0.0) {
          const int32_t dst = wp[size_t(i)]++;
          lt_i[size_t(dst)] = j;
          lt_x[size_t(dst)] = v;
        }
      }
    }

    Csc P;
    P.m = n; P.n = n;
    P.p.resize(size_t(n) + 1, 0);
    P.i.reserve(size_t(nnz - lt_nnz) + size_t(lt_nnz));
    P.x.reserve(size_t(nnz - lt_nnz) + size_t(lt_nnz));
    for (int32_t j = 0; j < n; ++j) {
      int32_t ku = Pp[j];
      const int32_t ku_end = Pp[j + 1];
      int32_t kl = lt_p[size_t(j)];
      const int32_t kl_end = lt_p[size_t(j) + 1];
      while (ku < ku_end && Pi[ku] < j && kl < kl_end) {
        const int32_t ru = Pi[ku];
        const int32_t rl = lt_i[size_t(kl)];
        if (ru < rl) {
          const double v = 0.5 * Px[ku++];
          if (v != 0.0) { P.i.push_back(ru); P.x.push_back(v); }
        } else if (rl < ru) {
          const double v = 0.5 * lt_x[size_t(kl++)];
          if (v != 0.0) { P.i.push_back(rl); P.x.push_back(v); }
        } else {
          const double v = 0.5 * (Px[ku++] + lt_x[size_t(kl++)]);
          if (v != 0.0) { P.i.push_back(ru); P.x.push_back(v); }
        }
      }
      while (ku < ku_end && Pi[ku] < j) {
        const double v = 0.5 * Px[ku];
        if (v != 0.0) { P.i.push_back(Pi[ku]); P.x.push_back(v); }
        ++ku;
      }
      while (kl < kl_end) {
        const double v = 0.5 * lt_x[size_t(kl)];
        if (v != 0.0) { P.i.push_back(lt_i[size_t(kl)]); P.x.push_back(v); }
        ++kl;
      }
      if (ku < ku_end && Pi[ku] == j) {
        if (Px[ku] != 0.0) { P.i.push_back(j); P.x.push_back(Px[ku]); }
      }
      P.p[size_t(j) + 1] = idx(P.i.size());
    }
    return P;
  }
  std::vector<Triplet> trips;
  trips.reserve(size_t(nnz));
  for (int32_t j = 0; j < n; ++j) {
    for (int32_t k = Pp[j]; k < Pp[j + 1]; ++k) {
      const int32_t i = Pi[k];
      const double v = Px[k];
      if (v == 0.0) continue;
      if (i == j) trips.push_back({i, j, v});
      else if (i < j) trips.push_back({i, j, has_lower ? 0.5 * v : v});
      else trips.push_back({j, i, 0.5 * v});
    }
  }
  return qc::sp::from_triplets(n, n, std::move(trips));
}

inline Csc build_csc_clean(int32_t m, int32_t n, const int32_t* Ap, const int32_t* Ai, const double* Ax) {
  Csc M;
  M.m = m; M.n = n;
  M.p.assign(size_t(n) + 1, 0);
  if (m == 0 || n == 0 || !Ap) return M;
  const int32_t nnz = Ap[n];
  bool sorted = true;
  for (int32_t j = 0; j < n && sorted; ++j) {
    int32_t prev = -1;
    for (int32_t k = Ap[j]; k < Ap[j + 1]; ++k) {
      if (Ai[k] <= prev) { sorted = false; break; }
      prev = Ai[k];
    }
  }
  if (sorted) {
    M.p.assign(Ap, Ap + size_t(n) + 1);
    M.i.assign(Ai, Ai + size_t(nnz));
    M.x.assign(Ax, Ax + size_t(nnz));
    return M;
  }
  std::vector<Triplet> trips;
  trips.reserve(size_t(nnz));
  for (int32_t j = 0; j < n; ++j) {
    for (int32_t k = Ap[j]; k < Ap[j + 1]; ++k) {
      if (Ax[k] != 0.0) trips.push_back({Ai[k], j, Ax[k]});
    }
  }
  return qc::sp::from_triplets(m, n, std::move(trips));
}

inline void fill_result(const PipmResult& r, double elapsed_ms, Core24Result* out) {
  if (!out) return;
  out->status = map_status(r.status);
  out->converged = r.converged ? 1 : 0;
  out->nonconvex = r.nonconvex ? 1 : 0;
  out->numerical_failure = r.numerical_failure ? 1 : 0;
  out->iters = r.iters;
  out->elapsed_ms = elapsed_ms;
  out->primal_res = r.primal_res;
  out->dual_res = r.dual_res;
  out->duality_gap = r.duality_gap;
  out->rel_primal_res = r.rel_primal_res;
  out->rel_dual_res = r.rel_dual_res;
  out->obj = r.obj;
  out->mu = r.mu;
  out->kkt_n = r.kkt_n;
  out->L_nnz = int64_t(r.L_nnz);
}

inline uint64_t hash_double_canonical(double v) {
  if (v == 0.0) v = 0.0;
  uint64_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

}  // namespace

extern "C" {

void core24_default_settings(Core24Settings* s) {
  if (!s) return;
  PipmSettings d;
  s->tol_primal = 1e-6;
  s->tol_dual = 1e-6;
  s->tol_gap = 1e-6;
  s->tol_rel = 1e-13;
  s->inf_bound = d.inf_bound;
  s->time_limit_s = 1000.0;
  s->psd_rel_tol = d.psd_rel_tol;
  s->max_iter = 300;
  s->max_mcc = d.max_mcc;
  s->kkt_refine_steps = d.kkt_refine_steps;
  s->ruiz_iters = d.ruiz_iters;
  s->polish = d.polish ? 1 : 0;
  s->ordering = 3;  // AMD
  s->strategy = d.strategy;
}

int32_t core24_solve_qp_csc(
    int32_t n,
    int32_t m,
    const int32_t* Pp, const int32_t* Pi, const double* Px,
    const double* q,
    const int32_t* Ap, const int32_t* Ai, const double* Ax,
    const double* l, const double* u,
    const Core24Settings* settings,
    double* out_x,
    double* out_y,
    Core24Result* out_res) {
  if (n < 0 || m < 0 || (n > 0 && !q) || (m > 0 && (!l || !u)) || !all_finite(q, n) ||
      (Pp && !csc_ok(n, n, Pp, Pi, Px)) || (m > 0 && !(csc_ok(m, n, Ap, Ai, Ax) && no_nan(l, m) && no_nan(u, m)))) {
    if (out_res) { std::memset(out_res, 0, sizeof(*out_res)); out_res->status = CORE24_INVALID_INPUT; }
    return CORE24_INVALID_INPUT;
  }
  const auto t0 = std::chrono::steady_clock::now();
  try {
    PipmSettings s = to_cpp_settings(settings);
    Csc P_u = build_upper_P(n, Pp, Pi, Px);
    Csc A_c = build_csc_clean(m, n, Ap, Ai, Ax);
    std::vector<double> qv(q, q + size_t(n));
    std::vector<double> lv(static_cast<size_t>(m), 0.0), uv(static_cast<size_t>(m), 0.0);
    for (int32_t i = 0; i < m; ++i) {
      lv[size_t(i)] = (std::isinf(l[i]) && l[i] < 0) || l[i] <= -s.inf_bound ? -1e30 : l[i];
      uv[size_t(i)] = (std::isinf(u[i]) && u[i] > 0) || u[i] >= s.inf_bound ? 1e30 : u[i];
    }
    PipmResult r = qc::sp::solve_qp_pipm(P_u, qv, A_c, lv, uv, s);
    const double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_x && r.x.size() == size_t(n)) std::memcpy(out_x, r.x.data(), size_t(n) * sizeof(double));
    if (out_y && r.y.size() == size_t(m)) std::memcpy(out_y, r.y.data(), size_t(m) * sizeof(double));
    fill_result(r, el_ms, out_res);
    return map_status(r.status);
  } catch (...) {
    const double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_res) {
      std::memset(out_res, 0, sizeof(*out_res));
      out_res->status = CORE24_NUMERICAL_FAILURE;
      out_res->numerical_failure = 1;
      out_res->elapsed_ms = el_ms;
    }
    return CORE24_NUMERICAL_FAILURE;
  }
}

int32_t core24_solve_qp_qpsolvers(
    int32_t n,
    const int32_t* Pp, const int32_t* Pi, const double* Px,
    const double* q,
    int32_t m_g, const int32_t* Gp, const int32_t* Gi, const double* Gx, const double* h,
    int32_t m_a, const int32_t* Ap, const int32_t* Ai, const double* Ax, const double* b,
    const double* lb,
    const double* ub,
    const Core24Settings* settings,
    double* out_x,
    double* out_z,
    double* out_y,
    double* out_z_box,
    Core24Result* out_res) {
  if (n < 0 || m_g < 0 || m_a < 0 || (n > 0 && !q) || (m_g > 0 && !h) || (m_a > 0 && !b) || !all_finite(q, n) ||
      (Pp && !csc_ok(n, n, Pp, Pi, Px)) || (m_g > 0 && !(csc_ok(m_g, n, Gp, Gi, Gx) && no_nan(h, m_g))) ||
      (m_a > 0 && !(csc_ok(m_a, n, Ap, Ai, Ax) && all_finite(b, m_a))) ||
      (lb && !no_nan(lb, n)) || (ub && !no_nan(ub, n))) {
    if (out_res) { std::memset(out_res, 0, sizeof(*out_res)); out_res->status = CORE24_INVALID_INPUT; }
    return CORE24_INVALID_INPUT;
  }
  const auto t0 = std::chrono::steady_clock::now();
  try {
    PipmSettings s = to_cpp_settings(settings);
    Csc P_u = build_upper_P(n, Pp, Pi, Px);
    std::vector<double> qv(q, q + size_t(n));

    // Convert G (CSC) into CSR to canonically merge exact anti-parallel / duplicate inequality rows!
    // Each merged row k represents: l_k <= g_k' x <= u_k, recording the tightest upper row u_orig[k]
    // (with sign s_u = +1 or -1) and tightest lower row l_orig[k] for exact dual recovery!
    struct MergedRow {
      int32_t rep_row = -1;   // representative row index in G (its sign defines +g_k)
      int32_t u_orig = -1;    // G row achieving tightest upper bound (+g_k' x <= h[u_orig])
      int32_t l_orig = -1;    // G row achieving tightest lower bound (-g_k' x <= h[l_orig] <=> g_k' x >= -h[l_orig])
      double l_val = -1e30;
      double u_val = 1e30;
    };
    std::vector<MergedRow> merged_g;
    std::vector<int32_t> gr_ptr, gr_col;
    std::vector<double> gr_val;

    bool trivial_infeas = false;
    if (m_g > 0) {
      bool g_clean = true;
      for (int32_t j = 0; j < n && g_clean; ++j) {
        int32_t prev = -1;
        for (int32_t k = Gp[j]; k < Gp[j + 1]; ++k) {
          if (Gi[k] <= prev) { g_clean = false; break; }
          prev = Gi[k];
        }
      }
      Csc G_clean_buf;
      const int32_t* gp_use = Gp;
      const int32_t* gi_use = Gi;
      const double* gx_use = Gx;
      if (!g_clean) {
        G_clean_buf = build_csc_clean(m_g, n, Gp, Gi, Gx);
        gp_use = G_clean_buf.p.data();
        gi_use = G_clean_buf.i.data();
        gx_use = G_clean_buf.x.data();
      }
      gr_ptr.assign(size_t(m_g) + 1, 0);
      for (int32_t j = 0; j < n; ++j) {
        for (int32_t k = gp_use[j]; k < gp_use[j + 1]; ++k) {
          if (gx_use[k] != 0.0) ++gr_ptr[size_t(gi_use[k]) + 1];
        }
      }
      for (int32_t i = 0; i < m_g; ++i) gr_ptr[size_t(i) + 1] += gr_ptr[size_t(i)];
      const int32_t g_nnz = gr_ptr[size_t(m_g)];
      gr_col.resize(size_t(g_nnz));
      gr_val.resize(size_t(g_nnz));
      std::vector<int32_t> wp = gr_ptr;
      for (int32_t j = 0; j < n; ++j) {
        for (int32_t k = gp_use[j]; k < gp_use[j + 1]; ++k) {
          if (gx_use[k] == 0.0) continue;
          const int32_t r = gi_use[k];
          const int32_t pos = wp[size_t(r)]++;
          gr_col[size_t(pos)] = j;
          gr_val[size_t(pos)] = gx_use[k];
        }
      }

      // Flat open-addressed hash table (zero per-bucket std::vector / node allocations)
      size_t ht_cap = 16;
      while (ht_cap < size_t(m_g) * 2) ht_cap <<= 1;
      const size_t ht_mask = ht_cap - 1;
      std::vector<uint64_t> ht_key(ht_cap, 0);
      std::vector<int32_t> ht_head(ht_cap, -1);
      std::vector<int32_t> mr_next;
      mr_next.reserve(size_t(m_g));
      merged_g.reserve(size_t(m_g));

      for (int32_t r = 0; r < m_g; ++r) {
        const double hr = (std::isinf(h[r]) && h[r] > 0) || h[r] >= s.inf_bound ? 1e30 : h[r];
        const int32_t s0 = gr_ptr[size_t(r)], e0 = gr_ptr[size_t(r) + 1];
        if (s0 == e0) {
          if (hr < -1e-12) trivial_infeas = true;
          continue;
        }
        const double first_sign = (gr_val[size_t(s0)] >= 0.0) ? 1.0 : -1.0;
        uint64_t hv = 0xcbf29ce484222325ULL;
        constexpr uint64_t kP = 0x100000001b3ULL;
        hv = (hv ^ uint64_t(e0 - s0)) * kP;
        for (int32_t p = s0; p < e0; ++p) {
          hv = (hv ^ uint64_t(gr_col[size_t(p)])) * kP;
          hv = (hv ^ hash_double_canonical(first_sign * gr_val[size_t(p)])) * kP;
        }
        if (hv == 0) hv = 1;

        size_t slot = size_t(hv) & ht_mask;
        while (ht_head[slot] != -1 && ht_key[slot] != hv) slot = (slot + 1) & ht_mask;

        int32_t match_idx = -1;
        int match_sign = 0;  // +1 if same as rep, -1 if exact opposite of rep
        for (int32_t cand = ht_head[slot]; cand != -1; cand = mr_next[size_t(cand)]) {
          const int32_t cr = merged_g[size_t(cand)].rep_row;
          const int32_t cs0 = gr_ptr[size_t(cr)], ce0 = gr_ptr[size_t(cr) + 1];
          if ((ce0 - cs0) != (e0 - s0)) continue;
          bool same_cols = true;
          for (int32_t t = 0; t < e0 - s0; ++t) {
            if (gr_col[size_t(s0 + t)] != gr_col[size_t(cs0 + t)]) { same_cols = false; break; }
          }
          if (!same_cols) continue;
          const double rel_sgn = (gr_val[size_t(s0)] == gr_val[size_t(cs0)]) ? 1.0
                                 : ((gr_val[size_t(s0)] == -gr_val[size_t(cs0)]) ? -1.0 : 0.0);
          if (rel_sgn == 0.0) continue;
          bool vals_ok = true;
          for (int32_t t = 1; t < e0 - s0; ++t) {
            if (gr_val[size_t(s0 + t)] != rel_sgn * gr_val[size_t(cs0 + t)]) { vals_ok = false; break; }
          }
          if (vals_ok) {
            match_idx = cand;
            match_sign = (rel_sgn > 0.0) ? 1 : -1;
            break;
          }
        }

        if (match_idx >= 0) {
          auto& mr = merged_g[size_t(match_idx)];
          if (match_sign > 0) {
            if (hr < mr.u_val) { mr.u_val = hr; mr.u_orig = r; }
          } else {
            const double nl = (hr >= 1e29) ? -1e30 : -hr;
            if (nl > mr.l_val) { mr.l_val = nl; mr.l_orig = r; }
          }
          if (mr.l_val > mr.u_val + 1e-9 * std::max({1.0, std::fabs(mr.l_val), std::fabs(mr.u_val)})) {
            trivial_infeas = true;
          } else if (mr.l_val > mr.u_val) {
            const double mid = 0.5 * (mr.l_val + mr.u_val);
            mr.l_val = mid; mr.u_val = mid;
          }
        } else {
          const int32_t nid = int32_t(merged_g.size());
          MergedRow mr;
          mr.rep_row = r;
          mr.u_orig = r;
          mr.l_orig = -1;
          mr.l_val = -1e30;
          mr.u_val = hr;
          merged_g.push_back(mr);
          ht_key[slot] = hv;
          mr_next.push_back(ht_head[slot]);
          ht_head[slot] = nid;
        }
      }
    }

    if (trivial_infeas) {
      const double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (out_x) std::memset(out_x, 0, size_t(n) * sizeof(double));
      if (out_z && m_g > 0) std::memset(out_z, 0, size_t(m_g) * sizeof(double));
      if (out_y && m_a > 0) std::memset(out_y, 0, size_t(m_a) * sizeof(double));
      if (out_z_box && (lb || ub)) std::memset(out_z_box, 0, size_t(n) * sizeof(double));
      if (out_res) {
        std::memset(out_res, 0, sizeof(*out_res));
        out_res->status = CORE24_PRIMAL_INFEASIBLE;
        out_res->elapsed_ms = el_ms;
      }
      return CORE24_PRIMAL_INFEASIBLE;
    }

    // Collect finite box-bound indices
    std::vector<int32_t> box_cols;
    std::vector<double> box_l, box_u;
    if (lb || ub) {
      box_cols.reserve(size_t(n));
      box_l.reserve(size_t(n));
      box_u.reserve(size_t(n));
      for (int32_t j = 0; j < n; ++j) {
        double lj = (lb && !(std::isinf(lb[j]) && lb[j] < 0) && lb[j] > -s.inf_bound) ? lb[j] : -1e30;
        double uj = (ub && !(std::isinf(ub[j]) && ub[j] > 0) && ub[j] < s.inf_bound) ? ub[j] : 1e30;
        if (lj > -1e29 || uj < 1e29) {
          box_cols.push_back(j);
          box_l.push_back(lj);
          box_u.push_back(uj);
        }
      }
    }

    const int32_t mg_eff = int32_t(merged_g.size());
    const int32_t mb_eff = int32_t(box_cols.size());
    const int32_t m_tot = mg_eff + m_a + mb_eff;

    // Build combined CSC matrix A_comb directly in O(nnz) without triplet sorting!
    std::vector<double> l_comb(size_t(m_tot), -1e30), u_comb(size_t(m_tot), 1e30);
    for (int32_t k = 0; k < mg_eff; ++k) {
      l_comb[size_t(k)] = merged_g[size_t(k)].l_val;
      u_comb[size_t(k)] = merged_g[size_t(k)].u_val;
    }
    for (int32_t i = 0; i < m_a; ++i) {
      l_comb[size_t(mg_eff + i)] = b[i];
      u_comb[size_t(mg_eff + i)] = b[i];
    }
    for (int32_t k = 0; k < mb_eff; ++k) {
      l_comb[size_t(mg_eff + m_a + k)] = box_l[size_t(k)];
      u_comb[size_t(mg_eff + m_a + k)] = box_u[size_t(k)];
    }

    // Check whether input A (if present) has strictly sorted column rows for fast O(nnz) merge.
    bool a_sorted = true;
    if (m_a > 0 && Ap) {
      for (int32_t j = 0; j < n && a_sorted; ++j) {
        int32_t prev = -1;
        for (int32_t k = Ap[j]; k < Ap[j + 1]; ++k) {
          if (Ai[k] <= prev) { a_sorted = false; break; }
          prev = Ai[k];
        }
      }
    }

    Csc A_comb;
    if (a_sorted) {
      A_comb.m = m_tot;
      A_comb.n = n;
      A_comb.p.assign(size_t(n) + 1, 0);
      for (int32_t k = 0; k < mg_eff; ++k) {
        const int32_t r = merged_g[size_t(k)].rep_row;
        for (int32_t p = gr_ptr[size_t(r)]; p < gr_ptr[size_t(r) + 1]; ++p)
          ++A_comb.p[size_t(gr_col[size_t(p)]) + 1];
      }
      if (m_a > 0 && Ap) {
        for (int32_t j = 0; j < n; ++j) {
          int32_t cnt = 0;
          for (int32_t k = Ap[j]; k < Ap[j + 1]; ++k) if (Ax[k] != 0.0) ++cnt;
          A_comb.p[size_t(j) + 1] += cnt;
        }
      }
      for (int32_t k = 0; k < mb_eff; ++k) ++A_comb.p[size_t(box_cols[size_t(k)]) + 1];
      for (int32_t j = 0; j < n; ++j) A_comb.p[size_t(j) + 1] += A_comb.p[size_t(j)];

      const size_t comb_nnz = size_t(A_comb.p[size_t(n)]);
      A_comb.i.resize(comb_nnz);
      A_comb.x.resize(comb_nnz);
      std::vector<idx> wp(A_comb.p.begin(), A_comb.p.end() - 1);

      // 1) Merged G rows [0 .. mg_eff-1] in strictly ascending row order
      for (int32_t k = 0; k < mg_eff; ++k) {
        const int32_t r = merged_g[size_t(k)].rep_row;
        for (int32_t p = gr_ptr[size_t(r)]; p < gr_ptr[size_t(r) + 1]; ++p) {
          const int32_t j = gr_col[size_t(p)];
          const idx dst = wp[size_t(j)]++;
          A_comb.i[size_t(dst)] = k;
          A_comb.x[size_t(dst)] = gr_val[size_t(p)];
        }
      }
      // 2) Equality A rows [mg_eff .. mg_eff+m_a-1] (already strictly sorted per column)
      if (m_a > 0 && Ap) {
        for (int32_t j = 0; j < n; ++j) {
          idx dst = wp[size_t(j)];
          for (int32_t k = Ap[j]; k < Ap[j + 1]; ++k) {
            if (Ax[k] != 0.0) {
              A_comb.i[size_t(dst)] = mg_eff + Ai[k];
              A_comb.x[size_t(dst)] = Ax[k];
              ++dst;
            }
          }
          wp[size_t(j)] = dst;
        }
      }
      // 3) Box rows [mg_eff+m_a .. m_tot-1] in strictly ascending row order
      for (int32_t k = 0; k < mb_eff; ++k) {
        const int32_t j = box_cols[size_t(k)];
        const idx dst = wp[size_t(j)]++;
        A_comb.i[size_t(dst)] = mg_eff + m_a + k;
        A_comb.x[size_t(dst)] = 1.0;
      }
    } else {
      std::vector<Triplet> atrips;
      size_t est_nnz = size_t(mb_eff);
      if (m_a > 0 && Ap) est_nnz += size_t(Ap[n]);
      if (mg_eff > 0) est_nnz += gr_col.size();
      atrips.reserve(est_nnz);
      for (int32_t k = 0; k < mg_eff; ++k) {
        const int32_t r = merged_g[size_t(k)].rep_row;
        for (int32_t p = gr_ptr[size_t(r)]; p < gr_ptr[size_t(r) + 1]; ++p)
          atrips.push_back({k, gr_col[size_t(p)], gr_val[size_t(p)]});
      }
      if (m_a > 0 && Ap) {
        for (int32_t j = 0; j < n; ++j)
          for (int32_t k = Ap[j]; k < Ap[j + 1]; ++k)
            if (Ax[k] != 0.0) atrips.push_back({mg_eff + Ai[k], j, Ax[k]});
      }
      for (int32_t k = 0; k < mb_eff; ++k)
        atrips.push_back({mg_eff + m_a + k, box_cols[size_t(k)], 1.0});
      A_comb = qc::sp::from_triplets(m_tot, n, std::move(atrips));
    }
    PipmResult r = qc::sp::solve_qp_pipm(P_u, qv, A_comb, l_comb, u_comb, s);
    const double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (out_x && r.x.size() == size_t(n)) std::memcpy(out_x, r.x.data(), size_t(n) * sizeof(double));
    if (out_z && m_g > 0) {
      std::memset(out_z, 0, size_t(m_g) * sizeof(double));
      for (int32_t k = 0; k < mg_eff; ++k) {
        const double yk = r.y[size_t(k)];
        const auto& mr = merged_g[size_t(k)];
        if (yk > 0.0 && mr.u_orig >= 0) out_z[mr.u_orig] = yk;
        else if (yk < 0.0 && mr.l_orig >= 0) out_z[mr.l_orig] = -yk;
      }
    }
    if (out_y && m_a > 0) {
      for (int32_t i = 0; i < m_a; ++i) out_y[i] = r.y[size_t(mg_eff + i)];
    }
    if (out_z_box && (lb || ub)) {
      std::memset(out_z_box, 0, size_t(n) * sizeof(double));
      for (int32_t k = 0; k < mb_eff; ++k) {
        out_z_box[box_cols[size_t(k)]] = r.y[size_t(mg_eff + m_a + k)];
      }
    }
    fill_result(r, el_ms, out_res);
    return map_status(r.status);
  } catch (...) {
    const double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_res) {
      std::memset(out_res, 0, sizeof(*out_res));
      out_res->status = CORE24_NUMERICAL_FAILURE;
      out_res->numerical_failure = 1;
      out_res->elapsed_ms = el_ms;
    }
    return CORE24_NUMERICAL_FAILURE;
  }
}

}  // extern "C"
