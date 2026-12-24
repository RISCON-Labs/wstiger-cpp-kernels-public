// SPDX-License-Identifier: MIT OR Apache-2.0
// Zero-dependency C-ABI for RISCON Labs Core 24 Sparse Proximal Interior-Point QP Solver (v6).
#ifndef RISCON_CORE24_QP_CAPI_H
#define RISCON_CORE24_QP_CAPI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum Core24Status {
  CORE24_SOLVED = 0,
  CORE24_PRIMAL_INFEASIBLE = 1,
  CORE24_DUAL_INFEASIBLE = 2,
  CORE24_NONCONVEX = 3,
  CORE24_MAX_ITERS = 4,
  CORE24_NUMERICAL_FAILURE = 5,
  CORE24_INVALID_INPUT = 6
} Core24Status;

typedef struct Core24Settings {
  double tol_primal;
  double tol_dual;
  double tol_gap;
  double tol_rel;
  double inf_bound;
  double time_limit_s;
  double psd_rel_tol;
  int32_t max_iter;
  int32_t max_mcc;
  int32_t kkt_refine_steps;
  int32_t ruiz_iters;
  int32_t polish;
  int32_t ordering;  // 0=Natural, 1=Rcm, 2=MinDegree, 3=Amd
  int32_t strategy;  // 0=fast then robust on failure, 1=fast only, 2=robust only
} Core24Settings;

typedef struct Core24Result {
  int32_t status;
  int32_t converged;
  int32_t nonconvex;
  int32_t numerical_failure;
  int32_t iters;
  double elapsed_ms;
  double primal_res;
  double dual_res;
  double duality_gap;
  double rel_primal_res;
  double rel_dual_res;
  double obj;
  double mu;
  int64_t kkt_n;
  int64_t L_nnz;
} Core24Result;

void core24_default_settings(Core24Settings* s);

// Unified OSQP/PIQP-style CSC interface:
//   min  0.5 x' P x + q' x   s.t.  l <= A x <= u
// P may be full symmetric or upper-triangular CSC (upper triangle is extracted & symmetrized if needed).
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
    Core24Result* out_res);

// Native qpsolvers interface:
//   min  0.5 x' P x + q' x
//   s.t. G x <= h,  A x == b,  lb <= x <= ub
// Any of (G,h), (A,b), lb, ub may be NULL (with m_g=0, m_a=0, has_lb=0, has_ub=0).
// Anti-parallel inequality pairs (+g'x <= u, -g'x <= -l) are merged in O(nnz(G)) with exact dual recovery.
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
    double* out_z,      // length m_g (if m_g > 0)
    double* out_y,      // length m_a (if m_a > 0)
    double* out_z_box,  // length n (if lb != NULL || ub != NULL)
    Core24Result* out_res);

#ifdef __cplusplus
}
#endif

#endif  // RISCON_CORE24_QP_CAPI_H
