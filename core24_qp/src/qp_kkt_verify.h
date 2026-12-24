#ifndef QP_KKT_VERIFY_H
#define QP_KKT_VERIFY_H

#include <stddef.h>
#include <stdint.h>

#define QP_VFY_OK               0
#define QP_VFY_NULL_ARG         1
#define QP_VFY_BAD_DIM          2
#define QP_VFY_BAD_CSC          3
#define QP_VFY_BAD_BOUNDS       4
#define QP_VFY_NONFINITE        5
#define QP_VFY_PRIMAL_VIOL      6
#define QP_VFY_DUAL_SIGN_VIOL   7
#define QP_VFY_DUAL_STAT_VIOL   8
#define QP_VFY_GAP_VIOL         9

#define QP_VFY_MAX_N 100000
#define QP_VFY_MAX_M 500000

typedef struct {
    int32_t n;
    int32_t m;
    const int32_t *P_p;    /* len n+1 */
    const int32_t *P_i;    /* len P_p[n], upper triangle r <= c */
    const double  *P_x;    /* len P_p[n] */
    const double  *q;      /* len n */
    const int32_t *A_p;    /* len n+1 */
    const int32_t *A_i;    /* len A_p[n] */
    const double  *A_x;    /* len A_p[n] */
    const double  *l;      /* len m */
    const double  *u;      /* len m */
    double inf_bound;
} QpCscProblem;

typedef struct {
    double primal_res;
    double dual_res;
    double dual_sign_viol;
    double duality_gap;
    double obj;
} QpKktReport;

/*
 * Freestanding zero-libm C11 verifier for unscaled qpbenchmark KKT optimality:
 *   primal_res     <= tol_primal
 *   dual_sign_viol <= tol_dual
 *   dual_res       <= tol_dual
 *   duality_gap    <= tol_gap
 * Caller supplies scratch buffers Px[n], Aty[n], Ax[m] (zero heap allocation!).
 */
int32_t qp_kkt_verify(
    const QpCscProblem *prob,
    const double *x,
    const double *y,
    double tol_primal,
    double tol_dual,
    double tol_gap,
    double *scratch_Px,
    double *scratch_Aty,
    double *scratch_Ax,
    QpKktReport *out_report
);

#endif /* QP_KKT_VERIFY_H */
