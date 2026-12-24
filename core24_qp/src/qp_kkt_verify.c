#include "qp_kkt_verify.h"
#include <string.h>

static int d_isfinite(double v) {
    uint64_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    return ((bits >> 52u) & 0x7FFu) != 0x7FFu;
}

static int d_isnan(double v) {
    return !(v == v);
}

static double d_abs(double v) {
    return (v < 0.0) ? -v : v;
}

static double d_max2(double a, double b) {
    return (a > b) ? a : b;
}

static void neumaier_add(double *s, double *c, double term) {
    if (*s == 0.0) {
        *s = term;
        return;
    }
    double t = (*s) + term;
    if (d_abs(*s) >= d_abs(term)) {
        *c += ((*s) - t) + term;
    } else {
        *c += (term - t) + (*s);
    }
    *s = t;
}

static int validate_csc_c(int32_t m, int32_t n, const int32_t *p, const int32_t *idx_arr,
                          const double *val, int upper_tri) {
    if (m < 0 || n < 0) return QP_VFY_BAD_DIM;
    if (upper_tri && m != n) return QP_VFY_BAD_CSC;
    if (!p) return QP_VFY_NULL_ARG;
    if (p[0] != 0) return QP_VFY_BAD_CSC;
    for (int32_t j = 0; j < n; j++) {
        int32_t c0 = p[j];
        int32_t c1 = p[j + 1];
        if (c0 < 0 || c1 < c0) return QP_VFY_BAD_CSC;
        int32_t prev = -1;
        for (int32_t k = c0; k < c1; k++) {
            if (!idx_arr || !val) return QP_VFY_NULL_ARG;
            int32_t r = idx_arr[k];
            if (r < 0 || r >= m || r <= prev) return QP_VFY_BAD_CSC;
            if (upper_tri && r > j) return QP_VFY_BAD_CSC;
            if (!d_isfinite(val[k])) return QP_VFY_NONFINITE;
            prev = r;
        }
    }
    return QP_VFY_OK;
}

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
) {
    if (!prob || !out_report) return QP_VFY_NULL_ARG;
    out_report->primal_res = 0.0;
    out_report->dual_res = 0.0;
    out_report->dual_sign_viol = 0.0;
    out_report->duality_gap = 0.0;
    out_report->obj = 0.0;

    if (prob->n < 0 || prob->n > QP_VFY_MAX_N || prob->m < 0 || prob->m > QP_VFY_MAX_M)
        return QP_VFY_BAD_DIM;
    if (!d_isfinite(tol_primal) || tol_primal < 0.0 ||
        !d_isfinite(tol_dual) || tol_dual < 0.0 ||
        !d_isfinite(tol_gap) || tol_gap < 0.0 ||
        !d_isfinite(prob->inf_bound) || prob->inf_bound <= 0.0)
        return QP_VFY_NONFINITE;

    int32_t n = prob->n;
    int32_t m = prob->m;
    if (n > 0 && (!prob->q || !x || !scratch_Px || !scratch_Aty)) return QP_VFY_NULL_ARG;
    if (m > 0 && (!prob->l || !prob->u || !y || !scratch_Ax)) return QP_VFY_NULL_ARG;

    int rc = validate_csc_c(n, n, prob->P_p, prob->P_i, prob->P_x, 1);
    if (rc != QP_VFY_OK) return rc;
    rc = validate_csc_c(m, n, prob->A_p, prob->A_i, prob->A_x, 0);
    if (rc != QP_VFY_OK) return rc;

    for (int32_t j = 0; j < n; j++) {
        if (!d_isfinite(prob->q[j]) || !d_isfinite(x[j])) return QP_VFY_NONFINITE;
        scratch_Px[j] = 0.0;
        scratch_Aty[j] = 0.0;
    }
    for (int32_t i = 0; i < m; i++) {
        if (d_isnan(prob->l[i]) || d_isnan(prob->u[i]) || prob->l[i] > prob->u[i])
            return QP_VFY_BAD_BOUNDS;
        if (!d_isfinite(y[i])) return QP_VFY_NONFINITE;
        scratch_Ax[i] = 0.0;
    }

    /* Px = P * x (symmetric upper triangle) with zero-allocation Neumaier compensation
       reusing scratch_Aty[0..n-1] temporarily as the Px compensation buffer to prevent
       1-ULP FP64 Px accumulation error on large |x^T P x| problems. */
    for (int32_t j = 0; j < n; j++) {
        double xj = x[j];
        int32_t c0 = prob->P_p[j];
        int32_t c1 = prob->P_p[j + 1];
        for (int32_t k = c0; k < c1; k++) {
            int32_t r = prob->P_i[k];
            double v = prob->P_x[k];
            neumaier_add(&scratch_Px[r], &scratch_Aty[r], v * xj);
            if (r != j) {
                neumaier_add(&scratch_Px[j], &scratch_Aty[j], v * x[r]);
            }
        }
    }
    for (int32_t j = 0; j < n; j++) {
        if (scratch_Aty[j] != 0.0) scratch_Px[j] += scratch_Aty[j];
        scratch_Aty[j] = 0.0;
    }

    /* Ax = A * x and Neumaier-compensated Aty = A^T * y */
    for (int32_t j = 0; j < n; j++) {
        double xj = x[j];
        double aty_s = 0.0, aty_c = 0.0;
        int32_t c0 = prob->A_p[j];
        int32_t c1 = prob->A_p[j + 1];
        for (int32_t k = c0; k < c1; k++) {
            int32_t r = prob->A_i[k];
            double v = prob->A_x[k];
            scratch_Ax[r] += v * xj;
            neumaier_add(&aty_s, &aty_c, v * y[r]);
        }
        scratch_Aty[j] = (aty_c != 0.0) ? (aty_s + aty_c) : aty_s;
    }

    double rp = 0.0;
    double sign_viol = 0.0;
    double bnd_s = 0.0, bnd_c = 0.0;
    for (int32_t i = 0; i < m; i++) {
        double axi = scratch_Ax[i];
        double li = prob->l[i];
        double ui = prob->u[i];
        double yi = y[i];
        if (!d_isfinite(axi)) return QP_VFY_NONFINITE;

        int has_l = (li > -prob->inf_bound);
        int has_u = (ui < prob->inf_bound);
        if (has_l) rp = d_max2(rp, li - axi);
        if (has_u) rp = d_max2(rp, axi - ui);

        if (!has_u && yi > 0.0) sign_viol = d_max2(sign_viol, yi);
        if (!has_l && yi < 0.0) sign_viol = d_max2(sign_viol, -yi);

        if (has_u && yi > 0.0) neumaier_add(&bnd_s, &bnd_c, ui * yi);
        if (has_l && yi < 0.0) neumaier_add(&bnd_s, &bnd_c, li * yi);
    }

    double rd = 0.0;
    double xPx_s = 0.0, xPx_c = 0.0;
    double qx_s = 0.0, qx_c = 0.0;
    for (int32_t j = 0; j < n; j++) {
        if (!d_isfinite(scratch_Px[j]) || !d_isfinite(scratch_Aty[j])) return QP_VFY_NONFINITE;
        double rj = scratch_Px[j] + prob->q[j] + scratch_Aty[j];
        if (!d_isfinite(rj)) return QP_VFY_NONFINITE;
        rd = d_max2(rd, d_abs(rj));
        neumaier_add(&xPx_s, &xPx_c, x[j] * scratch_Px[j]);
        neumaier_add(&qx_s, &qx_c, prob->q[j] * x[j]);
    }

    double xPx = (xPx_c != 0.0) ? (xPx_s + xPx_c) : xPx_s;
    double qx = (qx_c != 0.0) ? (qx_s + qx_c) : qx_s;
    double bnd_term = (bnd_c != 0.0) ? (bnd_s + bnd_c) : bnd_s;
    double obj = 0.5 * xPx + qx;
    /* Sterbenz-ordered 3-term Neumaier sum preserves full 53-bit cancellation when |obj| ~ 1e8,
       consistent with 53-bit FP64 products (avoids exposing false product-rounding tails on |xPx| ~ 1e11). */
    double t0 = xPx, t1 = qx, t2 = bnd_term, tmp;
    if (d_abs(t0) < d_abs(t1)) { tmp = t0; t0 = t1; t1 = tmp; }
    if (d_abs(t1) < d_abs(t2)) { tmp = t1; t1 = t2; t2 = tmp; }
    if (d_abs(t0) < d_abs(t1)) { tmp = t0; t0 = t1; t1 = tmp; }
    double gs = t0 + t1;
    double gc = (t0 - gs) + t1;
    double gs2 = gs + t2;
    gc += (d_abs(gs) >= d_abs(t2)) ? ((gs - gs2) + t2) : ((t2 - gs2) + gs);
    double gap = d_abs(gs2 + gc);
    if (!d_isfinite(obj) || !d_isfinite(gap)) return QP_VFY_NONFINITE;

    out_report->primal_res = rp;
    out_report->dual_res = rd;
    out_report->dual_sign_viol = sign_viol;
    out_report->duality_gap = gap;
    out_report->obj = obj;

    if (rp > tol_primal) return QP_VFY_PRIMAL_VIOL;
    if (sign_viol > tol_dual) return QP_VFY_DUAL_SIGN_VIOL;
    if (rd > tol_dual) return QP_VFY_DUAL_STAT_VIOL;
    if (gap > tol_gap) return QP_VFY_GAP_VIOL;
    return QP_VFY_OK;
}
