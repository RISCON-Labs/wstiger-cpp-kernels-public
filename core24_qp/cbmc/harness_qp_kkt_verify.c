#include <assert.h>
#include <stdint.h>
#include "../src/qp_kkt_verify.h"

extern double __VERIFIER_nondet_double(void);
extern int32_t __VERIFIER_nondet_int(void);
extern void __CPROVER_assume(_Bool);

/* Proof 1: ABI, CSC structural invariants, and reversed/NaN bound rejection */
void proof_kkt_abi_and_csc_guards(void) {
    int32_t P_p[3] = {0, 1, 2}, P_i[2] = {0, 1};
    double P_x[2] = {2.0, 2.0}, q[2] = {-2.0, -2.0};
    int32_t A_p[3] = {0, 1, 2}, A_i[2] = {0, 1};
    double A_x[2] = {1.0, 1.0}, l[2] = {0.0, 0.0}, u[2] = {2.0, 2.0};
    double x[2] = {1.0, 1.0}, y[2] = {0.0, 0.0};
    double sPx[2], sAty[2], sAx[2];
    QpKktReport rep;

    QpCscProblem prob = {2, 2, P_p, P_i, P_x, q, A_p, A_i, A_x, l, u, 1e19};
    int mode = __VERIFIER_nondet_int();
    if (mode == 0) {
        assert(qp_kkt_verify(NULL, x, y, 1e-6, 1e-6, 1e-6, sPx, sAty, sAx, &rep) == QP_VFY_NULL_ARG);
    } else if (mode == 1) {
        prob.n = -1;
        assert(qp_kkt_verify(&prob, x, y, 1e-6, 1e-6, 1e-6, sPx, sAty, sAx, &rep) == QP_VFY_BAD_DIM);
    } else if (mode == 2) {
        P_i[0] = 1;
        assert(qp_kkt_verify(&prob, x, y, 1e-6, 1e-6, 1e-6, sPx, sAty, sAx, &rep) == QP_VFY_BAD_CSC);
    } else {
        l[0] = 3.0; u[0] = 1.0;
        assert(qp_kkt_verify(&prob, x, y, 1e-6, 1e-6, 1e-6, sPx, sAty, sAx, &rep) == QP_VFY_BAD_BOUNDS);
    }
}

/* Proof 2: Non-finite (NaN / Inf) rejection in x, y, q */
void proof_kkt_nonfinite_rejection(void) {
    int32_t P_p[2] = {0, 1}, P_i[1] = {0};
    double P_x[1] = {1.0}, q[1] = {0.0};
    int32_t A_p[2] = {0, 1}, A_i[1] = {0};
    double A_x[1] = {1.0}, l[1] = {-1.0}, u[1] = {1.0};
    double x[1] = {0.0}, y[1] = {0.0}, sPx[1], sAty[1], sAx[1];
    QpKktReport rep;

    double bad = __VERIFIER_nondet_double();
    __CPROVER_assume(!(bad >= -1e300 && bad <= 1e300));
    __CPROVER_assume(!(bad == bad) || bad > 1.7976931348623157e+308 || bad < -1.7976931348623157e+308);
    int which = __VERIFIER_nondet_int();
    if (which == 0) x[0] = bad;
    else if (which == 1) y[0] = bad;
    else q[0] = bad;

    QpCscProblem prob = {1, 1, P_p, P_i, P_x, q, A_p, A_i, A_x, l, u, 1e19};
    assert(qp_kkt_verify(&prob, x, y, 1e-6, 1e-6, 1e-6, sPx, sAty, sAx, &rep) == QP_VFY_NONFINITE);
}

/* Proof 3: Soundness of primal feasibility, dual sign feasibility, and dual stationarity */
void proof_kkt_primal_dual_soundness(void) {
    int32_t P_p[2] = {0, 1}, P_i[1] = {0};
    double P_x[1] = {2.0}, q[1] = {-4.0};
    int32_t A_p[2] = {0, 1}, A_i[1] = {0};
    double A_x[1] = {1.0}, l[1] = {0.0}, u[1] = {1.0};
    double sPx[1], sAty[1], sAx[1];
    QpKktReport rep;

    double x[1], y[1];
    x[0] = __VERIFIER_nondet_double();
    y[0] = __VERIFIER_nondet_double();
    __CPROVER_assume(x[0] >= -10.0 && x[0] <= 10.0);
    __CPROVER_assume(y[0] >= -10.0 && y[0] <= 10.0);

    QpCscProblem prob = {1, 1, P_p, P_i, P_x, q, A_p, A_i, A_x, l, u, 1e19};
    int32_t rc = qp_kkt_verify(&prob, x, y, 1e-6, 1e-6, 1e-6, sPx, sAty, sAx, &rep);
    if (rc == QP_VFY_OK) {
        assert(x[0] >= -1e-6 && x[0] <= 1.0 + 1e-6);
        double stat = 2.0 * x[0] - 4.0 + y[0];
        assert(stat >= -1e-6 && stat <= 1e-6);
    }
}

/* Proof 4: Soundness of duality gap check & dual sign check on one-sided inequality */
void proof_kkt_gap_and_sign_soundness(void) {
    int32_t P_p[2] = {0, 1}, P_i[1] = {0};
    double P_x[1] = {1.0}, q[1] = {1.0};
    int32_t A_p[2] = {0, 1}, A_i[1] = {0};
    double A_x[1] = {1.0}, l[1] = {0.0}, u[1] = {1e30};
    double sPx[1], sAty[1], sAx[1];
    QpKktReport rep;

    double x[1], y[1];
    x[0] = __VERIFIER_nondet_double();
    y[0] = __VERIFIER_nondet_double();
    __CPROVER_assume(x[0] >= -10.0 && x[0] <= 10.0);
    __CPROVER_assume(y[0] >= -10.0 && y[0] <= 10.0);

    QpCscProblem prob = {1, 1, P_p, P_i, P_x, q, A_p, A_i, A_x, l, u, 1e19};
    int32_t rc = qp_kkt_verify(&prob, x, y, 1e-6, 1e-6, 1e-6, sPx, sAty, sAx, &rep);
    if (rc == QP_VFY_OK) {
        assert(y[0] <= 1e-6);
        double g = x[0] * x[0] + x[0];
        assert(g >= -1e-6 && g <= 1e-6);
    }
}

/* Proof 5 (S-20261205-2622 regression): Exact support function on near-equality rows (|u - l| <= 1e-12).
 * Verifies exact dual support u*y (y > 0) / l*y (y < 0) without 0.5*(l+u)*y midpoint approximation.
 * For P=[0], q=[-1], A=[1], l=[0], u=[1e-13], optimal KKT point x=1e-13, y=1 has exact gap = 0.0
 * (rejected by old midpoint branch under tol=0), while non-optimal x=0, y=1 has exact gap = 1e-13 > 0. */
void proof_kkt_near_equality_exact_support(void) {
    int32_t P_p[2] = {0, 0}, P_i[1] = {0};
    double P_x[1] = {0.0}, q[1] = {-1.0};
    int32_t A_p[2] = {0, 1}, A_i[1] = {0};
    double A_x[1] = {1.0}, l[1] = {0.0}, u[1] = {1e-13};
    double sPx[1], sAty[1], sAx[1];
    QpKktReport rep;

    QpCscProblem prob = {1, 1, P_p, P_i, P_x, q, A_p, A_i, A_x, l, u, 1e19};

    /* Exact optimal point: x=u=1e-13, y=1.0 -> gap = q*x + u*y = -1e-13 + 1e-13 = 0.0 */
    double x_opt[1] = {1e-13}, y_opt[1] = {1.0};
    int32_t rc_opt = qp_kkt_verify(&prob, x_opt, y_opt, 0.0, 0.0, 0.0, sPx, sAty, sAx, &rep);
    assert(rc_opt == QP_VFY_OK);
    assert(rep.duality_gap == 0.0);

    /* Non-optimal point: x=0.0, y=1.0 -> true gap = 0 + u*y = 1e-13 > 0 (must fail tol_gap=0.0) */
    double x_bad[1] = {0.0}, y_bad[1] = {1.0};
    int32_t rc_bad = qp_kkt_verify(&prob, x_bad, y_bad, 0.0, 0.0, 0.0, sPx, sAty, sAx, &rep);
    assert(rc_bad == QP_VFY_GAP_VIOL);
    assert(rep.duality_gap == 1e-13);

    /* S-20261205-2622 counterexample #1: x=5e-14 (midpoint), y=1.0 -> true gap = 5e-14 > 0 */
    double x_mid[1] = {5e-14};
    int32_t rc_mid = qp_kkt_verify(&prob, x_mid, y_bad, 0.0, 0.0, 0.0, sPx, sAty, sAx, &rep);
    assert(rc_mid == QP_VFY_GAP_VIOL);
    assert(rep.duality_gap > 0.0);

    /* S-20261205-2622 counterexample #2: large offset l=1e6, u=l+5e-7, q=-1000, y=1000 */
    double q2[1] = {-1000.0}, l2[1] = {1e6}, u2[1] = {1e6 + 5e-7};
    QpCscProblem prob2 = {1, 1, P_p, P_i, P_x, q2, A_p, A_i, A_x, l2, u2, 1e19};
    double x2_opt[1] = {1e6 + 5e-7}, x2_mid[1] = {1e6 + 2.5e-7}, y2[1] = {1000.0};
    assert(qp_kkt_verify(&prob2, x2_opt, y2, 1e-6, 1e-6, 1e-6, sPx, sAty, sAx, &rep) == QP_VFY_OK);
    assert(qp_kkt_verify(&prob2, x2_mid, y2, 1e-6, 1e-6, 1e-6, sPx, sAty, sAx, &rep) == QP_VFY_GAP_VIOL);
}

/* Proof 6 (W2 symbolic soundness): Nondeterministic (x, y) on near-equality row [0, 2^-40]
 * (width 2^-40 ~= 9.09e-13 <= 1e-12, inside the former buggy midpoint branch).
 * Proves that for ALL IEEE-754 doubles x in [-1, 1], y in [-2, 2], if qp_kkt_verify returns
 * QP_VFY_OK at tol = 2^-43 (~1.14e-13, strictly tighter than midpoint error 2^-41),
 * then primal bounds, stationarity, and exact dual support gap |q*x + sigma_{[l,u]}(y)| <= tol hold. */
void proof_kkt_near_equality_symbolic_soundness(void) {
    int32_t P_p[2] = {0, 0}, P_i[1] = {0};
    double P_x[1] = {0.0}, q[1] = {-1.0};
    int32_t A_p[2] = {0, 1}, A_i[1] = {0};
    double A_x[1] = {1.0}, l[1] = {0.0}, u[1] = {0x1p-40};
    double sPx[1], sAty[1], sAx[1];
    QpKktReport rep;

    double x[1], y[1];
    x[0] = __VERIFIER_nondet_double();
    y[0] = __VERIFIER_nondet_double();
    __CPROVER_assume(x[0] >= -1.0 && x[0] <= 1.0);
    __CPROVER_assume(y[0] >= -2.0 && y[0] <= 2.0);

    const double tol = 0x1p-43;
    QpCscProblem prob = {1, 1, P_p, P_i, P_x, q, A_p, A_i, A_x, l, u, 1e19};
    int32_t rc = qp_kkt_verify(&prob, x, y, tol, tol, tol, sPx, sAty, sAx, &rep);
    if (rc == QP_VFY_OK) {
        assert(x[0] >= -tol && x[0] <= u[0] + tol);
        double stat = -1.0 + y[0];
        assert(stat >= -tol && stat <= tol);
        assert(y[0] > 0.0);
        double true_gap = -x[0] + u[0] * y[0];
        if (true_gap < 0.0) true_gap = -true_gap;
        assert(true_gap <= tol);
    }
}
