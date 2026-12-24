// core24_finish.h: exact-residual finishing stage (v6.15). See core24_finish.cpp.
#ifndef RISCON_CORE24_FINISH_H
#define RISCON_CORE24_FINISH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Core24Finisher Core24Finisher;

// Copies the problem and the starting point, and repairs residual entries above the tolerance.
// time_limit_s: seconds; 0 or less means no limit. z, y, z_box, lb and ub may be NULL. A NULL Pp
// means P = 0. h and ub may contain +inf, and lb -inf. Returns NULL on invalid input: other
// non-finite values, magnitudes above 1e60, malformed columns, or a missing array.
Core24Finisher* core24_finish_open(
    int32_t n, const int32_t* Pp, const int32_t* Pi, const double* Px, const double* q,
    int32_t m_g, const int32_t* Gp, const int32_t* Gi, const double* Gx, const double* h,
    int32_t m_a, const int32_t* Ap, const int32_t* Ai, const double* Ax, const double* b,
    const double* lb, const double* ub, double tol_primal, double tol_dual, double tol_gap,
    double time_limit_s, const double* x, const double* z, const double* y, const double* z_box);

// Writes a finished point. Variant 0 is the default; other values give other points that satisfy
// the same exact tolerances. out_metrics (length 4): primal residual, dual residual, gap (all in
// double-double arithmetic) and the largest ratio to its tolerance. Returns 1 when that ratio is
// below 1, else 0.
int32_t core24_finish_variant(Core24Finisher* c, int32_t variant, double time_limit_s,
                              double* x, double* z, double* y, double* z_box, double* out_metrics);

void core24_finish_close(Core24Finisher* c);

#ifdef __cplusplus
}
#endif

#endif  // RISCON_CORE24_FINISH_H
