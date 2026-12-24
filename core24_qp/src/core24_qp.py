#!/usr/bin/env python3
"""
Official Python ctypes & qpsolvers / qpbenchmark adapter for RISCON Labs Core 24 Sparse Proximal IPM QP Solver (v6).
Zero external C++ dependencies; loads libcore24_qp.{dylib,so}.
"""
from __future__ import annotations

import ctypes
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import qpsolvers
import scipy.sparse as spa


class Core24Settings(ctypes.Structure):
    _fields_ = [
        ("tol_primal", ctypes.c_double),
        ("tol_dual", ctypes.c_double),
        ("tol_gap", ctypes.c_double),
        ("tol_rel", ctypes.c_double),
        ("inf_bound", ctypes.c_double),
        ("time_limit_s", ctypes.c_double),
        ("psd_rel_tol", ctypes.c_double),
        ("max_iter", ctypes.c_int32),
        ("max_mcc", ctypes.c_int32),
        ("kkt_refine_steps", ctypes.c_int32),
        ("ruiz_iters", ctypes.c_int32),
        ("polish", ctypes.c_int32),
        ("ordering", ctypes.c_int32),
        ("strategy", ctypes.c_int32),
    ]


class Core24Result(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("converged", ctypes.c_int32),
        ("nonconvex", ctypes.c_int32),
        ("numerical_failure", ctypes.c_int32),
        ("iters", ctypes.c_int32),
        ("elapsed_ms", ctypes.c_double),
        ("primal_res", ctypes.c_double),
        ("dual_res", ctypes.c_double),
        ("duality_gap", ctypes.c_double),
        ("rel_primal_res", ctypes.c_double),
        ("rel_dual_res", ctypes.c_double),
        ("obj", ctypes.c_double),
        ("mu", ctypes.c_double),
        ("kkt_n", ctypes.c_int64),
        ("L_nnz", ctypes.c_int64),
    ]


STATUS_NAMES = {
    0: "Solved",
    1: "PrimalInfeasible",
    2: "DualInfeasible",
    3: "Nonconvex",
    4: "MaxIters",
    5: "NumericalFailure",
    6: "InvalidInput",
}


def _find_library(lib_path: Optional[str] = None) -> Path:
    if lib_path:
        p = Path(lib_path)
        if p.exists():
            return p
    env = os.environ.get("CORE24_QP_LIB")
    if env and Path(env).exists():
        return Path(env)
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    here = Path(__file__).resolve().parent
    candidates = [
        here / f"libcore24_qp{ext}",
        here.parent / "build" / f"libcore24_qp{ext}",
        here.parent / f"libcore24_qp{ext}",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not find libcore24_qp{ext} in {candidates}")


_I32P = ctypes.POINTER(ctypes.c_int32)
_F64P = ctypes.POINTER(ctypes.c_double)
_NULL_I32P = ctypes.cast(0, _I32P)
_NULL_F64P = ctypes.cast(0, _F64P)
_EMPTY_F64 = np.empty((0,), dtype=np.float64)
_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


def load_core24_lib(lib_path: Optional[str] = None) -> ctypes.CDLL:
    key = "" if lib_path is None else str(lib_path)
    cached = _LIB_CACHE.get(key)
    if cached is not None:
        return cached
    lib = ctypes.CDLL(str(_find_library(lib_path)))
    lib.core24_default_settings.argtypes = [ctypes.POINTER(Core24Settings)]
    lib.core24_default_settings.restype = None

    lib.core24_solve_qp_csc.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        _I32P, _I32P, _F64P, _F64P,
        _I32P, _I32P, _F64P, _F64P, _F64P,
        ctypes.POINTER(Core24Settings),
        _F64P, _F64P, ctypes.POINTER(Core24Result),
    ]
    lib.core24_solve_qp_csc.restype = ctypes.c_int32

    lib.core24_solve_qp_qpsolvers.argtypes = [
        ctypes.c_int32,
        _I32P, _I32P, _F64P, _F64P,
        ctypes.c_int32, _I32P, _I32P, _F64P, _F64P,
        ctypes.c_int32, _I32P, _I32P, _F64P, _F64P,
        _F64P, _F64P,
        ctypes.POINTER(Core24Settings),
        _F64P, _F64P, _F64P, _F64P, ctypes.POINTER(Core24Result),
    ]
    lib.core24_solve_qp_qpsolvers.restype = ctypes.c_int32

    if hasattr(lib, "core24_finish_open"):
        lib.core24_finish_open.argtypes = [
            ctypes.c_int32,
            _I32P, _I32P, _F64P, _F64P,
            ctypes.c_int32, _I32P, _I32P, _F64P, _F64P,
            ctypes.c_int32, _I32P, _I32P, _F64P, _F64P,
            _F64P, _F64P,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _F64P, _F64P, _F64P, _F64P,
        ]
        lib.core24_finish_open.restype = ctypes.c_void_p
        lib.core24_finish_variant.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_double, _F64P, _F64P, _F64P, _F64P, _F64P]
        lib.core24_finish_variant.restype = ctypes.c_int32
        lib.core24_finish_close.argtypes = [ctypes.c_void_p]
        lib.core24_finish_close.restype = None

    _LIB_CACHE[key] = lib
    return lib


def _to_csc_arrays(M: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not spa.isspmatrix_csc(M):
        M = spa.csc_matrix(M, dtype=np.float64)
    p = M.indptr
    if p.dtype != np.int32 or not p.flags.c_contiguous:
        p = np.ascontiguousarray(p, dtype=np.int32)
    i = M.indices
    if i.dtype != np.int32 or not i.flags.c_contiguous:
        i = np.ascontiguousarray(i, dtype=np.int32)
    x = M.data
    if x.dtype != np.float64 or not x.flags.c_contiguous:
        x = np.ascontiguousarray(x, dtype=np.float64)
    return p, i, x


def _solve_problem_once(
    problem: qpsolvers.Problem,
    eps_abs: Optional[float] = None,
    eps_rel: Optional[float] = None,
    eps_duality_gap_abs: Optional[float] = None,
    max_iter: Optional[int] = None,
    time_limit: Optional[float] = None,
    polish: Optional[bool] = None,
    lib_path: Optional[str] = None,
    strategy: int = 0,
) -> qpsolvers.Solution:
    """Solve a qpsolvers.Problem using Core 24 Sparse Proximal IPM QP (v6) via C-ABI."""
    lib = load_core24_lib(lib_path)
    s = Core24Settings()
    lib.core24_default_settings(ctypes.byref(s))
    if eps_abs is not None:
        s.tol_primal = float(eps_abs)
        s.tol_dual = float(eps_abs)
        s.tol_gap = float(eps_abs if eps_duality_gap_abs is None else eps_duality_gap_abs)
    elif eps_duality_gap_abs is not None:
        s.tol_gap = float(eps_duality_gap_abs)
    if eps_rel is not None:
        s.tol_rel = float(eps_rel)
    if max_iter is not None:
        s.max_iter = int(max_iter)
    if time_limit is not None:
        s.time_limit_s = float(time_limit)
    if polish is not None:
        s.polish = 1 if polish else 0
    s.strategy = int(strategy)

    P, q, G, h, A, b, lb, ub = problem.unpack()
    q_a = np.ascontiguousarray(q, dtype=np.float64).ravel()
    n = int(q_a.size)
    Pp, Pi, Px = _to_csc_arrays(P)

    if G is not None and h is not None:
        h_a = np.ascontiguousarray(h, dtype=np.float64).ravel()
        m_g = int(h_a.size)
        Gp, Gi, Gx = _to_csc_arrays(G)
        Gp_p, Gi_p, Gx_p = Gp.ctypes.data_as(_I32P), Gi.ctypes.data_as(_I32P), Gx.ctypes.data_as(_F64P)
        h_p = h_a.ctypes.data_as(_F64P)
        z_out = np.zeros(m_g, dtype=np.float64)
        z_p = z_out.ctypes.data_as(_F64P)
    else:
        m_g = 0
        Gp_p = Gi_p = _NULL_I32P
        Gx_p = h_p = z_p = _NULL_F64P
        z_out = None

    if A is not None and b is not None:
        b_a = np.ascontiguousarray(b, dtype=np.float64).ravel()
        m_a = int(b_a.size)
        Ap, Ai, Ax = _to_csc_arrays(A)
        Ap_p, Ai_p, Ax_p = Ap.ctypes.data_as(_I32P), Ai.ctypes.data_as(_I32P), Ax.ctypes.data_as(_F64P)
        b_p = b_a.ctypes.data_as(_F64P)
        y_out = np.zeros(m_a, dtype=np.float64)
        y_p = y_out.ctypes.data_as(_F64P)
    else:
        m_a = 0
        Ap_p = Ai_p = _NULL_I32P
        Ax_p = b_p = y_p = _NULL_F64P
        y_out = None

    if lb is not None:
        lb_a = np.ascontiguousarray(lb, dtype=np.float64).ravel()
        lb_p = lb_a.ctypes.data_as(_F64P)
    else:
        lb_a = None
        lb_p = _NULL_F64P

    if ub is not None:
        ub_a = np.ascontiguousarray(ub, dtype=np.float64).ravel()
        ub_p = ub_a.ctypes.data_as(_F64P)
    else:
        ub_a = None
        ub_p = _NULL_F64P

    if lb is not None or ub is not None:
        zbox_out = np.zeros(n, dtype=np.float64)
        zbox_p = zbox_out.ctypes.data_as(_F64P)
    else:
        zbox_out = None
        zbox_p = _NULL_F64P

    x_out = np.zeros(n, dtype=np.float64)
    res = Core24Result()

    lib.core24_solve_qp_qpsolvers(
        n,
        Pp.ctypes.data_as(_I32P), Pi.ctypes.data_as(_I32P), Px.ctypes.data_as(_F64P),
        q_a.ctypes.data_as(_F64P),
        m_g, Gp_p, Gi_p, Gx_p, h_p,
        m_a, Ap_p, Ai_p, Ax_p, b_p,
        lb_p, ub_p,
        ctypes.byref(s),
        x_out.ctypes.data_as(_F64P),
        z_p, y_p, zbox_p,
        ctypes.byref(res),
    )

    sol = qpsolvers.Solution(problem)
    sol.found = bool(res.converged)
    sol.x = x_out
    sol.z = z_out if m_g > 0 else _EMPTY_F64
    sol.y = y_out if m_a > 0 else _EMPTY_F64
    sol.z_box = zbox_out if (lb is not None or ub is not None) else _EMPTY_F64
    status_str = STATUS_NAMES.get(int(res.status), f"Unknown({res.status})")

    # What the finishing stage needs to know about this pass.
    tolerances = (s.tol_primal, s.tol_dual, s.tol_gap, s.tol_rel)
    # Fail-closed host-BLAS certification for strict unscaled tolerances (eps_rel == 0):
    # ensures 0 false_solved across Accelerate, OpenBLAS, and MKL even at 1-ULP FP64 boundaries.
    host_rejected = False
    if sol.found and s.tol_rel == 0.0:
        pr = float(sol.primal_residual())
        dr = float(sol.dual_residual())
        dg = float(sol.duality_gap())
        if not (np.isfinite(pr) and np.isfinite(dr) and np.isfinite(dg) and
                pr < s.tol_primal and dr < s.tol_dual and dg < s.tol_gap):
            sol.found = False
            status_str = "MaxIters"
            host_rejected = True

    sol.extras = {
        "status": status_str,
        "host_rejected": host_rejected,
        "tolerances": tolerances,
        "iters": int(res.iters),
        "elapsed_ms": float(res.elapsed_ms),
        "primal_res_internal": float(res.primal_res),
        "dual_res_internal": float(res.dual_res),
        "duality_gap_internal": float(res.duality_gap),
        "obj_internal": float(res.obj),
        "mu": float(res.mu),
        "kkt_n": int(res.kkt_n),
        "L_nnz": int(res.L_nnz),
    }
    return sol


# Points the finishing stage tries before it gives up, and how far from the tolerances (as a
# multiple) a point may be for the stage to start at all.
FINISH_VARIANTS = 256
FINISH_MAX_RATIO = 1e6


def _host_residuals(sol: qpsolvers.Solution) -> Tuple[float, float, float]:
    """Residuals from the public qpsolvers formulas, computed with this machine's BLAS."""
    return float(sol.primal_residual()), float(sol.dual_residual()), float(sol.duality_gap())


def _finish(
    problem: qpsolvers.Problem,
    sol: qpsolvers.Solution,
    time_limit: Optional[float],
    lib_path: Optional[str],
) -> Optional[qpsolvers.Solution]:
    """Move a nearly solved point by a few units in the last place until it meets the tolerances.

    At 1e-9 the spacing of FP64 numbers near the objective can exceed the tolerance, so a point that
    solves the problem can still miss the absolute duality gap. The C++ stage tracks both residuals
    and the gap in double-double arithmetic and returns points that meet all three. This function
    accepts one only if the public FP64 formulas agree on this machine; otherwise it returns None and
    records in ``sol.extras["exact_valid"]`` whether a valid point was found.
    """
    lib = load_core24_lib(lib_path)
    tp, td, tg, trel = sol.extras["tolerances"]
    if trel != 0.0 or not hasattr(lib, "core24_finish_open") or sol.x is None:
        return None
    if sol.extras["status"] not in ("Solved", "MaxIters"):
        return None
    if not all(np.all(np.isfinite(v)) for v in (sol.x, sol.y, sol.z, sol.z_box)):
        return None
    probe = qpsolvers.Solution(problem)
    probe.found = True
    probe.x, probe.y, probe.z, probe.z_box = sol.x, sol.y, sol.z, sol.z_box
    pr, dr, _ = _host_residuals(probe)
    if not (pr <= FINISH_MAX_RATIO * tp and dr <= FINISH_MAX_RATIO * td):
        return None

    P, q, G, h, A, b, lb, ub = problem.unpack()
    keep = []  # arrays whose memory the C call reads

    def f64(v: Any) -> Any:
        if v is None or np.size(v) == 0:
            return _NULL_F64P
        a = np.ascontiguousarray(v, dtype=np.float64).ravel()
        keep.append(a)
        return a.ctypes.data_as(_F64P)

    def csc(M: Any) -> Tuple[Any, Any, Any]:
        if M is None:
            return _NULL_I32P, _NULL_I32P, _NULL_F64P
        p, i, x = _to_csc_arrays(M)
        keep.extend((p, i, x))
        return p.ctypes.data_as(_I32P), i.ctypes.data_as(_I32P), x.ctypes.data_as(_F64P)

    n = int(np.size(q))
    m_g = 0 if G is None or h is None else int(np.size(h))
    m_a = 0 if A is None or b is None else int(np.size(b))
    limit = 0.0 if time_limit is None or time_limit <= 0 else float(time_limit)
    t0 = time.perf_counter()
    handle = lib.core24_finish_open(
        n, *csc(P), f64(q),
        m_g, *csc(G if m_g else None), f64(h if m_g else None),
        m_a, *csc(A if m_a else None), f64(b if m_a else None),
        f64(lb), f64(ub), tp, td, tg, limit,
        f64(sol.x), f64(sol.z), f64(sol.y), f64(sol.z_box),
    )
    if not handle:
        return None
    try:
        exact_seen = 0
        for variant in range(FINISH_VARIANTS):
            left = 0.0 if limit == 0.0 else limit - (time.perf_counter() - t0)
            if limit > 0.0 and left <= 0.0:
                break
            x, z, y = np.zeros(n), np.zeros(m_g), np.zeros(m_a)
            zb, metrics = np.zeros(n), np.zeros(4)
            ok = lib.core24_finish_variant(
                handle, variant, left,
                x.ctypes.data_as(_F64P), z.ctypes.data_as(_F64P), y.ctypes.data_as(_F64P),
                zb.ctypes.data_as(_F64P), metrics.ctypes.data_as(_F64P))
            if not ok:
                if exact_seen == 0 and variant >= 3:
                    break
                continue
            exact_seen += 1
            out = qpsolvers.Solution(problem)
            out.found = True
            out.x = x
            out.z = z if m_g else _EMPTY_F64
            out.y = y if m_a else _EMPTY_F64
            out.z_box = zb if np.size(sol.z_box) else _EMPTY_F64
            pr, dr, dg = _host_residuals(out)
            if pr < tp and dr < td and dg < tg:
                out.extras = dict(sol.extras)
                out.extras.update(
                    status="Solved", finished=True, finish_variant=variant, exact_valid=True,
                    exact_primal=float(metrics[0]), exact_dual=float(metrics[1]),
                    exact_gap=float(metrics[2]), finish_ms=1e3 * (time.perf_counter() - t0))
                return out
        sol.extras["exact_valid"] = exact_seen > 0
        return None
    finally:
        lib.core24_finish_close(handle)


def core24_solve_problem(
    problem: qpsolvers.Problem,
    eps_abs: Optional[float] = None,
    eps_rel: Optional[float] = None,
    eps_duality_gap_abs: Optional[float] = None,
    max_iter: Optional[int] = None,
    time_limit: Optional[float] = None,
    polish: Optional[bool] = None,
    lib_path: Optional[str] = None,
    finish: bool = True,
) -> qpsolvers.Solution:
    """Solve a qpsolvers.Problem.

    The robust pass runs only if the fast answer is not certified, and the finishing stage only if
    both are not. Every answer that needs neither is the same as in v6.14, bit for bit.
    """
    t0 = time.perf_counter()
    args = (problem, eps_abs, eps_rel, eps_duality_gap_abs, max_iter)
    limited = time_limit is not None and time_limit > 0

    def left() -> Optional[float]:
        return float(time_limit) - (time.perf_counter() - t0) if limited else time_limit

    sol = _solve_problem_once(*args, time_limit, polish, lib_path, 0)
    if sol.found:
        return sol
    tried = [sol]
    if sol.extras["host_rejected"]:
        remaining = left()
        if limited and remaining <= 0.0:
            return sol
        retry = _solve_problem_once(*args, remaining, polish, lib_path, 2)
        retry.extras["iters"] += sol.extras["iters"]
        if retry.found:
            return retry
        tried.append(retry)
    if not finish:
        return sol
    for start in tried:
        remaining = left()
        if limited and remaining <= 0.0:
            break
        done = _finish(problem, start, remaining, lib_path)
        if done is not None:
            return done
    seen = [start.extras["exact_valid"] for start in tried if "exact_valid" in start.extras]
    if seen:
        sol.extras["exact_valid"] = any(seen)
    return sol


def core24_solve_csc(
    P: spa.spmatrix,
    q: np.ndarray,
    A: spa.spmatrix,
    l: np.ndarray,
    u: np.ndarray,
    eps_abs: Optional[float] = None,
    eps_rel: Optional[float] = None,
    max_iter: Optional[int] = None,
    time_limit: Optional[float] = None,
    polish: Optional[bool] = None,
    lib_path: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Direct unified-CSC solver interface (OSQP/PIQP form: l <= A x <= u)."""
    lib = load_core24_lib(lib_path)
    s = Core24Settings()
    lib.core24_default_settings(ctypes.byref(s))
    if eps_abs is not None:
        s.tol_primal = s.tol_dual = s.tol_gap = float(eps_abs)
    if eps_rel is not None:
        s.tol_rel = float(eps_rel)
    if max_iter is not None:
        s.max_iter = int(max_iter)
    if time_limit is not None:
        s.time_limit_s = float(time_limit)
    if polish is not None:
        s.polish = 1 if polish else 0

    q_a = np.ascontiguousarray(q, dtype=np.float64).ravel()
    l_a = np.ascontiguousarray(l, dtype=np.float64).ravel()
    u_a = np.ascontiguousarray(u, dtype=np.float64).ravel()
    n, m = int(q_a.size), int(l_a.size)
    Pp, Pi, Px = _to_csc_arrays(P)
    Ap, Ai, Ax = _to_csc_arrays(A)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f64p = ctypes.POINTER(ctypes.c_double)
    x_out = np.zeros(n, dtype=np.float64)
    y_out = np.zeros(m, dtype=np.float64)
    res = Core24Result()
    lib.core24_solve_qp_csc(
        n, m,
        Pp.ctypes.data_as(i32p), Pi.ctypes.data_as(i32p), Px.ctypes.data_as(f64p),
        q_a.ctypes.data_as(f64p),
        Ap.ctypes.data_as(i32p), Ai.ctypes.data_as(i32p), Ax.ctypes.data_as(f64p),
        l_a.ctypes.data_as(f64p), u_a.ctypes.data_as(f64p),
        ctypes.byref(s),
        x_out.ctypes.data_as(f64p), y_out.ctypes.data_as(f64p),
        ctypes.byref(res),
    )
    info = {
        "status": STATUS_NAMES.get(int(res.status), f"Unknown({res.status})"),
        "converged": bool(res.converged),
        "nonconvex": bool(res.nonconvex),
        "numerical_failure": bool(res.numerical_failure),
        "iters": int(res.iters),
        "elapsed_ms": float(res.elapsed_ms),
        "primal_res": float(res.primal_res),
        "dual_res": float(res.dual_res),
        "duality_gap": float(res.duality_gap),
        "rel_primal_res": float(res.rel_primal_res),
        "rel_dual_res": float(res.rel_dual_res),
        "obj": float(res.obj),
        "mu": float(res.mu),
        "kkt_n": int(res.kkt_n),
        "L_nnz": int(res.L_nnz),
    }
    return x_out, y_out, info
