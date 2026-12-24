#!/usr/bin/env python3
"""
QP24 binary serializer/deserializer, .mat (Maros-Meszaros) & .npz (qpsolvers/mpc_qpbenchmark)
loaders, and independent solver-free Python/NumPy exact qpbenchmark KKT verifier (math.fsum + 1e19).
"""
from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

QP24_MAGIC = 0x51503234
INF_BOUND = 1e19


def to_upper_csc(P: sp.spmatrix) -> sp.csc_matrix:
    """Symmetrize (if needed) and extract upper triangle in sorted CSC format."""
    P = sp.csc_matrix(P, dtype=np.float64)
    P_triu = sp.triu(P, format="csc")
    P_tril = sp.tril(P, k=-1, format="csc")
    if P_tril.nnz > 0:
        diff = P_triu - sp.triu(P.T, format="csc")
        if diff.nnz > 0:
            P_sym = 0.5 * (P + P.T)
            P_triu = sp.triu(P_sym, format="csc")
    P_triu.sort_indices()
    P_triu.eliminate_zeros()
    return P_triu


def write_qp24(
    path: Path,
    P: sp.spmatrix,
    q: np.ndarray,
    A: sp.spmatrix,
    l: np.ndarray,
    u: np.ndarray,
) -> Tuple[int, int, int, int]:
    P_u = to_upper_csc(P)
    A_c = sp.csc_matrix(A, dtype=np.float64)
    A_c.sort_indices()
    A_c.eliminate_zeros()

    n = int(P_u.shape[0])
    m = int(A_c.shape[0])
    q_a = np.ascontiguousarray(q, dtype="<f8").reshape(n)
    l_a = np.ascontiguousarray(l, dtype="<f8").reshape(m)
    u_a = np.ascontiguousarray(u, dtype="<f8").reshape(m)
    # Canonicalize IEEE-754 +/-inf and 1-ULP +/-1e20 bounds to +/-1e30 (> INF_BOUND = 1e19)
    l_a = np.where(np.isneginf(l_a) | (l_a <= -INF_BOUND), -1e30, l_a)
    u_a = np.where(np.isposinf(u_a) | (u_a >= INF_BOUND), 1e30, u_a)

    Pp = np.ascontiguousarray(P_u.indptr, dtype="<i4")
    Pi = np.ascontiguousarray(P_u.indices, dtype="<i4")
    Px = np.ascontiguousarray(P_u.data, dtype="<f8")
    Ap = np.ascontiguousarray(A_c.indptr, dtype="<i4")
    Ai = np.ascontiguousarray(A_c.indices, dtype="<i4")
    Ax = np.ascontiguousarray(A_c.data, dtype="<f8")

    with path.open("wb") as f:
        f.write(struct.pack("<Iiiii", QP24_MAGIC, n, m, int(P_u.nnz), int(A_c.nnz)))
        f.write(Pp.tobytes())
        f.write(Pi.tobytes())
        f.write(Px.tobytes())
        f.write(q_a.tobytes())
        f.write(Ap.tobytes())
        f.write(Ai.tobytes())
        f.write(Ax.tobytes())
        f.write(l_a.tobytes())
        f.write(u_a.tobytes())
    return n, m, int(P_u.nnz), int(A_c.nnz)


def load_mm_mat(path: Path) -> Tuple[sp.csc_matrix, np.ndarray, sp.csc_matrix, np.ndarray, np.ndarray]:
    """Load official OSQP/Maros-Meszaros .mat benchmark file into (P, q, A, l, u)."""
    d = sio.loadmat(str(path))
    P = sp.csc_matrix(d["P"], dtype=np.float64)
    q = np.asarray(d["q"], dtype=np.float64).ravel()
    A = sp.csc_matrix(d["A"], dtype=np.float64)
    l = np.asarray(d["l"], dtype=np.float64).ravel()
    u = np.asarray(d["u"], dtype=np.float64).ravel()
    return P, q, A, l, u


def load_qpsolvers_npz(path: Path) -> Tuple[sp.csc_matrix, np.ndarray, sp.csc_matrix, np.ndarray, np.ndarray]:
    """Load official qpsolvers/qpbenchmark .npz file (P, q, G, h, A, b, lb, ub) -> unified (P, q, A_u, l, u)."""
    data = np.load(str(path), allow_pickle=False)

    def opt(key: str) -> Optional[np.ndarray]:
        if key not in data.files:
            return None
        try:
            arr = data[key]
        except ValueError:
            return None
        if arr is None or arr.dtype == object or arr.size == 0:
            return None
        return np.atleast_1d(np.asarray(arr, dtype=np.float64))

    P_raw = opt("P")
    q_raw = opt("q")
    assert P_raw is not None and q_raw is not None
    q = q_raw.ravel()
    n = int(q.size)
    P = sp.csc_matrix(P_raw.reshape(n, n), dtype=np.float64)

    A_blocks: List[sp.spmatrix] = []
    l_blocks: List[np.ndarray] = []
    u_blocks: List[np.ndarray] = []

    G_raw = opt("G")
    h_raw = opt("h")
    if G_raw is not None and h_raw is not None:
        h = h_raw.ravel()
        G = G_raw.reshape(int(h.size), n)
        A_blocks.append(sp.csc_matrix(G, dtype=np.float64))
        l_blocks.append(np.full(h.size, -1e30, dtype=np.float64))
        u_blocks.append(np.where(np.isposinf(h) | (h >= INF_BOUND), 1e30, h))

    A_raw = opt("A")
    b_raw = opt("b")
    if A_raw is not None and b_raw is not None:
        b = b_raw.ravel()
        Ae = A_raw.reshape(int(b.size), n)
        A_blocks.append(sp.csc_matrix(Ae, dtype=np.float64))
        l_blocks.append(b.copy())
        u_blocks.append(b.copy())

    lb_raw = opt("lb")
    ub_raw = opt("ub")
    if lb_raw is not None or ub_raw is not None:
        lb = lb_raw.ravel() if lb_raw is not None else np.full(n, -1e30, dtype=np.float64)
        ub = ub_raw.ravel() if ub_raw is not None else np.full(n, 1e30, dtype=np.float64)
        lb = np.where(np.isneginf(lb) | (lb <= -INF_BOUND), -1e30, lb)
        ub = np.where(np.isposinf(ub) | (ub >= INF_BOUND), 1e30, ub)
        keep = (lb > -INF_BOUND) | (ub < INF_BOUND)
        idx = np.nonzero(keep)[0]
        if idx.size > 0:
            I_box = sp.csc_matrix(
                (np.ones(idx.size, dtype=np.float64), (np.arange(idx.size), idx)),
                shape=(idx.size, n),
                dtype=np.float64,
            )
            A_blocks.append(I_box)
            l_blocks.append(lb[idx])
            u_blocks.append(ub[idx])

    if A_blocks:
        A_comb = sp.vstack(A_blocks, format="csc")
        l_comb = np.concatenate(l_blocks)
        u_comb = np.concatenate(u_blocks)
    else:
        A_comb = sp.csc_matrix((0, n), dtype=np.float64)
        l_comb = np.zeros(0, dtype=np.float64)
        u_comb = np.zeros(0, dtype=np.float64)

    return P, q, A_comb, l_comb, u_comb


def read_sol_bin(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    n, m = struct.unpack("<ii", raw[:8])
    x = np.frombuffer(raw, dtype="<f8", count=n, offset=8).copy()
    y = np.frombuffer(raw, dtype="<f8", count=m, offset=8 + n * 8).copy()
    return x, y


def verify_kkt_py(
    P: sp.spmatrix,
    q: np.ndarray,
    A: sp.spmatrix,
    l: np.ndarray,
    u: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    inf_bound: float = INF_BOUND,
) -> Dict[str, Any]:
    """
    Independent solver-free Python/SciPy verifier implementing EXACT qpsolvers/qpbenchmark
    unscaled primal_residual, dual_residual, dual_sign_violation, and duality_gap (with math.fsum).
    """
    P_u = to_upper_csc(P)
    P_full = P_u + sp.triu(P_u, k=1).T
    A_c = sp.csc_matrix(A, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64).ravel()
    l = np.asarray(l, dtype=np.float64).ravel()
    u = np.asarray(u, dtype=np.float64).ravel()
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()

    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return {"finite": False, "primal_res": float("inf"), "dual_res": float("inf"),
                "dual_sign_viol": float("inf"), "duality_gap": float("inf"), "obj": float("nan")}

    Px = P_full.dot(x) if P_full.shape[0] > 0 else np.zeros(0)
    Ax = A_c.dot(x) if A_c.shape[0] > 0 else np.zeros(0)
    Aty = A_c.T.dot(y) if A_c.shape[0] > 0 else np.zeros_like(q)

    has_l = l > -inf_bound
    has_u = u < inf_bound
    rp_l = float(np.max(l[has_l] - Ax[has_l])) if np.any(has_l) else 0.0
    rp_u = float(np.max(Ax[has_u] - u[has_u])) if np.any(has_u) else 0.0
    primal_res = max(0.0, rp_l, rp_u)

    rd = float(np.max(np.abs(Px + q + Aty))) if q.size > 0 else 0.0

    sv_u = float(np.max(y[~has_u])) if np.any(~has_u) else 0.0
    sv_l = float(np.max(-y[~has_l])) if np.any(~has_l) else 0.0
    dual_sign_viol = max(0.0, sv_u, sv_l)

    u_mask = has_u & (y > 0.0)
    l_mask = has_l & (y < 0.0)
    bnd_terms: List[float] = []
    if np.any(u_mask):
        bnd_terms.append(math.fsum((u[u_mask] * y[u_mask]).tolist()))
    if np.any(l_mask):
        bnd_terms.append(math.fsum((l[l_mask] * y[l_mask]).tolist()))

    xPx = math.fsum((x * Px).tolist()) if x.size > 0 else 0.0
    qx = math.fsum((q * x).tolist()) if x.size > 0 else 0.0
    bnd = math.fsum(bnd_terms)
    obj = 0.5 * xPx + qx
    gap = abs(math.fsum([xPx, qx, bnd]))

    return {
        "finite": bool(np.isfinite(obj) and np.isfinite(gap) and np.isfinite(primal_res) and np.isfinite(rd)),
        "primal_res": primal_res,
        "dual_res": rd,
        "dual_sign_viol": dual_sign_viol,
        "duality_gap": gap,
        "obj": obj,
    }
