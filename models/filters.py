import hashlib
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from data_generation.utils_data import triangle_areas
from models.operators import PaddedRows, SparseOperator, to_torch_sparse

FREQS = (1, 2)

# Dunavant degree-5 rule on the reference triangle (barycentric coordinates, weights sum to 1)
_A, _B, _C, _E = 0.059715871789770, 0.470142064105115, 0.797426985353087, 0.101286507323456
QUAD_BARY = np.array([[1 / 3, 1 / 3, 1 / 3], [_A, _B, _B], [_B, _A, _B], [_B, _B, _A], [_C, _E, _E], [_E, _C, _E], [_E, _E, _C]])
QUAD_W = np.array([0.225] + [0.132394152788506] * 3 + [0.125939180544827] * 3)


def bump_profiles(R, J):
    """Radial basis functions b_j(r) = cos^2(pi (r - r_j) / (2 l)) for |r - r_j| < l, r_j = j l, l = R / (J + 1)."""
    w = R / (J + 1)

    def profiles(r):
        x = (np.asarray(r)[None] - w * np.arange(1, J + 1).reshape(-1, *([1] * np.ndim(r)))) / w
        return np.where(np.abs(x) < 1, np.cos(0.5 * np.pi * x) ** 2, 0.0)
    return profiles


def subdivided_rule(n_sub):
    """Reference triangle split into n_sub^2 subtriangles with the Dunavant rule on each."""
    if n_sub <= 1:
        return QUAD_BARY, QUAD_W

    pts, wts, h = [], [], 1.0 / n_sub
    for i in range(n_sub):
        for j in range(n_sub - i):
            # the upward subtriangle and, except at the edge, the downward one
            subtriangles = [[(i, j), (i + 1, j), (i, j + 1)]]
            if i + j < n_sub - 1:
                subtriangles.append([(i + 1, j), (i + 1, j + 1), (i, j + 1)])
            for tri in subtriangles:
                V = np.array([[1 - h * (a + b), h * a, h * b] for a, b in tri])
                pts.append(QUAD_BARY @ V)
                wts.append(QUAD_W / n_sub ** 2)
    return np.concatenate(pts), np.concatenate(wts)


def basis_path(points, tris, R, J, quad, cache_dir):
    tag = hashlib.sha1(np.ascontiguousarray(points).tobytes() + np.ascontiguousarray(tris).tobytes()).hexdigest()[:16]
    return Path(cache_dir) / f"{tag}_bumps_r{R:g}_J{J}_f12_q{quad:g}.npz"


def steerable_bases(points, tris, radii, J=4, quad=2, cache_dir="data/filter_bases"):
    """Basis filters G_{R,m,j} (m = 1, 2, j = 1..J) for every radius as real and imaginary sparse matrices, rows ordered
    (m, j, vertex). Geodesic polar coordinates from the log map of the vector heat method at every vertex, quadrature on
    s^2 subtriangles of every triangle near the support (s = ceil(quad * max edge / l)), difference form (K 1 = 0)."""

    # bases that were computed before are loaded from the cache
    out, todo = {}, []
    for R in radii:
        path = basis_path(points, tris, R, J, quad, cache_dir)
        if path.exists():
            z = np.load(path)
            Kr = sp.csr_matrix((z["re_data"], z["re_indices"], z["re_indptr"]), shape=tuple(z["shape"]))
            Ki = sp.csr_matrix((z["im_data"], z["im_indices"], z["im_indptr"]), shape=tuple(z["shape"]))
            out[R] = (Kr, Ki)
        else:
            todo.append(R)
    if not todo:
        return out

    import potpourri3d as pp3d
    n, mvec = len(points), np.array(FREQS)
    areas = triangle_areas(points, tris)
    edge = np.linalg.norm(points[tris[:, [1, 2, 0]]] - points[tris], axis=2).max()

    # quadrature rule, radial profiles and the matrix entries of every radius
    setup = {}
    for R in todo:
        qb, qw = subdivided_rule(max(1, int(np.ceil(quad * edge / (R / (J + 1))))))
        setup[R] = (qb, qw, bump_profiles(R, J), ([], [], []))

    solver = pp3d.MeshVectorHeatSolver(points, tris)
    for p in range(n):
        # geodesic polar coordinates around vertex p
        L = solver.compute_log_map(int(p))
        rad = np.linalg.norm(L, axis=1)

        for R, (qb, qw, profiles, (rows, cols, vals)) in setup.items():
            # triangles that can reach into the support, log coordinates of their quadrature points
            cand = np.where(rad[tris].min(1) < R + edge)[0]
            Y = np.einsum("kq,tqc->tkc", qb, L[tris[cand]])
            z = Y[..., 0] + 1j * Y[..., 1]

            # kernel b_j(r) e^{i m alpha} times the quadrature weights, then distributed to the nodal values
            kern = np.exp(1j * mvec[:, None, None] * np.angle(z)[None])[:, None] * profiles(np.abs(z))[None] \
                * (qw[None, :] * areas[cand][:, None])[None, None]
            e = np.einsum("mjtk,kq->mjtq", kern, qb).reshape(len(mvec) * J, -1)
            tq = tris[cand].reshape(-1)
            keep = np.abs(e).max(0) > 0
            tq, e = tq[keep], e[:, keep]

            # row of vertex p, minus the row sum at p (difference form u(y) - u(x))
            for mj in range(len(mvec) * J):
                rows.append(np.full(len(tq) + 1, mj * n + p))
                cols.append(np.r_[tq, p])
                vals.append(np.r_[e[mj], -e[mj].sum()])

    for R, (_, _, _, (rows, cols, vals)) in setup.items():
        K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(mvec) * J * n, n))
        K.sum_duplicates()
        Kr, Ki = K.real.tocsr(), K.imag.tocsr()
        Kr.eliminate_zeros()
        Ki.eliminate_zeros()

        # written to a temporary file first, so that a parallel run never reads a partial file
        path = basis_path(points, tris, R, J, quad, cache_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}.npz")
        np.savez(tmp, re_data=Kr.data, re_indices=Kr.indices, re_indptr=Kr.indptr, im_data=Ki.data, im_indices=Ki.indices, im_indptr=Ki.indptr,
                 shape=np.array(Kr.shape))
        os.replace(tmp, path)
        out[R] = (Kr, Ki)
    return out


def build_operators(heart, blocks, J, cache_dir, device, deterministic=False):
    """Operators of one mesh on the device: basis filters per block (R, m), lumped mass d, mass M and forward matrix A."""
    X, T = np.asarray(heart["points"], float), np.asarray(heart["tris"])
    n = len(X)
    bases = steerable_bases(X, T, sorted({float(R) for R, _ in blocks}), J, cache_dir=cache_dir)

    if deterministic:
        M = PaddedRows(heart["M"], device)
    else:
        M = to_torch_sparse(heart["M"], device)
    ops = dict(n=n, d=torch.as_tensor(np.asarray(heart["D"], float), device=device), A=torch.as_tensor(np.asarray(heart["A"], float), device=device),
               M=M, free_mean=bool(heart.get("free_mean", False)), blocks={})

    # rows of the angular order m in the basis matrices of radius R
    for R, m in blocks:
        Kr, Ki = bases[float(R)]
        sl = slice(FREQS.index(m) * J * n, (FREQS.index(m) + 1) * J * n)
        ops["blocks"][(float(R), int(m))] = (SparseOperator(Kr[sl], device, deterministic), SparseOperator(Ki[sl], device, deterministic))
    return ops
