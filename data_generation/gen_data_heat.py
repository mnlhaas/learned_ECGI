import argparse
import json
from pathlib import Path

import matplotlib.tri as mtri
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import triangle as tr
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from utils_data import add_noise, lumped_mass_tri, mass_tri, sample_rng, save_heart, stiffness_tri


def square_mesh(max_area, L):
    verts = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float) * L
    segments = np.array([[i, (i + 1) % 4] for i in range(4)])
    m = tr.triangulate(dict(vertices=verts, segments=segments), f"pq30a{max_area:.6f}D")
    return np.c_[m["vertices"], np.zeros(len(m["vertices"]))], m["triangles"].astype(np.int64)


def heat_operator(X, T, t_obs):
    """u0 (L2 sense) -> u(t_obs) at the interior nodes, exact in time: Phi exp(-t_obs Lambda) Phi^T M_I."""
    K, M = sp.csr_matrix(stiffness_tri(X, T)), sp.csr_matrix(mass_tri(X, T))

    # interior nodes (zero Dirichlet data on the boundary)
    e, c = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0, return_counts=True)
    boundary = np.zeros(len(X), bool)
    boundary[np.unique(e[c == 1])] = True
    I = np.where(~boundary)[0]

    # generalized eigenpairs K_II Phi = M_II Phi Lambda
    lam, Phi = sla.eigh(K[I][:, I].toarray(), M[I][:, I].toarray())
    return (Phi * np.exp(-t_obs * lam)) @ (Phi.T @ M[I].toarray()), I, M


def interpolate(Xs, Ts, f, Xt):
    """P1 interpolation of the columns of f from the mesh (Xs, Ts) at the points Xt (nearest node where missed by round-off)."""
    tri = mtri.Triangulation(Xs[:, 0], Xs[:, 1], Ts)
    out = np.empty((len(Xt), f.shape[1]))
    for j in range(f.shape[1]):
        values = mtri.LinearTriInterpolator(tri, f[:, j])(Xt[:, 0], Xt[:, 1])
        out[:, j] = np.ma.filled(values, np.nan)

    bad = np.isnan(out[:, 0])
    if bad.any():
        out[bad] = f[cKDTree(Xs[:, :2]).query(Xt[bad, :2])[1]]
    return out


def initial_temperatures(X, D, n_fields, sigma, rng, inclusions, L):
    """Gaussian-smoothed white noise with `inclusions` discs of constant value added, mean free."""
    W = np.exp(-0.5 * cdist(X[:, :2], X[:, :2], "sqeuclidean") / sigma ** 2)
    W /= W.sum(1, keepdims=True)
    a = W @ rng.standard_normal((len(X), n_fields))
    a /= a.std(0, keepdims=True)

    for j in range(n_fields):
        for _ in range(inclusions):
            c, r, v = rng.uniform(0.1, 0.9, 2) * L, rng.uniform(0.075, 0.175) * L, rng.choice([-1, 1]) * rng.uniform(1.5, 3)
            a[((X[:, :2] - c) ** 2).sum(1) < r * r, j] += v

    return a - (D @ a) / D.sum()


def main():
    """Backward heat equation u_t = Laplace u on (0, L)^2, u = 0 on the boundary: initial temperature from u(T) at all
    interior nodes. The data are computed on a finer mesh."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, required=True, help="observation time")
    ap.add_argument("--size", type=float, default=80.0)
    ap.add_argument("--sigma", type=float, default=4.0)
    ap.add_argument("--inclusions", type=int, default=2)
    ap.add_argument("--max-area", type=float, default=2.4)
    ap.add_argument("--fine-area", type=float, default=0.6)
    ap.add_argument("--snr", type=float, default=20.0)
    ap.add_argument("--fields", type=int, default=20, help="functions per file")
    ap.add_argument("--split", type=int, nargs=3, default=[16, 2, 2], help="files for training, validation and testing")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(f"data/heat_T{args.T:g}/dataset")
    rng = np.random.default_rng(args.seed)

    # reconstruction mesh and forward matrix
    X, T = square_mesh(args.max_area, args.size)
    D = lumped_mass_tri(X, T)
    A, obs, M = heat_operator(X, T, args.T)

    # initial temperatures on a finer mesh, interpolated to the reconstruction mesh
    n_files = sum(args.split)
    Xf, Tf = square_mesh(args.fine_area, args.size)
    af = initial_temperatures(Xf, lumped_mass_tri(Xf, Tf), n_files * args.fields, args.sigma, rng, args.inclusions, args.size)
    fields = interpolate(Xf, Tf, af, X)
    fields -= (D @ fields) / D.sum()

    # data: final temperatures on the fine mesh at the observed nodes
    Hf, If, _ = heat_operator(Xf, Tf, args.T)
    uTf = np.zeros((len(Xf), af.shape[1]))
    uTf[If] = Hf @ af
    Zf = interpolate(Xf, Tf, uTf, X[obs])

    for sub in ("hearts", "train", "val", "test"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    save_heart(out / "hearts/square.npz", X, T, M, A, free_mean=True)

    # one scale from the training functions
    subsets = ["train"] * args.split[0] + ["val"] * args.split[1] + ["test"] * args.split[2]
    tr_cols = fields[:, :args.split[0] * args.fields]
    scale = float(np.sqrt(np.einsum("it,it", tr_cols, M @ tr_cols) / (tr_cols.shape[1] * D.sum())))

    samples = []
    for i, sub in enumerate(subsets):
        cols, site = slice(i * args.fields, (i + 1) * args.fields), f"f{i:03d}"
        u, z = fields[:, cols] / scale, Zf[:, cols] / scale
        z_noisy = add_noise(z, args.snr, sample_rng(args.seed, 0, site))
        np.savez(out / sub / f"square_{site}.npz", u=u, z=z, z_noisy=z_noisy, times=np.arange(u.shape[1], dtype=float))
        samples.append(dict(file=f"{sub}/square_{site}.npz", heart="hearts/square.npz", geometry_id=0, site=site, subset=sub))

    (out / "dataset.json").write_text(json.dumps(dict(T=args.T, scale=scale, snr_db=args.snr, seed=args.seed, samples=samples), indent=1))
    print(f"{n_files} files x {args.fields} functions -> {out}")


if __name__ == "__main__":
    main()
