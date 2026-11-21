import argparse
import json
from pathlib import Path

import matplotlib.tri as mtri
import numpy as np
import scipy.sparse as sp
import torch
import triangle as tr
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree
from scipy.special import erf

from utils_data import add_noise, lumped_mass_tri, mass_tri, sample_rng, save_heart, stiffness_tri


def two_circle_mesh(R, Rc, max_area, n_in, n_out):
    """Disk of radius Rc with the circle r = R as an inner boundary; returns points, triangles and the triangles inside r = R."""
    ti, to = (np.linspace(0, 2 * np.pi, k, endpoint=False) for k in (n_in, n_out))
    verts = np.r_[R * np.c_[np.cos(ti), np.sin(ti)], Rc * np.c_[np.cos(to), np.sin(to)]]
    segs = np.r_[[[i, (i + 1) % n_in] for i in range(n_in)], [[n_in + i, n_in + (i + 1) % n_out] for i in range(n_out)]]
    m = tr.triangulate(dict(vertices=verts, segments=segs), f"pq30a{max_area:.6f}D")
    X, T = m["vertices"], m["triangles"].astype(np.int64)
    return np.c_[X, np.zeros(len(X))], T, np.linalg.norm(X[T].mean(1), axis=1) < R


def interp_matrix(X, T, pts, outside_zero=False):
    """Sparse P1 interpolation at the points pts (zero rows for points outside the mesh if outside_zero)."""
    k = mtri.Triangulation(X[:, 0], X[:, 1], T).get_trifinder()(pts[:, 0], pts[:, 1])
    ok = k >= 0
    assert outside_zero or ok.all(), "point outside the mesh"

    # barycentric coordinates in the containing triangles
    V = X[T[k[ok]], :2]
    l12 = np.linalg.solve(np.stack([V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]], 2), (pts[ok] - V[:, 0])[..., None])[..., 0]
    w = np.c_[1 - l12.sum(1), l12]
    return sp.csr_matrix((w.ravel(), (np.repeat(np.where(ok)[0], 3), T[k[ok]].ravel())), (len(pts), len(X)))


class Wave:
    """p_tt = Laplace p with the absorbing boundary condition d_n p = -p_t at r = Rc: leapfrog with lumped mass,
    time step from the CFL bound; sensor traces filtered in time by a Gaussian of std sensor_sigma, sampled every `every` steps."""

    def __init__(self, X, T, Rc, sensors, dt, t_max, device, sensor_sigma, every):
        K, D = sp.csr_matrix(stiffness_tri(X, T)), lumped_mass_tri(X, T)

        # lumped boundary mass of the absorbing boundary
        bnd = np.linalg.norm(X[:, :2], axis=1) > Rc - 1e-6
        e, c = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0, return_counts=True)
        Cb = np.zeros(len(X))
        for a, b in e[(c == 1) & bnd[e].all(1)]:
            Cb[a] += np.linalg.norm(X[a] - X[b]) / 2
            Cb[b] += np.linalg.norm(X[a] - X[b]) / 2

        # time step: 0.8 times the CFL bound, rounded down to divide dt
        lmax = eigsh(sp.diags(1 / np.sqrt(D)) @ K @ sp.diags(1 / np.sqrt(D)), 1, which="LA")[0][0]
        self.sub = int(np.ceil(dt / (0.8 * 2 / np.sqrt(lmax))))
        self.tau, self.n_obs = dt / self.sub, int(round(t_max / dt))

        def to_torch(A):
            A = A.tocoo()
            return torch.sparse_coo_tensor(np.vstack([A.row, A.col]), A.data, A.shape, device=device).coalesce()

        self.K, self.S = to_torch(K), to_torch(interp_matrix(X, T, sensors))
        self.D, self.C = torch.as_tensor(D, device=device), torch.as_tensor(Cb, device=device)
        self.device, self.sigma, self.every, self.dt = device, sensor_sigma, every, dt

    def traces(self, p0):
        """p0 (n, k) -> data (n_samples * n_sensors, k), rows ordered (time, sensor)."""
        tau, D, C = self.tau, self.D[:, None], self.C[:, None]
        p = torch.as_tensor(p0, device=self.device)

        # first step from p_t(0) = 0
        pm = p - 0.5 * tau ** 2 * (self.K @ p) / D
        lhs = D / tau ** 2 + C / (2 * tau)
        p, pm = pm, p

        # leapfrog, sensor values every sub steps
        out, step = [], 1
        for j in range(1, self.n_obs + 1):
            while step < j * self.sub:
                pn = ((2 * D / tau ** 2) * p - (D / tau ** 2 - C / (2 * tau)) * pm - self.K @ p) / lhs
                pm, p = p, pn
                step += 1
            out.append(self.S @ p)

        # band-limited sensors
        y = torch.stack(out, 0).cpu().numpy()
        if self.sigma > 0:
            y = gaussian_filter1d(y, self.sigma / self.dt, axis=0, mode="constant")
        y = y[self.every - 1::self.every]
        return y.reshape(-1, y.shape[2])


def phantom_params(n, rng, R):
    P = []
    for _ in range(n):
        f = []
        for _ in range(rng.integers(1, 4)):
            f.append(("ellipse", rng.uniform(-0.6, 0.6, 2) * R, rng.uniform(0.08, 0.22, 2) * R, rng.uniform(0, np.pi), rng.uniform(0.3, 1)))
        for _ in range(rng.integers(1, 4)):
            f.append(("vessel", rng.uniform(-0.8, 0.8, (3, 2)) * R, rng.uniform(2.0, 3.0), rng.uniform(0.3, 1)))
        P.append(f)
    return P


def phantom_eval(P, X, R, edge=1.0):
    """1-3 ellipses and 1-3 vessels (quadratic Bezier curves) with smooth edges, combined by the maximum, zero outside r = R."""
    out, xy, s = np.zeros((len(X), len(P))), X[:, :2], np.linspace(0, 1, 200)[:, None]
    for j, f in enumerate(P):
        for item in f:
            # signed distance to the boundary of the ellipse or vessel
            if item[0] == "ellipse":
                _, c, (a, b), phi, v = item
                d = xy - c
                x1, x2 = d[:, 0] * np.cos(phi) + d[:, 1] * np.sin(phi), -d[:, 0] * np.sin(phi) + d[:, 1] * np.cos(phi)
                sd = (1 - np.sqrt((x1 / a) ** 2 + (x2 / b) ** 2)) * min(a, b)
            else:
                _, (p0, p1, p2), hw, v = item
                sd = hw - cKDTree((1 - s) ** 2 * p0 + 2 * s * (1 - s) * p1 + s ** 2 * p2).query(xy)[0]
            out[:, j] = np.maximum(out[:, j], v * 0.5 * (1 + erf(sd / edge)))

    out[np.linalg.norm(xy, axis=1) > R - 1e-9] = 0.0
    return out


def main():
    """Limited-view photoacoustic tomography: initial pressure in the disk r < R from point sensors on an arc of the
    circle r = R_s. The forward matrix propagates the P1 basis functions on a finer model mesh, the data come from a
    still finer mesh."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", choices=["half", "quarter"], required=True, help="sensors on [0, pi] or [0, pi/2]")
    ap.add_argument("--radius", type=float, default=40.0)
    ap.add_argument("--sensor-radius", type=float, default=44.0)
    ap.add_argument("--comp-radius", type=float, default=60.0)
    ap.add_argument("--sensors", type=int, default=64, help="sensors on the full circle")
    ap.add_argument("--dt-obs", type=float, default=1.0)
    ap.add_argument("--t-max", type=float, default=90.0)
    ap.add_argument("--dt-sim", type=float, default=0.25)
    ap.add_argument("--sensor-sigma", type=float, default=2.0)
    ap.add_argument("--max-area", type=float, default=2.4)
    ap.add_argument("--model-area", type=float, default=0.6)
    ap.add_argument("--fine-area", type=float, default=0.15)
    ap.add_argument("--snr", type=float, default=20.0)
    ap.add_argument("--fields", type=int, default=20, help="functions per file")
    ap.add_argument("--split", type=int, nargs=3, default=[16, 2, 2], help="files for training, validation and testing")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    out = Path(f"data/pat_{args.view}/dataset")
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(args.seed)
    R, Rc = args.radius, args.comp_radius

    # sensors on the half or quarter circle
    ang = 2 * np.pi * np.arange(args.sensors) / args.sensors
    sensors = args.sensor_radius * np.c_[np.cos(ang), np.sin(ang)][ang <= (np.pi if args.view == "half" else np.pi / 2) + 1e-12]

    # reconstruction mesh: the triangles inside r = R of the computational mesh
    Xc, Tc, inside = two_circle_mesh(R, Rc, args.max_area, 128, 192)
    roi = np.unique(Tc[inside])
    X = Xc[roi]
    remap = -np.ones(len(Xc), np.int64)
    remap[roi] = np.arange(len(roi))
    T = remap[Tc[inside]]

    # forward matrix: the coarse basis functions propagated on the finer model mesh
    every = int(round(args.dt_obs / args.dt_sim))
    Xm, Tm, _ = two_circle_mesh(R, Rc, args.model_area, 256, 384)
    wave = Wave(Xm, Tm, Rc, sensors, args.dt_sim, args.t_max, args.device, args.sensor_sigma, every)
    A = wave.traces(interp_matrix(X, T, Xm[:, :2], outside_zero=True).toarray())

    # phantoms and their data on the finest mesh
    n_files = sum(args.split)
    params = phantom_params(n_files * args.fields, rng, R)
    fields = phantom_eval(params, X, R)
    Xf, Tf, _ = two_circle_mesh(R, Rc, args.fine_area, 512, 768)
    wave_f = Wave(Xf, Tf, Rc, sensors, args.dt_sim, args.t_max, args.device, args.sensor_sigma, every)
    Zf = []
    for i in range(0, len(params), 50):
        Zf.append(wave_f.traces(phantom_eval(params[i:i + 50], Xf, R)))
    Zf = np.concatenate(Zf, 1)

    D, M = lumped_mass_tri(X, T), sp.csr_matrix(mass_tri(X, T))
    for sub in ("hearts", "train", "val", "test"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    save_heart(out / "hearts/disk.npz", X, T, M, A, free_mean=True)

    # one scale from the mean-free training functions
    subsets = ["train"] * args.split[0] + ["val"] * args.split[1] + ["test"] * args.split[2]
    tr_cols = (fields - (D @ fields) / D.sum())[:, :args.split[0] * args.fields]
    scale = float(np.sqrt(np.einsum("it,it", tr_cols, M @ tr_cols) / (tr_cols.shape[1] * D.sum())))

    samples = []
    for i, sub in enumerate(subsets):
        cols, site = slice(i * args.fields, (i + 1) * args.fields), f"f{i:03d}"
        u, z = fields[:, cols] / scale, Zf[:, cols] / scale
        z_noisy = add_noise(z, args.snr, sample_rng(args.seed, 0, site))
        np.savez(out / sub / f"disk_{site}.npz", u=u, z=z, z_noisy=z_noisy, times=np.arange(u.shape[1], dtype=float))
        samples.append(dict(file=f"{sub}/disk_{site}.npz", heart="hearts/disk.npz", geometry_id=0, site=site, subset=sub))

    (out / "dataset.json").write_text(json.dumps(dict(view=args.view, scale=scale, snr_db=args.snr, seed=args.seed, samples=samples), indent=1))
    print(f"{n_files} files x {args.fields} functions -> {out}")


if __name__ == "__main__":
    main()
