import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import numpy as np

from geometry import FineGeometry, build_coarse_geometry, label_blood
from simulation import PseudoBidomain, activation_times, laplace_forward, place_electrodes, transmembrane_potential
from utils_data import add_noise, compact, load_sparse, mass_tri, pack_sparse, remove_mean, sample_rng, save_heart, surface_interpolation_matrix


class GenDataECGI:
    """ECGI data on the heart-torso geometries of data/meshes: eikonal activation and pseudo-bidomain potentials on the
    fine mesh, a coarse epicardium with its Laplace forward matrix, and electrode measurements of the fine potentials."""

    def __init__(self, config):
        self.config = config
        self.p = config["simulation"]
        self.out = Path(config["out_dir"])

    def gen_geometry(self, g):
        """Simulations of all pacing sites and the coarse model of one geometry."""
        d = self.out / "geometries" / f"geom_{g:03d}"
        d.mkdir(parents=True, exist_ok=True)

        fine = FineGeometry(f"data/meshes/mesh_{g:03d}.npz.xz")
        label_blood(fine)
        epi_points, epi_tris, epi_nodes = compact(fine.heart_points, fine.epi)
        body_points, body_tris, body_nodes = compact(fine.points, fine.body_tris)
        times = np.arange(0.0, self.p["t_end"] + 0.5 * self.p["dt"], self.p["dt"])

        # fine simulation of every pacing site (skipped if it exists)
        solver = None
        for site in self.config["pacing_sites"]:
            path = d / f"sim_{site}.npz"
            if path.exists():
                continue

            t0 = time.time()
            if solver is None:
                solver = PseudoBidomain(fine, self.p)
            t_act = activation_times(fine.heart_points, fine.heart_tets, solver.fibers, self.p["cv_fiber"], self.p["cv_cross"], fine.pacing[site])
            phi = solver.solve(transmembrane_potential(t_act, times, self.p))

            np.savez(path, u_fine=phi[fine.heart_nodes[epi_nodes]], phi_body=phi[body_nodes], t_act=t_act, times=times)
            print(f"geometry {g:03d} {site}: activation {t_act.max():.0f} ms ({time.time() - t0:.0f} s)", flush=True)

        if (d / "coarse.npz").exists():
            return

        # coarse epicardium, its mass matrix and the interpolation from the fine epicardium
        coarse = build_coarse_geometry(fine, self.config["coarse_resolution"])
        M = mass_tri(coarse["epi_points"], coarse["epi_tris"])
        I = surface_interpolation_matrix(epi_points, epi_tris, coarse["epi_points"])

        # electrodes and their sampling on the fine and the coarse body surface
        centers = place_electrodes(body_points, body_tris, fine.heart_points, self.config["electrodes"])
        S_fine = surface_interpolation_matrix(body_points, body_tris, centers)
        tp, n_gamma = coarse["torso_points"], len(coarse["surf_points"])
        S_coarse = surface_interpolation_matrix(tp[n_gamma:n_gamma + coarse["n_body"]], coarse["body_tris"] - n_gamma, centers)

        # forward matrix with the mean of all electrodes as reference
        R = np.eye(len(centers)) - np.full((len(centers),) * 2, 1.0 / len(centers))
        A = R @ laplace_forward(coarse, S_coarse, self.p["sigma_torso"])

        np.savez(d / "coarse.npz", points=coarse["epi_points"], tris=coarse["epi_tris"], A=A, R=R, centers=centers,
                 **pack_sparse("M", M), **pack_sparse("I", I), **pack_sparse("S_fine", S_fine))
        print(f"geometry {g:03d}: coarse epicardium {coarse['n_epi']} nodes, A {A.shape}", flush=True)

    def load(self, g, site):
        """Zero-mean truth on the coarse epicardium and referenced measurements of one sequence."""
        d = self.out / "geometries" / f"geom_{g:03d}"
        c, s = np.load(d / "coarse.npz"), np.load(d / f"sim_{site}.npz")
        M = load_sparse(c, "M")
        u, _ = remove_mean(load_sparse(c, "I") @ s["u_fine"], M)
        z = c["R"] @ (load_sparse(c, "S_fine") @ s["phi_body"])
        return c, M, u, z, s["times"]

    def gen_dataset(self):
        """Normalization by one scale from the training set, noise and the split by geometry."""
        cfg = self.config

        # 80/10/10 split by geometry
        ids = np.array(sorted(cfg["geometries"]))
        np.random.default_rng(cfg["split_seed"]).shuffle(ids)
        n_tr, n_va = int(round(0.8 * len(ids))), int(round(0.1 * len(ids)))
        split = dict(train=sorted(ids[:n_tr].tolist()), val=sorted(ids[n_tr:n_tr + n_va].tolist()), test=sorted(ids[n_tr + n_va:].tolist()))

        # kappa^2 = mean over the training sequences of 1/(T |Gamma|) int_0^T ||u0(t)||_M^2 dt
        energies = []
        for g in split["train"]:
            for site in cfg["pacing_sites"]:
                _, M, u, _, t = self.load(g, site)
                energy = np.trapezoid(np.einsum("it,it->t", u, M @ u), t) / ((t[-1] - t[0]) * M.sum())
                energies.append(energy)
        scale = float(np.sqrt(np.mean(energies)))

        out = self.out / "dataset"
        for sub in ("hearts", "train", "val", "test"):
            (out / sub).mkdir(parents=True, exist_ok=True)

        # normalized truth and measurements of every sequence, noise added before the normalization
        samples = []
        for g in sorted(cfg["geometries"]):
            subset = next(k for k, v in split.items() if g in v)
            for i, site in enumerate(cfg["pacing_sites"]):
                c, M, u, z, t = self.load(g, site)
                if i == 0:
                    save_heart(out / "hearts" / f"geom_{g:03d}.npz", c["points"], c["tris"], M, c["A"])

                z_noisy = add_noise(z, cfg["snr_db"], sample_rng(cfg["noise_seed"], g, site))
                name = f"{subset}/geom_{g:03d}_{site}.npz"
                np.savez(out / name, u=u / scale, z=z / scale, z_noisy=z_noisy / scale, times=t)
                samples.append(dict(file=name, heart=f"hearts/geom_{g:03d}.npz", geometry_id=g, site=site, subset=subset))

        info = dict(scale=scale, snr_db=cfg["snr_db"], noise_seed=cfg["noise_seed"], split=split, samples=samples)
        (out / "dataset.json").write_text(json.dumps(info, indent=1))
        print(f"dataset: {len(samples)} sequences, scale {scale:.4g} mV -> {out}")


def main():
    parser = argparse.ArgumentParser(description="ECGI data generation")
    parser.add_argument("--config", "-c", default="data_generation/config_data_ecgi.json")
    parser.add_argument("--geometries", type=int, nargs="+", help="only simulate these geometries")
    parser.add_argument("--dataset", action="store_true", help="only write the dataset from the simulated geometries")
    args = parser.parse_args()

    config = json.load(open(args.config))
    config["geometries"] = list(range(config["n_geometries"]))
    gen = GenDataECGI(config)

    if not args.dataset:
        for g in args.geometries or config["geometries"]:
            gen.gen_geometry(g)
    if args.dataset or args.geometries is None:
        gen.gen_dataset()


if __name__ == "__main__":
    main()
