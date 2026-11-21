import numpy as np
import pyamg
import scipy.sparse as sp
from fimpy.solver import create_fim_solver
from scipy.sparse.linalg import cg, splu

from geometry import BLOOD
from utils_data import lumped_mass_tet, points_inside, stiffness_tet, to_polydata


def cell_fibers(fibers_point, tets):
    """Fiber direction per tetrahedron: principal eigenvector of the averaged nodal fiber tensors."""
    f = fibers_point / np.linalg.norm(fibers_point, axis=1, keepdims=True)
    A = np.einsum("mki,mkj->mij", f[tets], f[tets]) / tets.shape[1]
    return np.linalg.eigh(A)[1][:, :, -1]


def transversely_isotropic(fibers, along, across):
    return across * np.eye(3)[None] + (along - across) * np.einsum("mi,mj->mij", fibers, fibers)


def activation_times(points, tets, fibers, cv_fiber, cv_cross, source_node):
    """Eikonal activation times from one pacing node (fast iterative method)."""
    D = transversely_isotropic(fibers, cv_fiber ** 2, cv_cross ** 2)
    solver = create_fim_solver(points, tets, D, precision=np.float64, device="cpu")
    return np.asarray(solver.comp_fim(np.array([source_node]), np.array([0.0])), float)


def transmembrane_potential(t_act, times, p):
    """Upstroke of the action potential V_m(t) = V_AP(t - T_act)."""
    s = times[None, :] - t_act[:, None]
    return p["v_rest"] + 0.5 * (p["v_peak"] - p["v_rest"]) * (1.0 + np.tanh(2.0 * s / p["upstroke_tau"]))


class PseudoBidomain:
    """Extracellular potential in heart and torso: -div((s_i + s_e) grad phi) = div(s_i grad V_m) in the heart,
    -div(s_T grad phi) = 0 in the torso and blood, no flux through the body surface, zero mean."""

    def __init__(self, fine, p):
        n_h = len(fine.heart_tets)
        self.fine, self.rtol = fine, p["rtol"]

        # conductivities: anisotropic in the myocardium, isotropic in torso and blood
        self.fibers = cell_fibers(fine.fibers, fine.heart_tets)
        sigma_i = transversely_isotropic(self.fibers, p["sigma_il"], p["sigma_it"])
        sigma = np.zeros((len(fine.tets), 3, 3))
        sigma[:n_h] = sigma_i + transversely_isotropic(self.fibers, p["sigma_el"], p["sigma_et"])
        sigma[n_h:] = np.where(fine.region[n_h:] == BLOOD, p["sigma_blood"], p["sigma_torso"])[:, None, None] * np.eye(3)

        K = stiffness_tet(fine.points, fine.tets, sigma).tocsr()
        self.K_i = stiffness_tet(fine.heart_points, fine.heart_tets, sigma_i).tocsr()
        self.mass = lumped_mass_tet(fine.points, fine.tets)

        # one grounded node far from the heart, AMG-preconditioned CG for the rest
        ground = int(np.argmax(np.linalg.norm(fine.points - fine.heart_points.mean(0), axis=1)))
        self.free = np.delete(np.arange(len(fine.points)), ground)
        self.K = K[self.free][:, self.free].tocsr()
        self.amg = pyamg.smoothed_aggregation_solver(self.K, symmetry="symmetric", max_coarse=500).aspreconditioner()

    def solve(self, vm):
        B = np.zeros((len(self.fine.points), vm.shape[1]))
        B[self.fine.heart_nodes] = -(self.K_i @ vm)

        # one solve per time step, started from the previous solution
        phi, x = np.zeros_like(B), np.zeros(len(self.free))
        for k in range(B.shape[1]):
            b = B[self.free, k]
            if np.linalg.norm(b) == 0.0:
                x = np.zeros_like(x)
            else:
                x, info = cg(self.K, b, x0=x, rtol=self.rtol, maxiter=1000, M=self.amg)
                if info != 0:
                    raise RuntimeError(f"CG did not converge at time index {k}")
            phi[self.free, k] = x

        return phi - (self.mass @ phi) / self.mass.sum()


def place_electrodes(body_points, body_tris, heart_points, cfg):
    """Rows of electrodes around the vertical line through the heart center, from margin_below under to
    margin_above over the heart; each electrode where a horizontal ray first meets the body surface."""
    surface = to_polydata(body_points, body_tris)
    center = heart_points.mean(0)

    def in_body(z):
        return bool(points_inside(np.array([[center[0], center[1], z]]), body_points, body_tris)[0])

    # lowest and highest row inside the body
    z_low, z_high = heart_points[:, 2].min() - cfg["margin_below"], heart_points[:, 2].max() + cfg["margin_above"]
    while not in_body(z_high) and z_high > center[2]:
        z_high -= 2.0
    while not in_body(z_low) and z_low < center[2]:
        z_low += 2.0

    reach = 4.0 * np.linalg.norm(body_points.max(0) - body_points.min(0))
    hits = []
    for z in np.linspace(z_low, z_high, cfg["n_rows"]):
        origin = np.array([center[0], center[1], z])
        for angle in 2 * np.pi * np.arange(cfg["n_cols"]) / cfg["n_cols"]:
            direction = np.array([np.cos(angle), np.sin(angle), 0.0])
            hit, _ = surface.ray_trace(origin, origin + reach * direction, first_point=True)
            hits.append(hit)
    return surface.find_closest_cell(np.array(hits), return_closest_point=True)[1]


def solve_spd(K, rhs, rtol=1e-12):
    """Direct solve for small systems, AMG-preconditioned CG otherwise."""
    if K.shape[0] <= 40000:
        return splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A").solve(rhs)

    M = pyamg.smoothed_aggregation_solver(K.tocsr(), symmetry="symmetric", max_coarse=500).aspreconditioner()
    X = np.zeros_like(rhs)
    for k in range(rhs.shape[1]):
        X[:, k], info = cg(K, rhs[:, k], rtol=rtol, maxiter=2000, M=M)
        if info != 0:
            raise RuntimeError("CG did not converge")
    return X


def laplace_forward(coarse, S_body, sigma_torso):
    """Forward matrix from the epicardial potential to the (unreferenced) electrodes: -div(s_T grad v) = 0 in the torso,
    v = u on the epicardium, no flux through the body surface and the cap."""
    tp, n_epi, n_gamma, n_body = coarse["torso_points"], coarse["n_epi"], len(coarse["surf_points"]), coarse["n_body"]
    K = stiffness_tet(tp, coarse["torso_tets"], np.full(len(coarse["torso_tets"]), sigma_torso)).tocsr()
    free = np.arange(n_epi, len(tp))

    # electrode sampling on the free nodes (cap nodes, body surface, interior)
    n_elec, first_body = S_body.shape[0], n_gamma - n_epi
    S_free = sp.hstack([sp.csr_matrix((n_elec, first_body)), S_body, sp.csr_matrix((n_elec, len(free) - first_body - n_body))]).tocsr()

    # adjoint solves: one per electrode instead of one per epicardial node
    W = solve_spd(K[free][:, free], S_free.T.toarray())
    return -(K[:n_epi][:, free] @ W).T
