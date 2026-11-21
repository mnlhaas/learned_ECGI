import zlib

import numpy as np
import pyvista as pv
import scipy.sparse as sp


# P1 finite elements on tetrahedra and triangles

def tet_volumes(points, tets):
    p = points[tets]
    return np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) / 6.0


def orient_tets(points, tets):
    """Swap two nodes of every negatively oriented tetrahedron."""
    tets = tets.copy()
    neg = tet_volumes(points, tets) < 0
    tets[neg, 2], tets[neg, 3] = tets[neg, 3].copy(), tets[neg, 2].copy()
    return tets


def tet_gradients(points, tets):
    """Gradients of the four hat functions and the volume of every tetrahedron."""
    p0 = points[tets[:, 0]]
    J = np.stack([points[tets[:, k]] - p0 for k in (1, 2, 3)], axis=2)
    dN = np.array([[-1., -1., -1.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])

    grads = np.einsum("mji,aj->mia", np.linalg.inv(J), dN)
    volumes = np.abs(np.linalg.det(J)) / 6.0
    return grads, volumes


def stiffness_tet(points, tets, sigma):
    """Stiffness matrix with a scalar (n_tets,) or tensor (n_tets, 3, 3) conductivity."""
    grads, vol = tet_gradients(points, tets)
    sigma = np.asarray(sigma, float)

    # sigma grad(phi_b) on every tetrahedron
    if sigma.ndim == 1:
        sg = sigma[:, None, None] * grads
    else:
        sg = np.einsum("mij,mjb->mib", sigma, grads)

    # local matrices and assembly
    k_loc = vol[:, None, None] * np.einsum("mia,mib->mab", grads, sg)
    a, b = np.repeat(np.arange(4), 4), np.tile(np.arange(4), 4)
    n = len(points)
    return sp.coo_matrix((k_loc[:, a, b].ravel(), (tets[:, a].ravel(), tets[:, b].ravel())), shape=(n, n)).tocsr()


def lumped_mass_tet(points, tets):
    _, vol = tet_gradients(points, tets)
    m = np.zeros(len(points))
    np.add.at(m, tets.ravel(), np.repeat(vol / 4.0, 4))
    return m


def triangle_areas(points, tris):
    p = points[tris]
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)


def mass_tri(points, tris):
    n, area = len(points), triangle_areas(points, tris)
    m_ref = (np.ones((3, 3)) + np.eye(3)) / 12.0
    a, b = np.repeat(np.arange(3), 3), np.tile(np.arange(3), 3)

    data = (area[:, None] * m_ref[a, b][None, :]).ravel()
    return sp.coo_matrix((data, (tris[:, a].ravel(), tris[:, b].ravel())), shape=(n, n)).tocsr()


def stiffness_tri(points, tris):
    n, p = len(points), points[tris]

    # edge vectors opposite to the three nodes
    e = np.stack([p[:, 2] - p[:, 1], p[:, 0] - p[:, 2], p[:, 1] - p[:, 0]], axis=1)
    k_loc = np.einsum("mid,mjd->mij", e, e) / (4.0 * triangle_areas(points, tris)[:, None, None])

    a, b = np.repeat(np.arange(3), 3), np.tile(np.arange(3), 3)
    return sp.coo_matrix((k_loc[:, a, b].ravel(), (tris[:, a].ravel(), tris[:, b].ravel())), shape=(n, n)).tocsr()


def lumped_mass_tri(points, tris):
    return np.bincount(tris.ravel(), np.repeat(triangle_areas(points, tris) / 3.0, 3), minlength=len(points))


def surface_gradient(points, tris):
    """Surface gradient of P1 functions, constant per triangle: G (3 n_tris, n), rows 3T, 3T+1, 3T+2; and the areas."""
    p = points[tris]
    e = np.stack([p[:, 2] - p[:, 1], p[:, 0] - p[:, 2], p[:, 1] - p[:, 0]], axis=1)
    nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    two_area = np.linalg.norm(nrm, axis=1)

    # gradient of the hat function of node i: n x e_i / (2 |T|), n the unit normal
    grads = np.cross(nrm[:, None, :] / two_area[:, None, None], e) / two_area[:, None, None]

    k = np.arange(len(tris))
    rows = (3 * k[:, None, None] + np.arange(3)[None, None, :]).repeat(3, axis=1)
    cols = np.broadcast_to(tris[:, :, None], grads.shape)
    G = sp.coo_matrix((grads.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * len(tris), len(points))).tocsr()
    return G, two_area / 2.0


def remove_mean(u, M):
    mean = (M @ u).sum(0) / M.sum()
    return u - mean[None, :], mean


# Mesh helpers

def boundary_faces(tets):
    """Faces that belong to only one tetrahedron, and that tetrahedron."""
    faces = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]])
    owner = np.tile(np.arange(len(tets)), 4)

    _, inverse, counts = np.unique(np.sort(faces, 1), axis=0, return_inverse=True, return_counts=True)
    on_boundary = counts[inverse.ravel()] == 1
    return faces[on_boundary], owner[on_boundary]


def directed_edges(tris):
    return np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])


def boundary_loops(tris):
    """Boundary loops of an open triangle surface as arrays of node indices."""
    edges = directed_edges(tris)
    _, inverse, counts = np.unique(np.sort(edges, 1), axis=0, return_inverse=True, return_counts=True)
    rim = edges[counts[inverse.ravel()] == 1]
    successor = dict(zip(rim[:, 0].tolist(), rim[:, 1].tolist()))

    # follow the boundary edges until we are back at the start
    loops, visited = [], set()
    for start in successor:
        if start in visited:
            continue
        loop, node = [start], successor[start]
        while node != start:
            loop.append(node)
            node = successor[node]
        visited.update(loop)
        loops.append(np.array(loop))
    return loops


def compact(points, tris):
    """Remove unused points, returns the points, the renumbered triangles and the used node indices."""
    nodes = np.unique(tris)
    local = np.full(len(points), -1)
    local[nodes] = np.arange(len(nodes))
    return points[nodes], local[tris], nodes


def to_polydata(points, tris):
    return pv.PolyData(np.asarray(points, float), np.hstack([np.full((len(tris), 1), 3), tris]).ravel())


def points_inside(queries, points, tris):
    surface = to_polydata(points, tris)
    sel = pv.PolyData(np.asarray(queries, float)).select_interior_points(surface, method="signed_distance", check_surface=True)
    return np.asarray(sel.point_data["selected_points"]).astype(bool)


def surface_interpolation_matrix(points, tris, queries):
    """P1 interpolation at the closest surface points of the queries."""
    cells, closest = to_polydata(points, tris).find_closest_cell(np.asarray(queries, float), return_closest_point=True)

    # barycentric coordinates of the closest points
    p = points[tris[cells]]
    v0, v1, v2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], closest - p[:, 0]
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    l1, l2 = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    lam = np.clip(np.stack([1.0 - l1 - l2, l1, l2], axis=1), 0.0, None)
    lam /= lam.sum(1, keepdims=True)

    rows = np.repeat(np.arange(len(queries)), 3)
    return sp.coo_matrix((lam.ravel(), (rows, tris[cells].ravel())), shape=(len(queries), len(points))).tocsr()


# Data

def pack_sparse(name, matrix):
    m = sp.csr_matrix(matrix)
    return {f"{name}_data": m.data, f"{name}_indices": m.indices, f"{name}_indptr": m.indptr, f"{name}_shape": np.array(m.shape)}


def load_sparse(npz, name):
    return sp.csr_matrix((npz[f"{name}_data"], npz[f"{name}_indices"], npz[f"{name}_indptr"]), shape=tuple(npz[f"{name}_shape"]))


def sample_rng(seed, geometry_id, site):
    """Noise generator of one sample, independent of the processing order."""
    return np.random.default_rng([seed, geometry_id, zlib.crc32(site.encode())])


def add_noise(z, snr_db, rng):
    """White Gaussian noise with std = RMS(z) / 10^(snr/20)."""
    std = np.sqrt(np.mean(z ** 2)) / 10 ** (snr_db / 20)
    return z + std * rng.standard_normal(z.shape)


def save_heart(path, points, tris, M, A, free_mean=False):
    """Everything the reconstruction needs from one mesh."""
    G, areas = surface_gradient(points, tris)
    S = stiffness_tri(points, tris)
    np.savez(path, points=points, tris=tris, D=lumped_mass_tri(points, tris), areas=areas, A=A, free_mean=free_mean,
             **pack_sparse("M", M), **pack_sparse("S", S), **pack_sparse("G", G))
