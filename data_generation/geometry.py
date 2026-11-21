import io
import lzma

import gmsh
import numpy as np
import tetgen
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from utils_data import boundary_faces, boundary_loops, compact, directed_edges, orient_tets, points_inside, stiffness_tri, to_polydata

MYOCARDIUM, TORSO, BLOOD = 1, 2, 3
MARK_EPI, MARK_CAP = 1, 2


class FineGeometry:
    """Heart-torso mesh of one geometry (data/meshes/mesh_XXX.npz.xz, an xz-compressed npz). The heart nodes are the
    first tetrahedra, `epi` are the epicardial faces of the heart mesh and `pacing` the heart nodes of the pacing sites."""

    def __init__(self, path):
        d = np.load(io.BytesIO(lzma.open(path).read()))
        self.points, self.tets = d["points"], d["tets"].astype(np.int64)

        # heart mesh: the first n_h tetrahedra, numbered by the heart nodes
        n_h = int(d["n_heart_tets"])
        self.heart_nodes = d["heart_nodes"].astype(np.int64)
        self.heart_points = self.points[self.heart_nodes]
        local = np.full(len(self.points), -1)
        local[self.heart_nodes] = np.arange(len(self.heart_nodes))
        self.heart_tets = local[self.tets[:n_h]]

        # myocardium and torso (the blood is labelled later)
        self.region = np.r_[np.full(n_h, MYOCARDIUM), np.full(len(self.tets) - n_h, TORSO)]

        self.fibers, self.transversal = d["fibers"], d["transversal"]
        self.epi = d["epi"].astype(np.int64)
        self.pacing = dict(zip(d["pacing_sites"].tolist(), d["pacing_nodes"].tolist()))
        self.body_tris = boundary_faces(self.tets)[0]


def label_blood(fine):
    """Torso tetrahedra inside the closed epicardium are blood."""
    epi_points, epi_tris, _ = compact(fine.heart_points, fine.epi)
    h = float(np.median(np.linalg.norm(epi_points[epi_tris[:, 1]] - epi_points[epi_tris[:, 0]], axis=1)))
    closed_points, closed_tris, _, _ = close_surface(epi_points, epi_tris, h)

    # only the tetrahedra in the bounding box of the heart are tested
    conductor = np.where(fine.region != MYOCARDIUM)[0]
    centroids = fine.points[fine.tets[conductor]].mean(1)
    in_box = np.all((centroids >= closed_points.min(0)) & (centroids <= closed_points.max(0)), axis=1)
    inside = conductor[in_box][points_inside(centroids[in_box], closed_points, closed_tris)]
    fine.region[inside] = BLOOD


def _gmsh_start(name, h):
    gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(name)
    options = {"Mesh.MeshSizeMin": h, "Mesh.MeshSizeMax": h, "Mesh.MeshSizeFromPoints": 0, "Mesh.MeshSizeExtendFromBoundary": 0,
               "Mesh.MeshSizeFromCurvature": 0, "Mesh.Algorithm": 6, "General.NumThreads": 1}
    for option, value in options.items():
        gmsh.option.setNumber(option, value)


def _gmsh_triangles():
    tags, coords, _ = gmsh.model.mesh.getNodes()
    _, connectivity = gmsh.model.mesh.getElementsByType(2)
    local = np.full(int(tags.max()) + 1, -1)
    local[tags.astype(int)] = np.arange(len(tags))
    return compact(coords.reshape(-1, 3), local[connectivity.astype(int).reshape(-1, 3)])[:2]


def remesh_surface(points, tris, h):
    """Remesh a surface with mesh width h (gmsh), orientation as the input surface."""
    _gmsh_start("remesh", h)
    try:
        gmsh.model.addDiscreteEntity(2, 1)
        gmsh.model.mesh.addNodes(2, 1, np.arange(1, len(points) + 1), np.asarray(points, float).ravel())
        gmsh.model.mesh.addElementsByType(1, 2, [], (tris + 1).ravel())
        gmsh.model.mesh.classifySurfaces(np.pi, True, True, np.pi)
        gmsh.model.mesh.createGeometry()
        gmsh.model.mesh.generate(2)
        new_points, new_tris = _gmsh_triangles()
    finally:
        gmsh.finalize()

    # flip the new triangles if most of them point against the closest input triangles
    source = tris[to_polydata(points, tris).find_closest_cell(new_points[new_tris].mean(1))]
    n_source = np.cross(points[source[:, 1]] - points[source[:, 0]], points[source[:, 2]] - points[source[:, 0]])
    n_new = np.cross(new_points[new_tris[:, 1]] - new_points[new_tris[:, 0]], new_points[new_tris[:, 2]] - new_points[new_tris[:, 0]])
    if ((n_source * n_new).sum(1) > 0).mean() < 0.5:
        new_tris = new_tris[:, [0, 2, 1]]
    return new_points, new_tris


def cap_loop(loop_points, h):
    """Triangulate a boundary loop in its best-fit plane and lift the interior nodes harmonically."""
    n = len(loop_points)
    center = loop_points.mean(0)
    _, _, frame = np.linalg.svd(loop_points - center)
    xy, height = (loop_points - center) @ frame[:2].T, (loop_points - center) @ frame[2]

    # planar triangulation with the loop nodes as the only boundary nodes
    _gmsh_start("cap", h)
    try:
        corners = [gmsh.model.geo.addPoint(x, y, 0.0, h) for x, y in xy]
        lines = [gmsh.model.geo.addLine(corners[k], corners[(k + 1) % n]) for k in range(n)]
        gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop(lines)])
        for line in lines:
            gmsh.model.geo.mesh.setTransfiniteCurve(line, 2)
        gmsh.model.geo.synchronize()
        gmsh.model.mesh.generate(2)
        plane_points, tris = _gmsh_triangles()
    finally:
        gmsh.finalize()

    # renumber: loop nodes first (in loop order), then the interior nodes
    dist, loop_index = cKDTree(xy).query(plane_points[:, :2])
    on_loop = dist < 1e-6 * max(1.0, np.abs(xy).max())
    n_interior = int((~on_loop).sum())
    order = np.empty(len(plane_points), int)
    order[on_loop] = loop_index[on_loop]
    order[~on_loop] = n + np.arange(n_interior)
    tris = order[tris]
    planar = np.zeros((n + n_interior, 3))
    planar[order] = plane_points

    # height above the plane: harmonic, equal to the loop heights on the boundary
    z = np.zeros(n + n_interior)
    z[:n] = height
    if n_interior:
        K = stiffness_tri(planar, tris).tocsr()
        interior = np.arange(n, n + n_interior)
        z[interior] = spsolve(K[interior][:, interior].tocsc(), -K[interior][:, :n] @ height)

    lifted = center + planar[:, :1] * frame[0] + planar[:, 1:2] * frame[1] + z[:, None] * frame[2]
    return lifted[n:], tris


def close_surface(epi_points, epi_tris, h):
    """Close the basal opening of the epicardium by a cap, the epicardial nodes come first."""
    points, tris, markers = [epi_points], [epi_tris], [np.full(len(epi_tris), MARK_EPI)]
    n_nodes = len(epi_points)
    for loop in boundary_loops(epi_tris):
        interior, cap_tris = cap_loop(epi_points[loop], h)
        cap_tris = np.r_[loop, n_nodes + np.arange(len(interior))][cap_tris]

        # the cap must be oriented like the epicardium
        if (int(loop[0]), int(loop[1])) in set(map(tuple, directed_edges(cap_tris).tolist())):
            cap_tris = cap_tris[:, [0, 2, 1]]

        points.append(interior)
        tris.append(cap_tris)
        markers.append(np.full(len(cap_tris), MARK_CAP))
        n_nodes += len(interior)
    return np.vstack(points), np.vstack(tris), np.concatenate(markers), len(epi_points)


def build_coarse_geometry(fine, h, minratio=1.2, max_volume=2000.0):
    """Coarse epicardium (mesh width h), closed by a cap, and the torso mesh between it and the body surface.
    Torso node order: closed epicardium, body surface, interior."""
    epi_points, epi_tris, _ = compact(fine.heart_points, fine.epi)
    coarse_points, coarse_tris = remesh_surface(epi_points, epi_tris, h)
    gamma_points, gamma_tris, marker, n_epi = close_surface(coarse_points, coarse_tris, h)
    body_points, body_tris, _ = compact(fine.points, fine.body_tris)

    # hole of the torso mesh: the myocardial node farthest from the closed epicardium
    candidates = fine.heart_points[np.abs(fine.transversal - 0.5) < 0.2]
    candidates = candidates[points_inside(candidates, gamma_points, gamma_tris)]
    hole = candidates[np.argmax(cKDTree(gamma_points).query(candidates)[0])]

    # tetrahedral torso mesh between the closed epicardium and the body surface
    n_gamma = len(gamma_points)
    tg = tetgen.TetGen(np.vstack([gamma_points, body_points]), np.vstack([gamma_tris, body_tris + n_gamma]).astype(np.int32))
    tg.add_hole(np.asarray(hole, float))
    nodes, tets, *_ = tg.tetrahedralize(plc=True, quality=True, minratio=minratio, nobisect=True, fixedvolume=True, maxvolume=max_volume)
    nodes = np.asarray(nodes, float)
    tets = orient_tets(nodes, np.asarray(tets, int))

    # body surface of the torso mesh: all boundary faces that are not on the closed epicardium
    faces, _ = boundary_faces(tets)
    row = np.dtype((np.void, 3 * faces.itemsize))
    on_gamma = np.isin(np.sort(faces, 1).view(row).ravel(), np.sort(gamma_tris, 1).astype(faces.dtype).view(row).ravel())
    mesh_body_tris = faces[~on_gamma]

    # tetgen may add Steiner points on the body surface, they are moved behind the body nodes
    n_body = len(body_points)
    steiner = np.setdiff1d(np.unique(mesh_body_tris), np.arange(n_gamma, n_gamma + n_body))
    if len(steiner):
        rest = np.setdiff1d(np.arange(n_gamma + n_body, len(nodes)), steiner)
        order = np.concatenate([np.arange(n_gamma + n_body), steiner, rest])
        new_index = np.empty_like(order)
        new_index[order] = np.arange(len(order))
        nodes, tets, mesh_body_tris = nodes[order], new_index[tets], new_index[mesh_body_tris]
        n_body += len(steiner)

    return dict(surf_points=gamma_points, surf_tris=gamma_tris, tri_marker=marker, n_epi=n_epi, epi_points=gamma_points[:n_epi],
                epi_tris=gamma_tris[marker == MARK_EPI], torso_points=nodes, torso_tets=tets, n_body=n_body, body_tris=mesh_body_tris)
