import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter1d


def star_weights(tris, areas, n):
    """W (n, n_tris): W_iT = |T| / sum_{T' containing i} |T'|."""
    W = sp.csr_matrix((np.repeat(areas, 3), (tris.ravel(), np.repeat(np.arange(len(tris)), 3))), shape=(n, len(tris)))
    return sp.diags(1.0 / np.asarray(W.sum(1)).ravel()) @ W


def activation_map(U, times, heart, sigma_ms=10.0):
    """Activation times tau_i = argmin_t d_t u~_i(t) g_i(t) (Schuler et al. 2022) with u~ the potential smoothed in time
    by a Gaussian of std sigma_ms and g_i the area-weighted mean of the gradient magnitudes of the triangles at node i.
    NaN where the indicator is flat or never negative."""
    dt = float(times[1] - times[0])

    def smooth(X):
        return gaussian_filter1d(np.asarray(X, float), sigma_ms / dt, axis=-1, mode="nearest", truncate=4.0)

    # smoothed potential and the mean gradient magnitude at every node
    Us = smooth(U)
    gv = smooth(heart["G"] @ U).reshape(-1, 3, U.shape[1])
    g = star_weights(heart["tris"], heart["areas"], U.shape[0]) @ np.linalg.norm(gv, axis=1)

    # central differences in time, one-sided at the ends
    Dt = np.empty_like(Us)
    Dt[:, 1:-1] = (Us[:, 2:] - Us[:, :-2]) / (times[2:] - times[:-2])
    Dt[:, 0], Dt[:, -1] = (Us[:, 1] - Us[:, 0]) / dt, (Us[:, -1] - Us[:, -2]) / dt

    # most negative product of both factors, without the first and last time step
    W = (Dt * g)[:, 1:-1]
    k = np.argmin(W, axis=1)
    tau = times[1 + k].astype(float)
    flat = np.ptp(W, axis=1) <= 1e-10 * max(np.abs(W).max(), 1e-300)
    tau[flat | (W[np.arange(len(W)), k] >= 0)] = np.nan
    return tau


def pearson(x, y):
    xc, yc = x - x.mean(), y - y.mean()
    den = np.sqrt((xc @ xc) * (yc @ yc))
    if den > 0:
        return float(xc @ yc / den)
    return float("nan")


def slowness_coefficient(t_rec, t_ref, heart, valid):
    """Pearson correlation of all 3N components of the slowness vectors (area-weighted vertex gradients of tau),
    on the triangles with three valid nodes (Schuler et al. 2022)."""
    T, a, n = heart["tris"], heart["areas"], len(t_ref)
    tri_ok = valid[T].all(1)

    # area weights of the valid triangles at every node
    S = sp.csr_matrix((np.repeat(a[tri_ok], 3), (T[tri_ok].ravel(), np.repeat(np.arange(tri_ok.sum()), 3))), shape=(n, tri_ok.sum()))
    s = np.asarray(S.sum(1)).ravel()
    node_ok = s > 0
    W = sp.diags(np.where(node_ok, 1.0 / np.where(node_ok, s, 1.0), 0.0)) @ S

    # vertex gradients of both maps
    G = sp.csr_matrix(heart["G"])[(3 * np.where(tri_ok)[0][:, None] + np.arange(3)).ravel()]
    vr = (W @ (G @ np.nan_to_num(t_rec)).reshape(-1, 3))[node_ok].ravel()
    vf = (W @ (G @ np.nan_to_num(t_ref)).reshape(-1, 3))[node_ok].ravel()
    return pearson(vr, vf)


def map_metrics(t_rec, t_ref, heart):
    """Relative L2 error (mass matrix), CC, SC, MAE and RMSE (ms) on the nodes where both maps are defined."""
    ok = np.isfinite(t_rec) & np.isfinite(t_ref)
    x, y = t_rec[ok], t_ref[ok]
    M = sp.csr_matrix(heart["M"])[ok][:, ok]
    e = x - y
    return dict(rel_l2=float(np.sqrt(e @ (M @ e) / (y @ (M @ y)))),
                cc=pearson(x, y),
                sc=slowness_coefficient(t_rec, t_ref, heart, ok),
                mae=float(np.mean(np.abs(e))),
                rmse=float(np.sqrt(np.mean(e ** 2))))
