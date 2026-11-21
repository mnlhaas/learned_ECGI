import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import splu

from models.operators import to_torch_sparse


def tv_operators(heart, device):
    """lam-independent quantities of FEM-TV for one mesh. S' = S + sigma e_0 e_0^T fixes the constant mode."""
    t = lambda x: torch.as_tensor(np.asarray(x, float), device=device)
    A = t(heart["A"])
    S = sp.csr_matrix(heart["S"]).toarray()
    S[0, 0] += S.diagonal().mean()
    Sinv = torch.cholesky_inverse(torch.linalg.cholesky(t(S)))
    Y = Sinv @ A.T
    free = bool(heart.get("free_mean", False))

    pre = dict(A=A, d=t(heart["D"]), areas=t(heart["areas"]), G=to_torch_sparse(heart["G"], device),
               GT=to_torch_sparse(sp.csr_matrix(heart["G"]).T, device), Sinv=Sinv, Y=Y, AY=A @ Y, free=free, Sfull=None, A1=None)
    if free:
        pre["Sfull"], pre["A1"] = t(sp.csr_matrix(heart["S"]).toarray()), A.sum(1)
    return pre


def reconstruct_tv(z, lam, pre, gap_tol=1e-5, max_iter=200000, check_every=25, relax=1.6, warm=None):
    """FEM-TV min 1/2 ||A u - z||^2 + lam sum_T |T| |grad u|_T by ADMM on q = G u with over-relaxation and residual
    balancing, stopped when the certified relative duality gap of every frame is below gap_tol.
    warm: the state of a solve of the same data at another lam."""
    A, areas, G, GT, Sinv, Y, AY, free = (pre[k] for k in ("A", "areas", "G", "GT", "Sinv", "Y", "AY", "free"))
    device = A.device
    z = torch.as_tensor(np.asarray(z, float), device=device)
    nK = len(areas)
    w3 = areas.repeat_interleave(3)[:, None]
    Atz = A.T @ z
    eye = torch.eye(len(AY), device=device, dtype=AY.dtype)

    def gap(u, p):
        """Relative duality gap of every frame from a feasible dual point built from (u, p)."""
        y = z - A @ u
        if free:
            A1 = pre["A1"]
            y = y - A1[:, None] * (A1 @ y)[None, :] / (A1 @ A1)
        pt = p + w3 * (G @ (Sinv @ (A.T @ y - GT @ p)))

        # scale the dual point into the feasible set |p_T| <= lam |T|
        smax = (lam * areas[:, None] / torch.linalg.norm(pt.view(nK, 3, -1), dim=1).clamp_min(1e-300)).amin(0)
        yy, yz = (y * y).sum(0), (y * z).sum(0)
        s = (yz / yy.clamp_min(1e-300)).clamp(min=0).minimum(smax)

        P = 0.5 * ((A @ u - z) ** 2).sum(0) + lam * (areas[:, None] * torch.linalg.norm((G @ u).view(nK, 3, -1), dim=1)).sum(0)
        return (P - (s * yz - 0.5 * s * s * yy)) / P

    # start from zero or from the state of another lam (the scaled dual variable scales with lam)
    if warm is None:
        rho = 3.0 * lam
        q = torch.zeros(3 * nK, z.shape[1], device=device, dtype=torch.float64)
        w = torch.zeros_like(q)
    else:
        rho = warm["rho"]
        q = torch.as_tensor(warm["q"], device=device)
        w = torch.as_tensor(warm["w"], device=device) * (lam / warm["lam"])

    fac = None
    for it in range(max_iter):
        # u-update: (A^T A + rho S) u = A^T z + rho G^T W (q - w)
        if free:
            if fac is None:
                fac = torch.linalg.cholesky(A.T @ A + rho * pre["Sfull"])
            u = torch.cholesky_solve(Atz + rho * (GT @ (w3 * (q - w))), fac)
        else:
            if fac is None:
                fac = torch.linalg.cholesky(rho * eye + AY)
            x = Sinv @ (Atz + rho * (GT @ (w3 * (q - w))))
            u = (x - Y @ torch.cholesky_solve(A @ x, fac)) / rho

        # q-update: shrinkage of the over-relaxed gradients, then the dual update
        Gu = G @ u
        v = relax * Gu + (1.0 - relax) * q + w
        nv = torch.linalg.norm(v.view(nK, 3, -1), dim=1)
        q_old = q
        q = (v.view(nK, 3, -1) * (1.0 - (lam / rho) / nv.clamp_min(1e-300)).clamp(min=0)[:, None]).reshape(v.shape)
        w = v - q

        if it % check_every == 0 or it == max_iter - 1:
            if bool((gap(u, rho * w3 * w) < gap_tol).all()):
                break

            # residual balancing
            r = torch.sqrt((w3 * (Gu - q) ** 2).sum()) / max(float(torch.sqrt((w3 * Gu ** 2).sum())), float(torch.sqrt((w3 * q ** 2).sum())), 1e-300)
            s = torch.linalg.norm(GT @ (w3 * (q - q_old))) / torch.linalg.norm(GT @ (w3 * w)).clamp_min(1e-300)
            if r > 10 * s or s > 10 * r:
                f = 2.0 if r > s else 0.5
                rho, w, fac = rho * f, w / f, None

    if not free:
        d = pre["d"]
        u = u - (d[:, None] * u).sum(0, keepdim=True) / d.sum()
    return u.cpu().numpy(), dict(lam=lam, rho=rho, q=q.cpu().numpy(), w=w.cpu().numpy())


def reconstruct_tikhonov(heart, z, lam):
    """First-order Tikhonov min 1/2 ||A u - z||^2 + lam/2 u^T S u (Woodbury; a tiny multiple of M fixes the constant)."""
    A, d = np.asarray(heart["A"], float), np.asarray(heart["D"], float)
    M, S = sp.csr_matrix(heart["M"]), sp.csr_matrix(heart["S"])

    Q = lam * (S + 1e-10 * (S.diagonal().max() / M.diagonal().max()) * M)
    QiAt = splu(Q.tocsc()).solve(np.ascontiguousarray(A.T))
    u = QiAt @ np.linalg.solve(np.eye(A.shape[0]) + A @ QiAt, z)

    if heart.get("free_mean", False):
        return u
    return u - (d @ u) / d.sum()
