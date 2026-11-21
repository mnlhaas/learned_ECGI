import time

import numpy as np
import torch
from scipy.optimize import minimize


def gauge(u, d, free=False):
    """Remove the D-weighted mean of every frame (A and R do not see constants), unless the mean is free."""
    if free:
        return u
    return u - (d[:, None] * u).sum(0, keepdim=True) / d.sum()


def project(g, d, free=False):
    """Gradient on the zero-mean subspace (the D-weighted mean of u is fixed), unless the mean is free."""
    if free:
        return g
    return g - d[:, None] * g.sum(0, keepdim=True) / d.sum()


def objective_and_grad(model, ops, u, z, lam, create_graph=False):
    """J(u) = 1/2 ||A u - z||^2 + lam R(u) per frame and its gradient."""
    if not u.requires_grad:
        u = u.detach().requires_grad_(True)
    r = ops["A"] @ u - z
    J = 0.5 * (r * r).sum(0) + lam * model.energy(u, ops)
    (g,) = torch.autograd.grad(J.sum(), u, create_graph=create_graph)
    return J, g


def lbfgs(model, ops, z, lam, x0, gtol, max_iter, maxcor, restarts):
    """L-BFGS (scipy) from x0, restarted until ||P grad J|| / ||A^T z|| <= gtol."""
    d, n, k, free = ops["d"], ops["n"], z.shape[1], ops["free_mean"]
    scale = float(torch.linalg.norm(ops["A"].T @ z))

    def fg(v):
        J, g = objective_and_grad(model, ops, torch.as_tensor(v.reshape(n, k), device=z.device), z, lam)
        return float(J.sum()), g.detach().cpu().numpy().ravel()

    if x0 is None:
        x = np.zeros(n * k)
    else:
        x = x0.detach().cpu().numpy().ravel()

    its = 0
    for _ in range(restarts):
        options = dict(maxiter=max_iter, maxfun=2 * max_iter, gtol=0, ftol=1e-16, maxcor=maxcor)
        res = minimize(fg, x, jac=True, method="L-BFGS-B", options=options)
        its += int(res.nit)

        # relative stationarity on the zero-mean subspace, otherwise restart from the current point
        u = gauge(torch.as_tensor(res.x.reshape(n, k), device=z.device), d, free)
        _, g = objective_and_grad(model, ops, u, z, lam)
        stat = float(torch.linalg.norm(project(g, d, free)) / scale)
        if stat <= gtol:
            break
        x = u.cpu().numpy().ravel()

    return u.detach(), its


def reconstruct_learned(model, ops, z, lam, gtol=1e-9, max_iter=40000, maxcor=30, restarts=4, continuation=(0.0, 0.5, 1.0), stage_gtol=1e-6):
    """Graduated nonconvexity: the stages rho_scale = c_1 < ... < c_K = 1 from u = 0, each started at the previous
    minimizer, intermediate stages to stage_gtol."""
    x, its, t0 = None, 0, time.time()
    try:
        for j, c in enumerate(continuation):
            model.rho_scale = float(c)
            last = j == len(continuation) - 1
            x, it = lbfgs(model, ops, z, lam, x, gtol if last else stage_gtol, max_iter, maxcor, restarts)
            its += it
    finally:
        model.rho_scale = 1.0
    return x, dict(iterations=its, seconds=time.time() - t0)


def pooled_loss(x, u, M):
    """sum_frames ||x - u||_M^2 / sum_frames ||u||_M^2."""
    e = x - u
    return (e * (M @ e)).sum() / (u * (M @ u)).sum()


def hypergradient(model, ops, u_star, u_true, z, lam, tol=1e-8, max_iter=3000, chunk=32):
    """Adds dL/dtheta to the .grad of the model parameters by implicit differentiation, L = pooled_loss(u*(theta), u_true).
    The Hessian is block diagonal in time, so the adjoint systems H w = P grad L are solved by CG for `chunk` frames
    at a time (frames in lockstep), and dL/dtheta = -lam d/dtheta <grad R(u*), w>."""
    d, free = ops["d"], ops["free_mean"]

    # gradient of the loss with respect to the reconstruction
    uu = u_star.detach().requires_grad_(True)
    L = pooled_loss(uu, u_true, ops["M"])
    (gL,) = torch.autograd.grad(L, uu)

    P = lambda v: project(v, d, free)
    ridge = 1e-10 * float(torch.linalg.norm(ops["A"]) ** 2) / ops["n"]

    for c0 in range(0, u_star.shape[1], chunk):
        cols = slice(c0, c0 + chunk)
        b = P(gL[:, cols])
        b0 = float(torch.linalg.norm(b))
        if b0 == 0.0:
            continue

        # Hessian-vector products by double backward
        ug = u_star[:, cols].detach().requires_grad_(True)
        _, g = objective_and_grad(model, ops, ug, z[:, cols], lam, create_graph=True)
        Hv = lambda v: P(torch.autograd.grad(g, ug, grad_outputs=v, retain_graph=True)[0]) + ridge * v

        # CG for all frames of the chunk at once, frames with a vanishing residual are frozen
        w, r = torch.zeros_like(b), b.clone()
        p, rr = r.clone(), (r * r).sum(0)
        for it in range(max_iter):
            Ap = Hv(p)
            live = rr > 1e-30 * b0 ** 2
            al = torch.where(live, rr / torch.where(live, (p * Ap).sum(0), torch.ones_like(rr)), torch.zeros_like(rr))
            w, r = w + al * p, r - al * Ap
            rn = (r * r).sum(0)
            if float(rn.sum()) ** 0.5 <= tol * b0:
                break
            p, rr = r + torch.where(live, rn / torch.where(live, rr, torch.ones_like(rr)), torch.zeros_like(rr)) * p, rn
        del g, Hv

        # dL/dtheta = -lam d/dtheta <grad R(u*), w>
        w = gauge(w, d, free)
        ue = u_star[:, cols].detach().requires_grad_(True)
        (gR,) = torch.autograd.grad(model.energy(ue, ops).sum(), ue, create_graph=True)
        (-(lam * (gR * w).sum())).backward()

    return float(L)
