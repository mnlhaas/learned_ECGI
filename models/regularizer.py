import numpy as np
import torch
import torch.nn as nn


def huber(x):
    a = x.abs()
    return torch.where(a < 1, 0.5 * a * a, a - 0.5)


def key(R, m):
    return f"{R:g}_{m}"


class LearnedRegularizer(nn.Module):
    """R(u) = sum_l int phi_l(|K_l u|) with geodesic steerable filters K_l and weakly convex potentials
    phi_l(s) = e^{w_l} [delta_l hub(s / delta_l) - rho delta~_l hub(s / delta~_l)].
    The filters come in blocks (R, m) of n_filters filters, each a normalized combination xi_l of J radial bumps."""

    def __init__(self, blocks, n_radial=4, n_filters=4, eps=1e-2, rho=0.9, wc_scale=4.0):
        super().__init__()
        self.blocks = [(float(R), int(m)) for R, m in blocks]
        self.J, self.eps, self.rho, self.wc_scale = n_radial, eps, rho, wc_scale
        self.rho_scale = 1.0                                                 # graduated nonconvexity: rho_scale * rho

        self.xi, self.w = nn.ParameterDict(), nn.ParameterDict()
        self.log_delta, self.log_delta_tilde = nn.ParameterDict(), nn.ParameterDict()

        # filter k of a block starts as radial bump k with small random changes
        rng = np.random.default_rng(0)
        for R, m in self.blocks:
            xi = np.eye(n_filters, n_radial) + 0.01 * rng.standard_normal((n_filters, n_radial))
            self.xi[key(R, m)] = nn.Parameter(torch.as_tensor(xi))
            self.w[key(R, m)] = nn.Parameter(torch.full((n_filters,), -6.0, dtype=torch.float64))
            self.log_delta[key(R, m)] = nn.Parameter(torch.zeros(n_filters, dtype=torch.float64))
        for R, m in self.blocks:
            self.log_delta_tilde[key(R, m)] = nn.Parameter(torch.zeros(n_filters, dtype=torch.float64))

    def magnitudes(self, u, ops, R, m):
        """Smoothed magnitudes sqrt(|K_l u|^2 + eps^2) - eps of one block, (n_filters, n, frames)."""
        Kr, Ki = ops["blocks"][(R, m)]
        n, k = ops["n"], u.shape[1]

        # normalized radial coefficients applied to the J basis filters
        xi = self.xi[key(R, m)]
        c = xi / torch.sqrt((xi * xi).sum(1, keepdim=True))
        gr = torch.einsum("fj,jnk->fnk", c, Kr(u).view(self.J, n, k))
        gi = torch.einsum("fj,jnk->fnk", c, Ki(u).view(self.J, n, k))

        return torch.sqrt(gr * gr + gi * gi + self.eps ** 2) - self.eps

    def block_energy(self, u, ops, R, m):
        k, v = key(R, m), (lambda x: x.view(-1, 1, 1))
        t = self.magnitudes(u, ops, R, m)

        # difference of two Huber functions, integrated with the lumped mass
        d, dt = v(torch.exp(self.log_delta[k])), v(torch.exp(self.log_delta_tilde[k]))
        phi = v(torch.exp(self.w[k])) * d * huber(t / d) - v(self.rho_scale * self.rho * torch.exp(self.w[k])) * dt * huber(t / dt)
        return (ops["d"].view(1, -1, 1) * phi).sum((0, 1))

    def energy(self, u, ops):
        """R(u) per frame (column of u)."""
        return sum(self.block_energy(u, ops, R, m) for R, m in self.blocks)

    @torch.no_grad()
    def project(self):
        """delta~_l >= delta_l after every update."""
        for k in self.log_delta_tilde:
            self.log_delta_tilde[k].copy_(torch.maximum(self.log_delta_tilde[k], self.log_delta[k]))

    @torch.no_grad()
    def calibrate(self, truths):
        """delta_l from the median filter magnitudes of the truths, every block with the same energy, delta~_l = wc_scale delta_l."""
        self.rho_scale = 0.0                                                 # the convex part only
        target = 1.0 / len(self.blocks)

        for R, m in self.blocks:
            k = key(R, m)

            # delta: median over the truths of the median magnitude of every filter
            med = []
            for u, ops in truths:
                med.append(self.magnitudes(u, ops, R, m).median(dim=1).values.median(dim=1).values.cpu().numpy())
            self.log_delta[k].copy_(torch.as_tensor(np.log(np.maximum(np.median(np.stack(med), 0), 1e-6))))

            # weight such that the block has the energy `target` at the truths
            self.w[k].zero_()
            E = np.mean([float(self.block_energy(u, ops, R, m).mean()) for u, ops in truths])
            self.w[k].fill_(float(np.log(target / E)))

        for k in self.log_delta_tilde:
            self.log_delta_tilde[k].copy_(self.log_delta[k] + float(np.log(self.wc_scale)))
        self.rho_scale = 1.0
