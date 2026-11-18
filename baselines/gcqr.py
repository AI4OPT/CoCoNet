"""Reference: A. Conrad, E. Moulines and J. Perez, "Geometric conformal prediction with spatial ranks and
multivariate quantiles", ICML 2026.

GCQR and GRCP (Conrad, Moulines and Perez, "Geometric Conformal Prediction with Spatial Ranks and
Multivariate Quantiles", ICML 2026), implemented from the paper.

GCQR. A partially input-convex potential psi(x, u) + mu/2 ||u||^2 gives the vector quantile
Q(x, u) = grad_u psi(x, u), trained with the geometric-quantile loss ||z - q|| - ||z|| - <u, q>,
U uniform in the unit ball. The score is the signed distance of r to the boundary of the base region
Q(x, (1 - alpha) B), found by a search on the sphere (best of M candidates, then 30 Adam steps at lr
0.05); the inside test is a projected search in the ball. Volume: the ball Monte Carlo of App. L.2.

GRCP. Kernel-weighted spatial rank R(x, z) = sum_j w_j(x) (z - Z_j) / ||z - Z_j||, score ||R(x, r)||.
Volume: Monte Carlo in a ball around the weighted mean, grown until its outer shell holds no member.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ActNorm(nn.Module):
    """Per-feature affine with a positive scale, initialised from the first batch."""

    def __init__(self, n):
        super().__init__()
        self.log_s = nn.Parameter(torch.zeros(n))
        self.b = nn.Parameter(torch.zeros(n))
        self.register_buffer("init", torch.tensor(0))

    def forward(self, h):
        if self.training and int(self.init) == 0:
            with torch.no_grad():
                m, s = h.mean(0), h.std(0).clamp_min(1e-3)
                self.b.copy_(-m / s)
                self.log_s.copy_(-torch.log(s))
                self.init.fill_(1)
        return h * torch.exp(self.log_s) + self.b


class PICNN(nn.Module):
    def __init__(self, dx, du, hidden, layers, mu=0.01):
        super().__init__()
        self.mu, self.L = mu, layers
        self.ctx = nn.ModuleList([nn.Linear(dx if l == 0 else hidden, hidden) for l in range(layers)])
        outs = [hidden] * (layers - 1) + [1]
        ins = [None] + [hidden] * (layers - 1)
        self.Wz = nn.ParameterList([nn.Parameter(torch.randn(o, i) * 0.1) if i else None for o, i in zip(outs, ins)])
        self.gz = nn.ModuleList([nn.Linear(hidden if l else dx, i) if i else nn.Identity() for l, i in enumerate(ins)])
        self.Wu = nn.ModuleList([nn.Linear(du, o, bias=False) for o in outs])
        self.gu = nn.ModuleList([nn.Linear(hidden if l else dx, du) for l in range(layers)])
        self.Wc = nn.ModuleList([nn.Linear(hidden if l else dx, o) for l, o in enumerate(outs)])
        self.an = nn.ModuleList([ActNorm(o) for o in outs[:-1]])

    def potential(self, x, u):
        c, z = x, None
        for l in range(self.L):
            h = self.Wu[l](u * self.gu[l](c)) + self.Wc[l](c)
            if z is not None:
                h = h + F.linear(z * F.softplus(self.gz[l](c)), F.softplus(self.Wz[l]))
            if l < self.L - 1:
                z = F.softplus(self.an[l](h))
                c = F.elu(self.ctx[l](c))
            else:
                z = h
        return z.squeeze(-1) + 0.5 * self.mu * (u ** 2).sum(-1)

    def Q(self, x, u, create_graph=False):
        with torch.enable_grad():
            if not u.requires_grad:
                u = u.detach().requires_grad_(True)
            psi = self.potential(x, u)
            g, = torch.autograd.grad(psi.sum(), u, create_graph=create_graph)
        return g


def unif_ball(n, d, gen=None):
    v = torch.randn(n, d, generator=gen)
    v = v / v.norm(dim=1, keepdim=True)
    return v * torch.rand(n, 1, generator=gen) ** (1.0 / d)


def gq_loss(model, x, z, u):
    q = model.Q(x, u, create_graph=True)
    return ((z - q).norm(dim=1) - z.norm(dim=1) - (u * q).sum(1)).mean()


def train(x_tr, z_tr, x_va, z_va, hidden, layers, lr, mu, epochs, batch, patience, seed):
    """Adam on the geometric-quantile loss; the epoch with the lowest validation loss is kept."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    X, Z = torch.as_tensor(x_tr, dtype=torch.float32), torch.as_tensor(z_tr, dtype=torch.float32)
    Xv, Zv = torch.as_tensor(x_va, dtype=torch.float32), torch.as_tensor(z_va, dtype=torch.float32)
    d = Z.shape[1]
    m = PICNN(X.shape[1], d, hidden, layers, mu)
    m.train()
    m.potential(X[:min(len(X), 1024)], unif_ball(min(len(X), 1024), d, g))      # ActNorm initialisation
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    Uv = unif_ball(len(Xv), d, torch.Generator().manual_seed(seed + 1))
    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            loss = gq_loss(m, X[idx], Z[idx], unif_ball(len(idx), d, g))
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        vl = float(sum(gq_loss(m, Xv[i:i + 2048], Zv[i:i + 2048], Uv[i:i + 2048]).detach() * len(Xv[i:i + 2048])
                       for i in range(0, len(Xv), 2048)) / len(Xv))
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
        if bad >= patience:
            break
    m.load_state_dict(best_state)
    m.eval()
    return m, best, ep + 1


def _search(model, x, y, r0, ball, M, steps, lr, gen):
    """min of ||y - Q(x, u)|| over ||u|| = r0 (ball=False) or ||u|| <= r0 (ball=True); returns (distance, u)."""
    B, d = y.shape
    if ball:
        cand = unif_ball(M, d, gen) * r0
    else:
        cand = torch.randn(M, d, generator=gen)
        cand = r0 * cand / cand.norm(dim=1, keepdim=True)
    xs = x.repeat_interleave(M, 0)
    us = cand.repeat(B, 1)
    with torch.no_grad():
        Qc = model.Q(xs, us).reshape(B, M, d)
    dist = (y[:, None, :] - Qc).norm(dim=2)
    v = cand[dist.argmin(1)].clone().requires_grad_(True)
    opt = torch.optim.Adam([v], lr=lr)
    for _ in range(steps):
        u = r0 * v / v.norm(dim=1, keepdim=True) if not ball else v
        loss = ((y - model.Q(x, u, create_graph=True)) ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ball:
            with torch.no_grad():
                n = v.norm(dim=1, keepdim=True)
                v.mul_(torch.clamp(r0 / n, max=1.0))
    with torch.no_grad():
        u = r0 * v / v.norm(dim=1, keepdim=True) if not ball else v
        dd = (y - model.Q(x, u)).norm(dim=1)
        return torch.minimum(dd, dist.min(1).values), u.detach()


def scores(model, x, y, r0, M=1024, steps=30, lr=0.05, batch=128, seed=0, eps=1e-3):
    """Signed distance to the boundary of Q(x, r0 B): positive outside, negative inside."""
    gen = torch.Generator().manual_seed(seed)
    X, Y = torch.as_tensor(np.asarray(x), dtype=torch.float32), torch.as_tensor(np.asarray(y), dtype=torch.float32)
    out = []
    for i in range(0, len(X), batch):
        xb, yb = X[i:i + batch], Y[i:i + batch]
        dbd, _ = _search(model, xb, yb, r0, False, M, steps, lr, gen)
        _, us = _search(model, xb, yb, r0, True, M, steps, lr, gen)
        inside = us.norm(dim=1) < r0 - eps
        out.append(torch.where(inside, -dbd, dbd).numpy())
    return np.concatenate(out).astype(float)


def volume(model, x_row, q, r0, d, N=2048, M_b=1024, seed=0):
    """Ball Monte Carlo of App. L.2 at one x: centroid and largest radius of M_b boundary points, plus |q|,
    times the margin 1 + 0.1 log(d + 1) / log 16. Returns (volume, fraction of the N draws inside)."""
    gen = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(np.asarray(x_row, dtype=np.float32).reshape(1, -1))
    s = torch.randn(M_b, d, generator=gen)
    s = r0 * s / s.norm(dim=1, keepdim=True)
    with torch.no_grad():
        B = model.Q(X.repeat(M_b, 1), s)
    c = B.mean(0)
    rh = float((B - c).norm(dim=1).max()) + abs(q)
    gam = 1.0 + 0.1 * math.log(d + 1) / math.log(16.0)
    xi = torch.randn(N, d, generator=gen)
    xi = xi / xi.norm(dim=1, keepdim=True)
    Y = c + gam * rh * xi * torch.rand(N, 1, generator=gen) ** (1.0 / d)
    A = scores(model, np.repeat(np.asarray(x_row).reshape(1, -1), N, 0), Y.numpy(), r0, seed=seed)
    frac = float(np.mean(A <= q))
    logvol = 0.5 * d * math.log(math.pi) - math.lgamma(d / 2 + 1) + d * math.log(gam * rh)
    return frac * math.exp(logvol), frac


class KernelRank:
    """GRCP: Gaussian-kernel weights on the inputs of D_score, bandwidth h."""

    def __init__(self, x_ref, z_ref, h):
        self.X = torch.as_tensor(np.asarray(x_ref), dtype=torch.float64)
        self.Z = torch.as_tensor(np.asarray(z_ref), dtype=torch.float64)
        self.h = float(h)

    def weights(self, x):
        D2 = torch.cdist(torch.as_tensor(np.asarray(x), dtype=torch.float64), self.X) ** 2
        return torch.softmax(-0.5 * D2 / self.h ** 2, dim=1)

    def rank_norm(self, x, z, W=None, chunk=256):
        """||R(x_i, z_i)||; with W given (one x, many z) the weights are shared."""
        z = torch.as_tensor(np.asarray(z), dtype=torch.float64)
        out = []
        for i in range(0, len(z), chunk):
            zb = z[i:i + chunk]
            diff = zb[:, None, :] - self.Z[None]
            unit = diff / diff.norm(dim=2, keepdim=True).clamp_min(1e-12)
            w = W.expand(len(zb), -1) if W is not None else self.weights(np.asarray(x)[i:i + chunk])
            out.append(torch.einsum("bn,bnd->bd", w, unit).norm(dim=1))
        return torch.cat(out).numpy()

    def volume(self, x_row, q, N=2048, seed=0, max_expand=12):
        """Returns (volume, fraction inside, whether the region still reaches the outer 10% shell).
        The ball grows by 1.6 until its outer shell holds no member; the volume always uses the radius
        that was sampled."""
        gen = np.random.default_rng(seed)
        W = self.weights(np.asarray(x_row).reshape(1, -1))
        d = self.Z.shape[1]
        c = (W @ self.Z).numpy().ravel()
        R = float(np.sqrt(((W.numpy().ravel()[:, None] * (self.Z.numpy() - c) ** 2).sum(0)).sum())) * 3.0 + 1e-9
        for k in range(max_expand):
            xi = gen.standard_normal((N, d))
            xi /= np.linalg.norm(xi, axis=1, keepdims=True)
            rad = gen.random(N) ** (1.0 / d)
            Y = c + R * xi * rad[:, None]
            inside = self.rank_norm(None, Y, W=W) <= q
            edge = bool((inside & (rad > 0.9)).any())
            if not edge or k == max_expand - 1:
                break
            R *= 1.6
        logvol = 0.5 * d * math.log(math.pi) - math.lgamma(d / 2 + 1) + d * math.log(R)
        return float(inside.mean() * math.exp(logvol)), float(inside.mean()), edge


def median_distance(x):
    """Median pairwise distance between two fixed random subsets of 500 inputs."""
    a = x[np.random.default_rng(0).choice(len(x), min(len(x), 500), replace=False)]
    b = x[np.random.default_rng(1).choice(len(x), min(len(x), 500), replace=False)]
    return np.median(np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)))
