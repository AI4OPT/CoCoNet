"""Reference: Z. Fang, A. Tan and J. Huang, "CONTRA: Conformal prediction region via normalizing flow
transformation", ICLR 2025.

CONTRA (Fang, Tan and Huang, "CONTRA: Conformal Prediction Region via Normalizing Flow Transformation",
ICLR 2025), residual variant (ResCONTRA, Section 3.4), implemented from the paper.

A conditional RealNVP t(., x) maps a standard Gaussian latent to the residual. Score ||t^-1(r, x)||,
region F(x) + t(B(0, q), x). Each coupling layer keeps half the coordinates and sets
z_2 = y_2 exp(u(y_1, x)) + v(y_1, x) with two separate networks u, v (2 x hidden ReLU); consecutive
layers swap the halves. The log-scale is bounded, u = a tanh(.), and the inputs are standardised.
Volume (Section 3.3): Vol(B(0, q)) times the mean of det J_t(z, x) over z uniform in the ball.

The flow code is shared with JAPAN (japan.py).
"""

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def _mlp(d_in, d_out, hidden, layers):
    mods, prev = [], d_in
    for _ in range(layers):
        mods += [nn.Linear(prev, hidden), nn.ReLU()]
        prev = hidden
    mods += [nn.Linear(prev, d_out)]
    return nn.Sequential(*mods)


class CouplingLayer(nn.Module):
    """mask = 1 on the coordinates passed through. The output layers of u and v start at zero."""

    def __init__(self, d, dx, mask, hidden, layers, scale_fn="tanh"):
        super().__init__()
        self.register_buffer("mask", mask.float().view(1, -1))
        self.scale_fn = scale_fn
        if scale_fn == "tanh":
            self.u_scale = nn.Parameter(torch.ones(1, d))
        self.u_net = _mlp(d + dx, d, hidden, layers)
        self.v_net = _mlp(d + dx, d, hidden, layers)
        for net in (self.u_net, self.v_net):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def _uv(self, y_masked, x):
        inp = torch.cat([y_masked, x], dim=1)
        keep = 1.0 - self.mask
        u = self.u_net(inp)
        if self.scale_fn == "tanh":
            u = self.u_scale * torch.tanh(u)
        return u * keep, self.v_net(inp) * keep

    def forward(self, y, x):
        u, v = self._uv(y * self.mask, x)
        z = y * self.mask + (1.0 - self.mask) * (y * torch.exp(u) + v)
        return z, u.sum(dim=1)

    def inverse(self, z, x):
        u, v = self._uv(z * self.mask, x)
        y = z * self.mask + (1.0 - self.mask) * ((z - v) * torch.exp(-u))
        return y, (-u).sum(dim=1)


class ConditionalRealNVP(nn.Module):
    def __init__(self, d, dx, n_layers, hidden, net_layers=2, scale_fn="tanh"):
        super().__init__()
        self.d, self.dx = int(d), int(dx)
        masks = [torch.ones(d) if d == 1 else torch.tensor([(j + i) % 2 for j in range(d)], dtype=torch.float32)
                 for i in range(n_layers)]
        self.layers = nn.ModuleList([CouplingLayer(d, dx, m, hidden, net_layers, scale_fn) for m in masks])
        self.register_buffer("x_mean", torch.zeros(1, dx))
        self.register_buffer("x_std", torch.ones(1, dx))

    def set_context_normalization(self, x):
        x = np.asarray(x, dtype=float).reshape(len(x), -1)
        self.x_mean.copy_(torch.as_tensor(x.mean(0, keepdims=True), dtype=self.x_mean.dtype))
        self.x_std.copy_(torch.as_tensor(np.maximum(x.std(0, keepdims=True), 1e-8), dtype=self.x_std.dtype))

    def _x(self, x):
        return (x - self.x_mean) / self.x_std

    def to_latent(self, y, x):
        xn, ld = self._x(x), torch.zeros(len(y), device=y.device, dtype=y.dtype)
        z = y
        for layer in self.layers:
            z, l = layer(z, xn)
            ld = ld + l
        return z, ld

    def to_output(self, z, x):
        xn, ld = self._x(x), torch.zeros(len(z), device=z.device, dtype=z.dtype)
        y = z
        for layer in reversed(self.layers):
            y, l = layer.inverse(y, xn)
            ld = ld + l
        return y, ld

    def log_prob(self, y, x):
        z, ld = self.to_latent(y, x)
        return -0.5 * (z ** 2).sum(dim=1) - 0.5 * self.d * math.log(2 * math.pi) + ld


@dataclass
class FlowConfig:
    n_layers: int
    hidden: int
    net_layers: int
    epochs: int
    lr: float
    batch_size: int
    seed: int
    scale_fn: str = "tanh"
    lr_decay: float = None      # ExponentialLR factor per epoch (JAPAN); None = constant


def train_flow(x, r, cfg, x_val, r_val, device="cpu"):
    """Maximum likelihood with Adam; the epoch with the lowest validation NLL is kept (m.best_epoch)."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    x_t = torch.as_tensor(np.asarray(x, float), dtype=torch.float32, device=device)
    r_t = torch.as_tensor(np.asarray(r, float), dtype=torch.float32, device=device)
    m = ConditionalRealNVP(r_t.shape[1], x_t.shape[1], cfg.n_layers, cfg.hidden, cfg.net_layers, cfg.scale_fn).to(device)
    m.set_context_normalization(np.asarray(x, float))
    opt = torch.optim.Adam(m.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=cfg.lr_decay) if cfg.lr_decay else None
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    xv_t = torch.as_tensor(np.asarray(x_val, float), dtype=torch.float32, device=device)
    rv_t = torch.as_tensor(np.asarray(r_val, float), dtype=torch.float32, device=device)
    best, best_state, best_ep = float("inf"), None, 0
    for ep in range(cfg.epochs):
        perm = torch.randperm(len(x_t), generator=g).to(device)
        for st in range(0, len(x_t), cfg.batch_size):
            idx = perm[st:st + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = -m.log_prob(r_t[idx], x_t[idx]).mean()
            if not torch.isfinite(loss):
                continue
            loss.backward()
            opt.step()
        if sched is not None:
            sched.step()
        with torch.no_grad():
            lp = m.log_prob(rv_t, xv_t)
            vnll = float(-lp.mean()) if bool(torch.isfinite(lp).all()) else float("inf")
        if vnll < best:
            best, best_state, best_ep = vnll, copy.deepcopy(m.state_dict()), ep + 1
    m.best_epoch = cfg.epochs
    if best_state is not None:
        m.load_state_dict(best_state)
        m.best_epoch = best_ep
    return m.eval()


@torch.no_grad()
def latent_norms(m, x, r, device="cpu", chunk=4096):
    out = []
    for st in range(0, len(x), chunk):
        xt = torch.as_tensor(np.asarray(x[st:st + chunk], float), dtype=torch.float32, device=device)
        rt = torch.as_tensor(np.asarray(r[st:st + chunk], float), dtype=torch.float32, device=device)
        z, _ = m.to_latent(rt, xt)
        out.append(z.double().norm(dim=1).cpu().numpy())
    return np.concatenate(out)


def log_ball_volume(radius, d):
    return d * math.log(radius) + 0.5 * d * math.log(math.pi) - math.lgamma(d / 2 + 1)


@torch.no_grad()
def _block_logsum(m, x, radius, d, seed, blk, block, chunk):
    """Per x: log sum of det J_t(z_b, x) over `block` fresh uniform draws z_b in the ball."""
    out = np.empty(len(x))
    g = torch.Generator()
    g.manual_seed(int(seed) * 1_000_003 + int(blk))
    for st in range(0, len(x), chunk):
        xt = torch.as_tensor(np.asarray(x[st:st + chunk], float), dtype=torch.float32)
        k = len(xt)
        u = torch.randn(k * block, d, generator=g, dtype=torch.float64)
        u = u / u.norm(dim=1, keepdim=True)
        rr = torch.rand(k * block, 1, generator=g, dtype=torch.float64) ** (1.0 / d)
        _, ld = m.to_output((u * radius * rr).float(), xt.repeat_interleave(block, dim=0))
        ld = ld.double().view(k, block)
        ld = torch.where(torch.isfinite(ld), ld, torch.full_like(ld, math.inf))
        out[st:st + k] = torch.logsumexp(ld, dim=1).cpu().numpy()
    return out


def volumes(m, x, radius, seed, block=2048, max_level=7, tol_pct=0.1, chunk=16):
    """Section 3.3 estimator with independent draws for every x, B = block * 2^j draws, doubled until the
    size (mean volume)^(1/d) changes by less than tol_pct at two consecutive doublings (CPU).
    Returns (volume per x, draws per x, converged)."""
    d = m.d
    m = m.to("cpu")
    lv = log_ball_volume(radius, d)
    logS, nb, sizes, conv = np.full(len(x), -np.inf), 0, [], False
    while not conv and len(sizes) <= max_level:
        while nb < 2 ** len(sizes):
            logS = np.logaddexp(logS, _block_logsum(m, x, radius, d, seed, nb, block, chunk))
            nb += 1
        v = np.exp(logS - math.log(nb * block) + lv)
        size = float(np.mean(v)) ** (1.0 / d) if np.isfinite(v).all() else float("inf")
        ch = (size / sizes[-1][0] - 1) * 100 if sizes and np.isfinite(size) else float("nan")
        conv = bool(sizes) and np.isfinite(ch) and abs(ch) < tol_pct and len(sizes) >= 2 and abs(sizes[-1][1]) < tol_pct
        sizes.append((size, ch))
    return v, nb * block, bool(conv)
