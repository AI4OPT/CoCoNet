"""Reference: E. English and C. Lippert, "JAPAN: Joint adaptive prediction areas with normalising flow", ICLR 2026.

JAPAN (English and Lippert, "JAPAN: Joint Adaptive Prediction Areas with Normalising Flow", ICLR 2026),
implemented from the paper.

A conditional RealNVP density p(r | x) of the residual (the flow of contra.py). Score log p(r | x), region
{r : log p(r | x) >= tau}. Since F(x) is fixed, log p(y | x) = log p(y - F(x) | x).
Volume (Prop. 3): Area(x) = (1/N) sum_i 1{log p(y_i | x) >= tau} / p(y_i | x), y_i = t(z_i, x), z_i ~ N(0, I),
the same draws for every x, N = 3000 * 2^j doubled until the size changes by less than 0.1%.
"""

import math

import numpy as np
import torch


@torch.no_grad()
def log_density(m, x, r, chunk=8192):
    out = []
    for st in range(0, len(x), chunk):
        xt = torch.as_tensor(np.asarray(x[st:st + chunk], float), dtype=torch.float32)
        rt = torch.as_tensor(np.asarray(r[st:st + chunk], float), dtype=torch.float32)
        out.append(m.log_prob(rt, xt).double().numpy())
    return np.concatenate(out)


@torch.no_grad()
def _block_logsum(m, x, tau, Z, device, chunk):
    """Per x: log sum over the draws Z of 1{lp >= tau} exp(-lp) (-inf when no draw is inside)."""
    d = Z.shape[1]
    lpz = -0.5 * (Z.double() ** 2).sum(1) - 0.5 * d * math.log(2 * math.pi)
    out = np.empty(len(x))
    for st in range(0, len(x), chunk):
        xt = torch.as_tensor(np.asarray(x[st:st + chunk], float), dtype=torch.float32, device=device)
        k = len(xt)
        _, ld = m.to_output(Z.repeat(k, 1), xt.repeat_interleave(len(Z), dim=0))
        lp = lpz.repeat(k).view(k, len(Z)) - ld.double().view(k, len(Z))
        w = torch.where(torch.isfinite(lp) & (lp >= tau), -lp, torch.full_like(lp, -math.inf))
        out[st:st + k] = torch.logsumexp(w, dim=1).cpu().numpy()
    return out


def areas(m, x, tau, seed, device="cpu", block=3000, max_level=8, tol_pct=0.1, chunk=64):
    """Blocks of `block` Gaussian draws shared by every x: block 0 from default_rng(seed), block b from
    default_rng([seed, b]). Returns (area per x, zero where no draw is inside; draws; converged)."""
    d = m.d
    m = m.to(device)
    logS, nb, sizes, conv = np.full(len(x), -np.inf), 0, [], False
    while not conv and len(sizes) <= max_level:
        while nb < 2 ** len(sizes):
            g = np.random.default_rng(seed) if nb == 0 else np.random.default_rng([seed, nb])
            Z = torch.as_tensor(g.standard_normal((block, d)), dtype=torch.float32, device=device)
            logS = np.logaddexp(logS, _block_logsum(m, x, tau, Z, device, chunk))
            nb += 1
        a = np.exp(logS - math.log(nb * block))
        size = float(np.mean(a)) ** (1.0 / d)
        ch = (size / sizes[-1] - 1) * 100 if sizes else float("nan")
        conv = bool(sizes) and abs(ch) < tol_pct
        sizes.append(size)
    m.to("cpu")
    return a, nb * block, bool(conv)
