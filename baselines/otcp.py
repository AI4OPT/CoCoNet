"""Reference: G. Thurin, K. Nadjahi and C. Boyer, "Optimal transport-based conformal prediction", ICML 2025.
Authors' code: https://github.com/gauthierthurin/OTCP (cloned by scripts/get_otcp.sh at commit a0a991f).

OT-CP and OT-CP+ (Thurin, Nadjahi and Boyer, "Optimal Transport-based Conformal Prediction", ICML 2025), run
with the authors' own code (fetch it with `bash scripts/get_otcp.sh`, which clones their repository at a
fixed commit into third_party/OTCP). Their functions.py is imported unchanged.

OT-CP:  MultivQuantileTreshold on the calibration scores (global Monge-Kantorovich ranks).
OT-CP+: MultivQuantileTreshold_Adaptive with k nearest neighbours in x, and per test point
        ConditionalRank_Adaptive, as in their notebook's SetCoverage.
Volume: their get_volume_QR (uniform draws of 1e4 in the bounding box of the reference scores), called
again until at least `min_hits` draws fall in the region (at most `max_calls` calls). The region is a
union of Laguerre cells and is unbounded when one of its grid points is a vertex of the grid's convex
hull; the box volume is then a lower bound.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.stats import qmc

AUTHORS_CODE = Path(__file__).resolve().parents[1] / "third_party" / "OTCP"


def authors_module():
    """Import the authors' functions.py from third_party/OTCP. It is imported here, not at the top of the
    file, so the rest of the repository runs without it; only otcp / otcp_plus need it."""
    if not AUTHORS_CODE.is_dir():
        raise SystemExit("OT-CP needs the authors' code: run `bash scripts/get_otcp.sh` first")
    if str(AUTHORS_CODE) not in sys.path:
        sys.path.insert(0, str(AUTHORS_CODE))
    import functions
    return functions


def seed_halton(ot, seed):
    """Their sample_grid draws a scrambled Halton sequence without a seed; give it the run's seed."""
    ot.qmc = type("Q", (), {"Halton": staticmethod(lambda d, _s=seed, **kw: qmc.Halton(d=d, seed=_s))})


def n_neighbors(n_cal, n_rows):
    """k = n_cal / 10 for datasets of at most 1500 rows, else sqrt(n_cal) (their App. D.2 and notebook)."""
    return int(n_cal * 0.1) if n_rows <= 1500 else int(n_cal ** 0.5)


def volume(thr, mu, psi, box, min_hits, max_calls, N=int(1e4)):
    """get_volume_QR repeated until min_hits draws land in the region. The draws are theirs (numpy global
    generator, same order and shape); the membership ||T0(v)|| <= thr is evaluated in float64 torch, which
    gives the same hits as their RankFunc. Returns (volume, hits, draws)."""
    Mx, mn = np.max(box, axis=0), np.min(box, axis=0)
    scale = float(np.prod(Mx - mn))
    if scale <= 0:
        return 0.0, 0, 0
    MU = torch.as_tensor(mu, dtype=torch.float64)
    PSI = torch.as_tensor(psi, dtype=torch.float64)
    NR = torch.linalg.norm(MU, dim=1)
    hits, calls = 0, 0
    while calls < max_calls:
        v = mn + np.random.random((N, mu.shape[1])) * (Mx - mn)
        calls += 1
        V = torch.as_tensor(v, dtype=torch.float64)
        hits += int((NR[torch.argmax(V @ MU.T - PSI, dim=1)] <= thr).sum())
        if hits >= min_hits:
            break
    return hits / (calls * N) * scale, hits, calls * N


def _is_vertex(mu, j):
    A = np.delete(mu, j, axis=0) - mu[j]
    r = linprog(np.zeros(mu.shape[1]), A_ub=A, b_ub=-np.ones(len(A)), bounds=[(None, None)] * mu.shape[1], method="highs")
    return r.status == 0


def unbounded(mu, thr):
    nr = np.linalg.norm(mu, axis=1)
    idx = np.where(nr <= thr + 1e-12)[0]
    return any(_is_vertex(mu, j) for j in idx[np.argsort(-nr[idx])])
