"""Reference: S. Braun, L. Aolaritei, M. I. Jordan and F. Bach, "Minimum volume conformal sets for multivariate
regression", Journal of the American Statistical Association, 2026 (arXiv:2503.19068).
Authors' code: https://github.com/ElSacho/MVCS

MVCS with its own learned centre: the paper's regression procedure (Section 5.1). The set is

    C(x; q) = { y : || Lambda(x) (y - f_theta(x)) ||_p <= q },    Lambda(x) = A(x) A(x)^T + ridge I,

with a centre network f_theta trained together with the matrix net A and one free exponent
p = max(|p_raw|, p_min). It is trained on the standardized responses y, not on residuals of the shared
point predictor F. Three stages:

    1. f_theta alone under MSE (warm-start learning rate), kept at its best validation MSE;
    2. f_theta frozen, A and p trained on the MVCS objective;
    3. everything jointly (the centre with its own learning rate).

Stages 2 and 3 share one Adam optimizer and one cosine schedule spanning both stages. The batch
threshold is the paper's r-th largest score, r = floor(alpha B). The kept model is the one with the
smallest validation objective over stages 2 and 3; each stage stops early after `patience` epochs
without improvement."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from baselines.mvcs import EPS, MvcsModel, MvcsScore, _mlp, p_norm, unit_ball_log_volume


@dataclass
class MvcsJointConfig:
    output_dim: int
    alpha: float
    hidden_dim: int            # matrix net and centre net
    n_layers: int
    ridge: float
    p_init: float
    p_min: float
    matrix_learning_rate: float
    p_learning_rate: float
    center_pretrain_learning_rate: float   # stage 1
    center_learning_rate: float            # stage 3
    batch_size: int
    stage1_epochs: int
    stage2_epochs: int
    stage3_epochs: int
    patience: int
    grad_clip_norm: float
    nonfinite_batch_tolerance: float
    seed: int


class MvcsJointModel(MvcsModel):
    def __init__(self, context_dim, output_dim, hidden_dim, n_layers, ridge, p_init, p_min):
        super().__init__(context_dim, output_dim, hidden_dim, n_layers, ridge, p_init, convex=False, p_min=p_min)
        self.center_net = _mlp(context_dim, output_dim, hidden_dim, n_layers)

    def center(self, xt):
        return self.center_net((xt - self.x_mean) / self.x_std)

    def loss(self, xt, residual, alpha):
        """The MVCS objective with the paper's batch threshold: the r-th largest score, r = floor(alpha B)."""
        k = self.output_dim
        sign, logdet = torch.linalg.slogdet(self.lambda_matrix(xt))
        if not bool(torch.all(sign > 0)):
            logdet = torch.full_like(logdet, float("-inf"))
        s = p_norm(torch.einsum("nij,nj->ni", self.lambda_matrix(xt), residual), self.exponent())
        b = int(s.shape[0])
        r = int(min(max(math.floor(alpha * b), 1), b))
        threshold = torch.topk(s, r, largest=True).values[-1]
        return (torch.logsumexp(-logdet, dim=0) + k * torch.log(threshold.clamp_min(EPS))
                + unit_ball_log_volume(self.exponent(), k))


class MvcsJointScore(MvcsScore):
    """Scores of standardized responses y around the model's own centre; the volume is the parent's."""

    def score(self, x, y):
        with torch.no_grad():
            c = self.model.center(self._xt(x)).numpy().astype(float)
        return super().score(x, np.asarray(y, dtype=float) - c)


def _validation_objective(model, x_v, y_v, alpha):
    model.eval()
    try:
        with torch.no_grad():
            return float(model.loss(x_v, y_v - model.center(x_v), alpha))
    except Exception:
        return float("nan")


def _mvcs_stage(model, opt, sched, x_t, y_t, x_v, y_v, frozen_center, n_epochs, first_epoch, cfg, best, history):
    """One stage on the MVCS objective. `frozen_center` is f_theta(x) of stage 2; None recomputes the
    centre inside the graph (stage 3). Epochs are numbered from `first_epoch`. Returns (best, n_batches,
    n_nonfinite)."""
    n = len(x_t)
    min_batch = max(4, math.ceil(1.0 / cfg.alpha))     # a batch needs enough rows for the order statistic
    n_batches = n_nonfinite = 0
    best_seen, since_improvement = float("inf"), 0
    for epoch in range(first_epoch, first_epoch + n_epochs):
        model.train()
        perm = torch.randperm(n)
        seen, running = 0, 0.0
        for start in range(0, n, cfg.batch_size):
            idx = perm[start:start + cfg.batch_size]
            if len(idx) < min_batch:
                continue
            xb, yb = x_t[idx], y_t[idx]
            residual = yb - (frozen_center[idx] if frozen_center is not None else model.center(xb))
            opt.zero_grad(set_to_none=True)
            loss = model.loss(xb, residual, cfg.alpha)
            n_batches += 1
            if not torch.isfinite(loss):
                n_nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_([t for g in opt.param_groups for t in g["params"]], cfg.grad_clip_norm)
            opt.step()
            seen += len(idx)
            running += float(loss.detach()) * len(idx)
        if seen > 0:
            sched.step()

        objective = _validation_objective(model, x_v, y_v, cfg.alpha)
        history.append({"stage": "matrix" if frozen_center is not None else "joint", "epoch": epoch,
                        "train_loss": running / max(seen, 1), "val_objective": objective, "p": float(model.exponent())})
        if np.isfinite(objective):
            if best is None or objective < best[0]:
                best = (objective, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})
            if objective < best_seen - 1e-9:
                best_seen, since_improvement = objective, 0
            else:
                since_improvement += 1
        else:
            since_improvement += 1
        if since_improvement >= cfg.patience:
            break
    return best, n_batches, n_nonfinite


def train_mvcs_joint(x, y, x_val, y_val, cfg):
    """x, y: D_score training part (standardized y); x_val, y_val: its validation part.
    Returns (MvcsJointScore, selected epoch of stages 2-3 (stage 3 starts at stage2_epochs), validation
    objective, per-epoch history)."""
    x = np.asarray(x, dtype=float).reshape(len(x), -1)
    torch.manual_seed(cfg.seed)
    model = MvcsJointModel(x.shape[1], cfg.output_dim, cfg.hidden_dim, cfg.n_layers, cfg.ridge, cfg.p_init, cfg.p_min)
    model.set_context_normalization(x)
    x_t = torch.as_tensor(x, dtype=torch.float32)
    y_t = torch.as_tensor(np.asarray(y, dtype=float), dtype=torch.float32)
    x_v = torch.as_tensor(np.asarray(x_val, dtype=float).reshape(len(x_val), -1), dtype=torch.float32)
    y_v = torch.as_tensor(np.asarray(y_val, dtype=float), dtype=torch.float32)
    n = len(x_t)
    history = []

    # stage 1: the centre under MSE, kept at its best validation MSE
    opt1 = torch.optim.Adam(model.center_net.parameters(), lr=cfg.center_pretrain_learning_rate)
    best_mse, best_center, since = float("inf"), None, 0
    for epoch in range(cfg.stage1_epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, cfg.batch_size):
            idx = perm[start:start + cfg.batch_size]
            opt1.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model.center(x_t[idx]), y_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.center_net.parameters(), cfg.grad_clip_norm)
            opt1.step()
        model.eval()
        with torch.no_grad():
            val_mse = float(nn.functional.mse_loss(model.center(x_v), y_v))
        history.append({"stage": "centre", "epoch": epoch, "val_mse": val_mse})
        if val_mse < best_mse - 1e-9:
            best_mse, since = val_mse, 0
            best_center = {k: v.detach().clone() for k, v in model.center_net.state_dict().items()}
        else:
            since += 1
            if since >= cfg.patience:
                break
    if best_center is not None:
        model.center_net.load_state_dict(best_center)
    model.eval()
    with torch.no_grad():
        center_fit = model.center(x_t)

    # stages 2 and 3: one Adam and one cosine schedule over both stages
    opt = torch.optim.Adam([{"params": list(model.matrix_net.parameters()), "lr": cfg.matrix_learning_rate},
                            {"params": [model.p], "lr": cfg.p_learning_rate}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.stage2_epochs + cfg.stage3_epochs, 1))

    # stage 2: centre frozen
    for t in model.center_net.parameters():
        t.requires_grad_(False)
    best, nb2, nf2 = _mvcs_stage(model, opt, sched, x_t, y_t, x_v, y_v, center_fit, cfg.stage2_epochs, 0,
                                 cfg, None, history)

    # stage 3: the centre joins the optimizer with its own learning rate (the schedule continues; the
    # scheduler needs a base learning rate for the new group)
    for t in model.center_net.parameters():
        t.requires_grad_(True)
    opt.add_param_group({"params": list(model.center_net.parameters()), "lr": cfg.center_learning_rate})
    factor = (1.0 + math.cos(math.pi * max(sched.last_epoch, 0) / max(sched.T_max, 1))) / 2.0
    sched.base_lrs.append(cfg.center_learning_rate / max(factor, 1e-12))
    best, nb3, nf3 = _mvcs_stage(model, opt, sched, x_t, y_t, x_v, y_v, None, cfg.stage3_epochs, cfg.stage2_epochs,
                                 cfg, best, history)

    if best is None:
        raise RuntimeError("no epoch had a finite validation objective")
    if (nf2 + nf3) / max(nb2 + nb3, 1) > cfg.nonfinite_batch_tolerance:
        raise RuntimeError(f"{nf2 + nf3}/{nb2 + nb3} training batches had a non-finite loss")
    objective, epoch, state = best
    model.load_state_dict(state)
    model.eval()
    return MvcsJointScore(model), epoch, objective, history
