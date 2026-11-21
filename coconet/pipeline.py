"""One (dataset, seed, method) cell.

    prepare_data   load -> split D_pred / D_score / D_cal / D_test -> preprocess (fit on D_pred)
                   -> frozen point predictor F(x) -> residuals r = y - F(x)
    run_method     fit the method on D_score, calibrate the conformal threshold on D_cal
    evaluate       joint coverage and mean set volume on D_test (original target scale)
"""

import hashlib
import itertools
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy.stats import chi2, kstest

from coconet.conformal.calibration import conformal_threshold
from baselines import contra, gcqr, japan, otcp, pbs
from baselines.ellipsoid import GlobalEllipsoid, LocalEllipsoid
from baselines.empirical_copula import EmpiricalCopula
from baselines.mvcs_multi import MultiNormMvcs
from coconet.data.loaders import load_dataset
from coconet.data.preprocessing import Preprocessor
from coconet.data.splits import four_way_split, train_val_split
from coconet.models.icnn import ICNN
from coconet.models.mlp import MLP
from coconet.models.spline import SplineScore, compute_knots
from coconet.models.volume_estimator import Gauge, estimate_log_volumes, log_volume_converged, pick_budget
from coconet.training.lambda_search import search_lambdas
from baselines.train_mvcs import MvcsConfig, train_mvcs
from baselines.mvcs_joint import MvcsJointConfig, train_mvcs_joint
from coconet.training.train_point import PointTrainConfig, train_mlp
from coconet.training.train_score import TrainSettings
from coconet.utils import read_json, residual_sha, set_seed, sha256_file

REPO = Path(__file__).resolve().parents[1]
RAW_DIR = REPO / "data" / "raw"

MULTIVARIATE_METHODS = ("absolute_residual", "empirical_copula", "global_ellipsoid", "local_ellipsoid",
                        "mvcs", "spline", "spline_l1", "spline_lp", "icnn")
UNIVARIATE_METHODS = ("absolute_residual", "locally_weighted", "mvcs", "spline", "icnn")
# further baselines of the extended multivariate comparison
EXTRA_METHODS = ("mvcs_free", "mvcs_learned_center", "mvcs_multi", "mvcs_multi_free", "pbs", "gcqr", "grcp", "otcp",
                 "otcp_plus", "contra", "japan")
ALL_METHODS = MULTIVARIATE_METHODS + EXTRA_METHODS + ("locally_weighted",)


def methods_for(output_dim):
    return UNIVARIATE_METHODS if output_dim == 1 else MULTIVARIATE_METHODS + EXTRA_METHODS


# ------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------
@dataclass
class Data:
    dataset: str
    seed: int
    d: int
    input_dim: int
    x_score: np.ndarray        # D_score, training part
    r_score: np.ndarray
    x_val: np.ndarray          # D_score, validation part
    r_val: np.ndarray
    x_cal: np.ndarray
    r_cal: np.ndarray
    x_test: np.ndarray
    r_test: np.ndarray
    target_std: np.ndarray     # per-output std used for standardization (volumes are rescaled by its product)
    point_model: MLP
    n_pred: int
    n_score: int
    n_cal: int
    n_test: int
    row_fingerprint: str       # hash of the split row indices
    residual_sha: str          # hash of the test residuals: same value = same data and predictor
    max_rows: int
    point_predictor_file: str = ""
    y_score: np.ndarray = None  # standardized responses of the same rows (used only by mvcs_learned_center,
    y_val: np.ndarray = None    # which learns its own centre)
    y_cal: np.ndarray = None


def load_point_predictor(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = MLP(int(blob["input_dim"]), list(blob["hidden_dims"]), int(blob["output_dim"]))
    model.load_state_dict(blob["state_dict"])
    return model.eval()


def save_point_predictor(model, path):
    linear = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    torch.save({"input_dim": linear[0].in_features, "hidden_dims": [m.out_features for m in linear[:-1]],
                "output_dim": linear[-1].out_features,
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}, path)


def fit_point_predictor(x_pred, y_pred, cfg, seed):
    train_idx, val_idx = train_val_split(len(x_pred), cfg["split"]["pred_val"], seed)
    pp = cfg["point_predictor"]
    c = PointTrainConfig(hidden_dims=pp["hidden_dims"], output_dim=y_pred.shape[1],
                         batch_size=min(pp["batch_size"], max(len(train_idx), 1)),
                         learning_rate=pp["learning_rate"], weight_decay=pp["weight_decay"],
                         max_epochs=pp["max_epochs"], patience=pp["patience"], min_delta=pp["min_delta"], seed=seed)
    return train_mlp(x_pred[train_idx], y_pred[train_idx], x_pred[val_idx], y_pred[val_idx], c)


def prepare_data(dataset, seed, cfg, datasets_cfg, point_predictor_dir=None):
    """With `point_predictor_dir` the saved predictor <dir>/<dataset>__seed<S>.pt is loaded and
    the row fingerprint and residual hash in its .json are checked against this run; otherwise
    the predictor is fitted here."""
    set_seed(seed)
    ds = datasets_cfg[dataset]
    d = int(ds["output_dim"])
    max_rows = ds.get("max_rows")
    X, y, categorical = load_dataset(dataset, ds, RAW_DIR, max_rows, subsample_seed=int(cfg["row_sample_seed"]) + seed)
    if y.shape[1] != d:
        raise ValueError(f"{dataset}: {y.shape[1]} target columns, expected {d}")

    sp = cfg["split"]
    split = four_way_split(len(X), sp["pred"], sp["score"], sp["cal"], seed)
    idx = {"pred": split.pred, "score": split.score, "cal": split.cal, "test": split.test}
    Xs = {k: X.iloc[i].reset_index(drop=True) for k, i in idx.items()}
    ys = {k: y.iloc[i].reset_index(drop=True) for k, i in idx.items()}
    pre = Preprocessor(categorical).fit(Xs["pred"], ys["pred"])
    Xp = {k: pre.transform_features(v) for k, v in Xs.items()}
    yp = {k: pre.transform_target(v).reshape(len(Xp[k]), d) for k, v in ys.items()}
    fingerprint = hashlib.sha256(np.concatenate([split.pred, split.score, split.cal, split.test])
                                 .astype(np.int64).tobytes()).hexdigest()[:16]

    predictor_file, sidecar = "", None
    if point_predictor_dir is not None:
        pt = Path(point_predictor_dir) / f"{dataset}__seed{seed}.pt"
        js = pt.with_suffix(".json")
        if not pt.is_file() or not js.is_file():
            raise FileNotFoundError(f"point predictor missing: {pt} (+ .json)")
        sidecar = read_json(js)
        if sidecar["pt_sha256"] != sha256_file(pt):
            raise RuntimeError(f"{pt} does not match the sha256 in its sidecar")
        if sidecar["dataset"] != dataset or int(sidecar["seed"]) != seed or sidecar["max_rows"] != max_rows \
                or sidecar["row_fingerprint"] != fingerprint:
            raise RuntimeError(f"{js} belongs to other data (dataset, seed, row cap or split differ)")
        point_model = load_point_predictor(pt)
        predictor_file = str(pt)
    else:
        point_model = fit_point_predictor(Xp["pred"], yp["pred"], cfg, seed)

    with torch.no_grad():
        mu = {k: point_model(torch.as_tensor(Xp[k], dtype=torch.float32)).numpy().reshape(len(Xp[k]), d)
              for k in ("score", "cal", "test")}
    r = {k: yp[k] - mu[k] for k in mu}
    train_idx, val_idx = train_val_split(len(Xp["score"]), sp["score_val"], seed)
    r_sha = residual_sha(r["test"])
    if sidecar is not None and sidecar["residual_sha"] != r_sha:
        raise RuntimeError(f"{predictor_file}: residuals differ from the saved ones ({r_sha} vs "
                           f"{sidecar['residual_sha']}); the data or the predictor changed")
    return Data(dataset, seed, d, Xp["score"].shape[1],
                Xp["score"][train_idx], r["score"][train_idx], Xp["score"][val_idx], r["score"][val_idx],
                Xp["cal"], r["cal"], Xp["test"], r["test"],
                np.asarray(pre.target_std, dtype=float).reshape(-1), point_model,
                len(Xp["pred"]), len(Xp["score"]), len(Xp["cal"]), len(Xp["test"]),
                fingerprint, r_sha, max_rows, predictor_file,
                yp["score"][train_idx], yp["score"][val_idx], yp["cal"])


# ------------------------------------------------------------------------------------------
# a fitted method
# ------------------------------------------------------------------------------------------
@dataclass
class Fitted:
    method: str
    q_hat: float
    model: object
    volume: callable            # x -> set volume per row (standardized target scale)
    contains: callable          # (x, r) -> membership per row
    train_seconds: float
    n_params: int
    selected_epoch: int = -1
    extra: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    gauge: callable = None      # device -> (score(rows, r), rows, tau): the region for the shared volume estimator
    zero_volume_ok: bool = False  # Monte Carlo volumes that can be 0 at a single x


def _t(a):
    return torch.as_tensor(a, dtype=torch.float32)


def _row_indices(n, device):
    return torch.arange(n, dtype=torch.float32, device=device).unsqueeze(1)


def box_gauge(half_widths):
    """max_j |r_j| / h_j(x) for an axis-aligned box of half-widths h (rows = test-row indices)."""
    def make(device):
        h = torch.as_tensor(half_widths, dtype=torch.float32, device=device)
        return (lambda rows, r: (r.abs() / h[rows[:, 0].long()]).max(dim=1).values), _row_indices(len(h), device), 1.0
    return make


def run_absolute_residual(data, alpha):
    t0 = time.time()
    q = conformal_threshold(np.abs(data.r_cal).max(axis=1), alpha)
    d = data.d
    return Fitted("absolute_residual", q, None,
                  volume=lambda x: np.full(len(x), math.exp(d * math.log(2.0 * q))),
                  contains=lambda x, r: np.all(np.abs(r) <= q, axis=1),
                  train_seconds=time.time() - t0, n_params=0,
                  gauge=box_gauge(np.full((len(data.x_test), d), float(q))))


def run_locally_weighted(data, cfg, alpha):
    """Locally weighted split conformal (univariate): a second MLP regresses |r| on x, the score
    is |r| / rho(x). The MLP is fitted on the training part of D_score with its own
    validation carve-out (fixed seed 0)."""
    t0 = time.time()
    train_idx, val_idx = train_val_split(len(data.x_score), cfg["split"]["score_val"], seed=0)
    abs_r = np.abs(np.asarray(data.r_score, dtype=float).reshape(-1))
    pp = cfg["point_predictor"]
    c = PointTrainConfig(hidden_dims=pp["hidden_dims"], output_dim=1,
                         batch_size=min(pp["batch_size"], max(len(train_idx), 1)),
                         learning_rate=pp["learning_rate"], weight_decay=pp["weight_decay"],
                         max_epochs=pp["max_epochs"], patience=pp["patience"], min_delta=pp["min_delta"], seed=0)
    rho_model = train_mlp(data.x_score[train_idx], abs_r[train_idx].reshape(-1, 1),
                          data.x_score[val_idx], abs_r[val_idx].reshape(-1, 1), c)
    floor = float(cfg["locally_weighted"]["rho_floor"])

    def rho(x):
        with torch.no_grad():
            return np.clip(rho_model(_t(x)).numpy().reshape(-1), floor, None)

    train_seconds = time.time() - t0
    q = conformal_threshold(np.abs(np.asarray(data.r_cal, dtype=float).reshape(-1)) / rho(data.x_cal), alpha)
    return Fitted("locally_weighted", q, rho_model,
                  volume=lambda x: 2.0 * rho(x) * q,
                  contains=lambda x, r: np.abs(np.asarray(r, dtype=float).reshape(-1)) <= rho(x) * q,
                  train_seconds=train_seconds, n_params=sum(p.numel() for p in rho_model.parameters()))


def run_empirical_copula(data, cfg, alpha):
    c = cfg["empirical_copula"]
    t0 = time.time()
    model = EmpiricalCopula(data.d, c["beta"], c["log_epsilon"], c["normalizer"])
    model.fit(data.x_score, data.r_score, data.x_val, data.r_val)
    train_seconds = time.time() - t0
    model.calibrate(data.x_cal, data.r_cal, alpha)
    return Fitted("empirical_copula", float(model.u), model, volume=model.volume, contains=model.contains,
                  train_seconds=train_seconds, n_params=model.n_params(),
                  extra={"copula_u": model.u, "copula_q": model.q.tolist()},
                  gauge=box_gauge(model.half_widths(data.x_test)))


def tune_local_ellipsoid(data, cfg, alpha):
    """Choose (neighbor_fraction, local_weight) on D_score alone, with the selection rule of the learned
    scores. The training part of D_score is split again (score_val, seed 0): each candidate is fitted on
    the rest, calibrated on one half of the held-out part and evaluated on the other half. Among the
    candidates whose coverage is at least 1 - alpha - coverage_tolerance, the smallest log mean volume
    wins; if none qualifies, the smallest coverage gap wins."""
    e = cfg["ellipsoid"]
    fit_idx, held = train_val_split(len(data.x_score), cfg["split"]["score_val"], seed=0)
    cal_local, ev_local = train_val_split(len(held), 0.5, seed=0)
    cal_idx, ev_idx = held[cal_local], held[ev_local]
    target, floor = 1.0 - alpha, 1.0 - alpha - float(cfg["score_learning"]["coverage_tolerance"])
    best_key, best, candidates = None, None, []
    for nf in e["neighbor_fraction_grid"]:
        for lw in e["local_weight_grid"]:
            m = LocalEllipsoid(data.d, e["covariance_ridge"], lw, nf).fit(data.x_score[fit_idx], data.r_score[fit_idx])
            q = conformal_threshold(m.score(data.x_score[cal_idx], data.r_score[cal_idx]), alpha)
            cov = float(np.mean(m.score(data.x_score[ev_idx], data.r_score[ev_idx]) <= q))
            lv = np.asarray(m.log_volume(data.x_score[ev_idx], q), dtype=float)
            lv = lv[np.isfinite(lv)]
            log_mean_v = float(np.logaddexp.reduce(lv) - np.log(lv.size)) if lv.size else float("inf")
            ok, gap = cov >= floor, abs(cov - target)
            key = (0, log_mean_v, gap) if ok else (1, gap, log_mean_v)
            cand = {"neighbor_fraction": float(nf), "local_weight": float(lw), "validation_coverage": cov,
                    "validation_log_mean_volume": log_mean_v, "admissible": bool(ok)}
            candidates.append(cand)
            if best_key is None or key < best_key:
                best_key, best = key, cand
    return best, candidates


def run_ellipsoid(method, data, cfg, alpha):
    e = cfg["ellipsoid"]
    t0 = time.time()
    tuning = {}
    if method == "global_ellipsoid":
        model = GlobalEllipsoid(data.d, e["covariance_ridge"])
    else:
        best, candidates = tune_local_ellipsoid(data, cfg, alpha)
        tuning = {"neighbor_fraction": best["neighbor_fraction"], "local_weight": best["local_weight"],
                  "tuning_candidates": candidates}
        model = LocalEllipsoid(data.d, e["covariance_ridge"], best["local_weight"], best["neighbor_fraction"])
    model.fit(data.x_score, data.r_score)          # the chosen setting is refitted on all of D_score's training part
    train_seconds = time.time() - t0
    q = conformal_threshold(model.score(data.x_cal, data.r_cal), alpha)

    def gauge(device):
        """||L(x)^-1 r|| with the ellipsoid's own Cholesky factor L (rows = test-row indices)."""
        chol = model.chol if method == "global_ellipsoid" else model._chol(data.x_test)
        if chol.ndim == 2:
            chol = np.repeat(chol[None], len(data.x_test), axis=0)
        inv = torch.as_tensor(np.linalg.inv(chol), dtype=torch.float32, device=device)
        return (lambda rows, r: torch.einsum("nij,nj->ni", inv[rows[:, 0].long()], r).norm(dim=1)), \
            _row_indices(len(inv), device), q

    return Fitted(method, q, model, volume=lambda x: model.volume(x, q),
                  contains=lambda x, r: model.score(x, r) <= q,
                  train_seconds=train_seconds, n_params=model.n_params(),
                  extra={"num_neighbors": model.k, **tuning} if method == "local_ellipsoid" else {}, gauge=gauge)


def run_mvcs(data, cfg, alpha, seed, convex=True):
    """Every grid candidate is trained on D_score and scored by its validation objective; the
    best one is the reported model. convex=False is the free-exponent variant."""
    m = cfg["mvcs"]
    g = m["grid"]
    n = max(len(data.x_score), 1)
    t0 = time.time()
    best, candidates = None, []
    for hd, nl, mlr, bs, plr in itertools.product(g["hidden_dim"], g["n_layers"], g["matrix_learning_rate"],
                                                  g["batch_size"], g["p_learning_rate"]):
        cand = {"hidden_dim": int(hd), "n_layers": int(nl), "matrix_learning_rate": float(mlr),
                "batch_size": int(bs), "p_learning_rate": float(plr)}
        c = MvcsConfig(output_dim=data.d, alpha=alpha, hidden_dim=int(hd), n_layers=int(nl), ridge=m["ridge"],
                       p_init=m["p_init"], matrix_learning_rate=float(mlr), p_learning_rate=float(plr),
                       batch_size=int(min(bs, n)), max_epochs=m["max_epochs"], patience=m["patience"],
                       grad_clip_norm=m["grad_clip_norm"], nonfinite_batch_tolerance=m["nonfinite_batch_tolerance"],
                       seed=seed, convex=convex, p_min=m["p_min"])
        try:
            score, epoch, objective, history = train_mvcs(data.x_score, data.r_score, data.x_val, data.r_val, c)
        except Exception as exc:
            candidates.append({**cand, "validation_objective": float("nan"), "error": repr(exc)[:200]})
            continue
        candidates.append({**cand, "validation_objective": objective})
        if np.isfinite(objective) and (best is None or objective < best[0]):
            best = (objective, cand, score, epoch, history)
    if best is None:
        raise RuntimeError("mvcs: no grid candidate reached a finite validation objective")
    objective, cand, score, epoch, history = best
    print(f"mvcs selected {cand} (validation objective {objective:.6g})")
    q = conformal_threshold(score.score(data.x_cal, data.r_cal), alpha)

    def gauge(device):
        net = score.model.to(device)
        return (lambda xt, rt: net.scores(xt, rt)), _t(data.x_test).to(device), q

    return Fitted("mvcs" if convex else "mvcs_free", q, score, volume=lambda x: score.volume(x, q),
                  contains=lambda x, r: score.contains(x, r, q),
                  train_seconds=time.time() - t0, n_params=score.n_params(), selected_epoch=epoch,
                  extra={"learned_p": score.p, "tuned": cand, "validation_objective": objective,
                         "tuning_candidates": candidates},
                  history=history, gauge=gauge)


def run_mvcs_learned_center(data, cfg, alpha, seed):
    """MVCS with its own centre network, trained in the paper's three stages on the standardized responses y
    (not on the residuals of F). Every grid candidate is trained on D_score and scored by its validation
    objective; the best one is the reported model."""
    m = cfg["mvcs_learned_center"]
    g = m["grid"]
    n = max(len(data.x_score), 1)
    t0 = time.time()
    best, candidates = None, []
    grid = itertools.product(g["hidden_dim"], g["n_layers"], g["center_learning_rate"], g["matrix_learning_rate"],
                             g["batch_size"], g["p_learning_rate"])
    for hd, nl, clr, mlr, bs, plr in grid:
        cand = {"hidden_dim": int(hd), "n_layers": int(nl), "center_learning_rate": float(clr),
                "matrix_learning_rate": float(mlr), "batch_size": int(bs), "p_learning_rate": float(plr)}
        c = MvcsJointConfig(output_dim=data.d, alpha=alpha, hidden_dim=int(hd), n_layers=int(nl), ridge=m["ridge"],
                            p_init=m["p_init"], p_min=m["p_min"], matrix_learning_rate=float(mlr),
                            p_learning_rate=float(plr),
                            center_pretrain_learning_rate=m["center_pretrain_learning_rate"],
                            center_learning_rate=float(clr), batch_size=int(min(bs, n)),
                            stage1_epochs=m["stage1_epochs"], stage2_epochs=m["stage2_epochs"],
                            stage3_epochs=m["stage3_epochs"], patience=m["patience"],
                            grad_clip_norm=m["grad_clip_norm"],
                            nonfinite_batch_tolerance=m["nonfinite_batch_tolerance"], seed=seed)
        try:
            score, epoch, objective, history = train_mvcs_joint(data.x_score, data.y_score, data.x_val, data.y_val, c)
        except Exception as exc:
            candidates.append({**cand, "validation_objective": float("nan"), "error": repr(exc)[:200]})
            continue
        candidates.append({**cand, "validation_objective": objective})
        if np.isfinite(objective) and (best is None or objective < best[0]):
            best = (objective, cand, score, epoch, history)
    if best is None:
        raise RuntimeError("mvcs_learned_center: no grid candidate reached a finite validation objective")
    objective, cand, score, epoch, history = best
    print(f"mvcs_learned_center selected {cand} (validation objective {objective:.6g})")
    q = conformal_threshold(score.score(data.x_cal, data.y_cal), alpha)

    def responses(x, r):            # y = F(x) + r, for the (x, r) pairs evaluate() passes
        with torch.no_grad():
            f = data.point_model(_t(x)).numpy().reshape(len(x), data.d)
        return np.asarray(r, dtype=float) + f

    def gauge(device):              # residuals around the model's own centre f_theta(x)
        net = score.model.to(device)
        return (lambda xt, rt: net.scores(xt, rt)), _t(data.x_test).to(device), q

    return Fitted("mvcs_learned_center", q, score, volume=lambda x: score.volume(x, q),
                  contains=lambda x, r: score.contains(x, responses(x, r), q),
                  train_seconds=time.time() - t0, n_params=score.n_params(), selected_epoch=epoch,
                  extra={"learned_p": score.p, "tuned": cand, "validation_objective": objective,
                         "tuning_candidates": candidates},
                  history=history, gauge=gauge)


def run_mvcs_multi(data, cfg, alpha, seed, convex):
    """Multi-norm MVCS with the authors' code: one global set centred at F(x) + mu."""
    t0 = time.time()
    model = MultiNormMvcs(convex).fit(data.r_score, alpha, seed)
    train_seconds = time.time() - t0
    q = conformal_threshold(model.scores(data.r_cal), alpha)
    v = model.volume(q, data.d)                       # the same for every x
    score = model.gauge(data.d)

    def gauge(device):
        return (lambda xt, rt: score(rt)), _t(data.x_test).to(device), q

    return Fitted("mvcs_multi" if convex else "mvcs_multi_free", q, model,
                  volume=lambda x: np.full(len(x), v),
                  contains=lambda x, r: model.scores(np.asarray(r, float)) <= q,
                  train_seconds=train_seconds, n_params=0,
                  extra={"exponents": model.exponents(), "centre": model.centre()},
                  gauge=gauge)


def run_pbs(data, cfg, alpha, seed):
    """PBS: every configuration of the grid is trained on D_score; the kept one has the smallest
    validation coverage error (ties: validation objective). Volume by change of variables."""
    c = cfg["pbs"]
    t0 = time.time()
    candidates, models = [], []
    for width, depth, batch in c["configurations"]:
        pc = pbs.PbsConfig(width=int(width), depth=int(depth), batch_size=int(batch), lr=float(c["learning_rate"]),
                           amort_lr=float(c["learning_rate"]), weight_decay=float(c["weight_decay"]),
                           grad_clip=float(c["grad_clip"]), amort_restart_epochs=int(c["amortizer_restart_epochs"]),
                           max_epochs=int(c["max_epochs"]), newton_tol=float(c["newton_tol"]),
                           newton_max_iter=int(c["newton_max_iter"]), n_val_u=int(c["n_val_u"]),
                           alpha_init=float(c["alpha_init"]), seed=seed)
        model, info = pbs.train(data.x_score, data.r_score, data.x_val, data.r_val, pc)
        print(f"pbs width={width} depth={depth} batch={batch}: val coverage error {info['val_coverage_error']:.4f} "
              f"val objective {info['val_loss']:+.5f}")
        candidates.append({"width": int(width), "depth": int(depth), "batch_size": int(batch),
                           "val_coverage_error": info["val_coverage_error"], "val_loss": info["val_loss"],
                           "steps": info["steps"], "alpha": info["alpha"]})
        models.append(model)
    order = sorted(range(len(candidates)), key=lambda i: (candidates[i]["val_coverage_error"], candidates[i]["val_loss"]))
    model, chosen = models[order[0]], candidates[order[0]]
    train_seconds = time.time() - t0
    q = conformal_threshold(pbs.scores(model, data.x_cal, data.r_cal), alpha)
    budgets = [int(b) for b in c["volume_budgets"]]

    def volume(x):
        lv = pbs.log_volume(model, x, q, budgets)
        volume.doubling = {b: float(np.mean(np.exp(lv[b].numpy()))) for b in budgets}
        return np.exp(lv[max(budgets)].numpy())

    return Fitted("pbs", q, model, volume=volume, contains=lambda x, r: pbs.scores(model, x, r) <= q,
                  train_seconds=train_seconds, n_params=sum(p.numel() for p in model.phi.parameters()),
                  extra={"selected": chosen, "tuning_candidates": candidates})


def _f64(*arrays):
    return [np.asarray(a, dtype=float) for a in arrays]


def _whitening(r):
    """Transformation-retransformation (App. H of the GCQR/GRCP paper) with the global covariance of the
    D_score residuals: residuals are multiplied by S = Sigma^-1/2, and volumes measured in the whitened
    space are multiplied by det Sigma^1/2. Returns (S, det Sigma^1/2)."""
    ev, U = np.linalg.eigh(np.cov(r.T))
    return (U / np.sqrt(ev)) @ U.T, float(np.exp(0.5 * np.log(ev).sum()))


def run_gcqr(data, cfg, alpha, seed, device="cpu"):
    """GCQR on whitened residuals: every configuration is trained on D_score with n_u quantile indices per
    observation; the one with the lowest validation geometric-quantile loss is kept. Volume by the paper's
    ball Monte Carlo on a fixed subset of test points; radial volumes instead when d >= radial_from_dim or
    the ball Monte Carlo has no hits at some test point."""
    c = cfg["gcqr"]
    r0, d = 1.0 - alpha, data.d
    xs, rs, xv, rv, xc, rc = _f64(data.x_score, data.r_score, data.x_val, data.r_val, data.x_cal, data.r_cal)
    S, jac = _whitening(rs)
    rs, rv, rc = rs @ S, rv @ S, rc @ S
    batch = 512 if device == "cuda" else 128            # boundary-search batch
    t0 = time.time()
    fits = []
    for hidden, layers, lr in c["configurations"]:
        model, val_loss, epochs = gcqr.train(xs, rs, xv, rv, int(hidden), int(layers), float(lr), float(c["mu"]),
                                             int(c["max_epochs"]), int(c["batch_size"]), int(c["patience"]), seed,
                                             int(c["quantile_indices_train"]), int(c["quantile_indices_val"]), device)
        print(f"gcqr hidden={hidden} layers={layers} lr={lr}: validation loss {val_loss:.5f} ({epochs} epochs)")
        fits.append((val_loss, [int(hidden), int(layers), float(lr)], model))
    val_loss, chosen, model = min(fits, key=lambda f: f[0])
    train_seconds = time.time() - t0
    q = conformal_threshold(gcqr.scores(model, xc, rc, r0, seed=seed, device=device, batch=batch), alpha)
    L = np.linalg.cholesky(np.cov(rs.T))

    def volume(x):
        x = np.asarray(x, dtype=float)
        rows = np.random.default_rng(seed).choice(len(x), size=min(len(x), int(c["volume_points"])), replace=False)
        radial = d >= int(c["radial_from_dim"])
        if not radial:
            out = [gcqr.volume(model, x[i], q, r0, d, N=int(c["volume_draws"]), seed=seed + 2 + k, device=device,
                               batch=batch) for k, i in enumerate(rows)]
            radial = any(frac == 0 for _, frac in out)
            if radial:
                print(f"gcqr: ball Monte Carlo has no hits at {sum(f == 0 for _, f in out)}/{len(out)} points "
                      "-> radial volumes")
        if radial:
            out = [gcqr.volume_radial(model, x[i], q, r0, d, L, int(c["radial_directions"]), seed + 2 + k, device,
                                      batch) for k, i in enumerate(rows)]
            v = np.array([vol if contained else np.inf for vol, contained in out])
        else:
            v = np.array([vol for vol, _ in out])
        volume.certificate = {"volume_points": len(rows), "volume_estimator": "radial" if radial else "ball",
                              "unbounded": bool(np.isinf(v).any())}
        return v * jac

    return Fitted("gcqr", q, model, volume=volume,
                  contains=lambda x, r: gcqr.scores(model, _f64(x)[0], _f64(r)[0] @ S, r0, seed=seed + 1,
                                                    device=device, batch=batch) <= q,
                  train_seconds=train_seconds, n_params=sum(p.numel() for p in model.parameters()),
                  extra={"selected": chosen, "validation_loss": val_loss}, zero_volume_ok=True)


def run_grcp(data, cfg, alpha, seed):
    """GRCP on whitened residuals: bandwidth h = c x median input distance. Each c is calibrated on one half
    of the validation split and the c with the smallest mean region size on the other half is kept.
    Volumes are radial; an unbounded region has infinite size and is never selected."""
    c = cfg["grcp"]
    xs, rs, xv, rv, xc, rc = _f64(data.x_score, data.r_score, data.x_val, data.r_val, data.x_cal, data.r_cal)
    S, jac = _whitening(rs)
    rs, rv, rc = rs @ S, rv @ S, rc @ S
    L = np.linalg.cholesky(np.cov(rs.T))
    n_dir = int(c["radial_directions"])

    def vol(K, x_row, q, sd):
        v, contained = K.volume_radial(x_row, q, L, n_dir, sd)
        return v if contained else np.inf

    t0 = time.time()
    xm = gcqr.median_distance(xs)
    perm = np.random.default_rng(seed).permutation(len(xv))
    va, vb = perm[:len(perm) // 2], perm[len(perm) // 2:]
    vb_vol = vb[:min(len(vb), int(c["selection_volume_points"]))]
    candidates = []
    for factor in c["bandwidth_factors"]:
        K = gcqr.KernelRank(xs, rs, factor * xm)
        qa = conformal_threshold(K.rank_norm(xv[va], rv[va]), alpha)
        cov = float(np.mean(K.rank_norm(xv[vb], rv[vb]) <= qa))
        v = float(np.mean([vol(K, xv[i], qa, int(i)) for i in vb_vol]))
        print(f"grcp c={factor:g}: validation coverage {cov:.3f}, validation volume {v * jac:.4g}")
        candidates.append({"bandwidth_factor": float(factor), "validation_coverage": cov, "validation_volume": v * jac})
    factor = min(candidates, key=lambda s: s["validation_volume"])["bandwidth_factor"]
    K = gcqr.KernelRank(xs, rs, factor * xm)
    train_seconds = time.time() - t0
    q = conformal_threshold(K.rank_norm(xc, rc), alpha)

    def volume(x):
        x = np.asarray(x, dtype=float)
        rows = np.random.default_rng(seed).choice(len(x), size=min(len(x), int(c["volume_points"])), replace=False)
        v = np.array([vol(K, x[i], q, int(i)) for i in rows])
        volume.certificate = {"volume_points": len(rows), "volume_estimator": "radial",
                              "unbounded": bool(np.isinf(v).any())}
        return v * jac

    return Fitted("grcp", q, K, volume=volume, contains=lambda x, r: K.rank_norm(_f64(x)[0], _f64(r)[0] @ S) <= q,
                  train_seconds=train_seconds, n_params=0,
                  extra={"bandwidth_factor": factor, "bandwidth": factor * xm, "tuning_candidates": candidates},
                  zero_volume_ok=True)


def run_otcp(data, cfg, alpha, seed, plus):
    """OT-CP / OT-CP+ with the authors' code. Their calibration data are D_score (training part) and D_cal."""
    c = cfg["otcp"]
    ot = otcp.authors_module()
    X = np.concatenate(_f64(data.x_score, data.x_cal))
    S = np.concatenate(_f64(data.r_score, data.r_cal))
    t0 = time.time()
    np.random.seed(seed)
    otcp.seed_halton(ot, seed)
    if not plus:
        thr, mu, psi, _, _ = ot.MultivQuantileTreshold(S, alpha=1 - alpha)
        k = None

        def contains(x, r):
            return np.linalg.norm(ot.RankFunc(np.asarray(r, dtype=float), mu, psi), axis=1) <= thr

        def volume(x):
            v, hits, draws = otcp.volume(thr, mu, psi, S, int(c["min_hits"]), int(c["max_calls"]))
            volume.certificate = {"volume_mc_hits": hits, "volume_mc_draws": draws,
                                  "volume_measurable": bool(hits >= c["min_hits"])}
            return np.full(len(x), v)
    else:
        k = otcp.n_neighbors(len(S), data.n_pred + data.n_score + data.n_cal + data.n_test)
        thr, knn, S1, mu = ot.MultivQuantileTreshold_Adaptive(S, X, k, 1 - alpha)
        local = []                                   # (psi, neighbour scores) of each test point, from contains

        def contains(x, r):
            local.clear()
            inside = []
            for xi, ri in zip(*_f64(x, r)):
                rank, psi, Y = ot.ConditionalRank_Adaptive(ri, xi, knn, S1, n_neighbors=k, mu=mu)
                local.append((psi, Y))
                inside.append(np.linalg.norm(rank) <= thr)
            return np.array(inside)

        def volume(x):
            out = [otcp.volume(thr, mu, psi, Y, int(c["min_hits"]), int(c["max_calls"])) for psi, Y in local]
            hits = min(h for _, h, _ in out)
            volume.certificate = {"volume_mc_hits_min": hits, "volume_measurable": bool(hits >= c["min_hits"])}
            return np.array([v for v, _, _ in out])
    train_seconds = time.time() - t0
    return Fitted("otcp_plus" if plus else "otcp", float(thr), None, volume=volume, contains=contains,
                  train_seconds=train_seconds, n_params=0,
                  extra={"n_neighbors": k, "n_calibration": len(S), "unbounded": bool(otcp.unbounded(mu, thr))},
                  zero_volume_ok=True)


def run_contra(data, cfg, alpha, seed):
    """CONTRA: one flow per (layers, width) of the grid, each stopped at its best validation NLL; the kept one
    has validation latents closest to a standard Gaussian (KS distance of ||z||^2 to chi2_d)."""
    c = cfg["contra"]
    d = data.d
    xs, rs, xv, rv, rc = _f64(data.x_score, data.r_score, data.x_val, data.r_val, data.r_cal)
    t0 = time.time()
    candidates = []
    for layers, hidden in itertools.product(c["n_layers"], c["hidden"]):
        fc = contra.FlowConfig(int(layers), int(hidden), int(c["net_layers"]), int(c["max_epochs"]),
                               float(c["learning_rate"]), int(c["batch_size"]), seed)
        m = contra.train_flow(xs, rs, fc, xv, rv)
        diverged = not all(torch.isfinite(p).all() for p in m.parameters())
        zv = contra.latent_norms(m, xv, rv)
        ks = float(kstest(zv ** 2, chi2(d).cdf).statistic) if np.isfinite(zv).all() and not diverged else float("inf")
        print(f"contra {layers} layers x {hidden}: validation KS {ks:.4f} (epoch {m.best_epoch})")
        candidates.append((ks, {"n_layers": int(layers), "hidden": int(hidden), "epoch": m.best_epoch}, m))
    finite = [f for f in candidates if np.isfinite(f[0])]
    ks, chosen, model = min(finite, key=lambda f: f[0]) if finite else candidates[-1]
    train_seconds = time.time() - t0
    s_cal = contra.latent_norms(model, data.x_cal, rc)
    radius = conformal_threshold(np.where(np.isfinite(s_cal), s_cal, np.finfo(float).max), alpha)
    if radius >= np.finfo(float).max:
        radius = float("inf")
    v = c["volume"]

    def contains(x, r):
        s = contra.latent_norms(model, *_f64(x, r))
        return np.isfinite(s) & (s <= radius)

    def volume(x):
        if not np.isfinite(radius):
            return np.full(len(x), np.inf)
        vol, draws, converged = contra.volumes(model, np.asarray(x, dtype=float), radius, seed, int(v["block"]),
                                               int(v["max_level"]), float(v["tolerance_pct"]))
        volume.certificate = {"volume_mc_draws": draws, "volume_converged": converged}
        return vol

    return Fitted("contra", radius, model, volume=volume, contains=contains, train_seconds=train_seconds,
                  n_params=sum(p.numel() for p in model.parameters()), selected_epoch=chosen["epoch"],
                  extra={"selected": chosen, "validation_ks": ks})


def run_japan(data, cfg, alpha, seed):
    """JAPAN: one flow, stopped at its best validation NLL; volume on the GPU when one is visible."""
    c = cfg["japan"]
    xs, rs, xv, rv, rc = _f64(data.x_score, data.r_score, data.x_val, data.r_val, data.r_cal)
    t0 = time.time()
    fc = contra.FlowConfig(int(c["n_layers"]), int(c["hidden"]), int(c["net_layers"]), int(c["max_epochs"]),
                           float(c["learning_rate"]), int(c["batch_size"]), seed, lr_decay=float(c["lr_decay"]))
    model = contra.train_flow(xs, rs, fc, xv, rv)
    train_seconds = time.time() - t0
    s_cal = -japan.log_density(model, data.x_cal, rc)
    tau = -conformal_threshold(np.where(np.isfinite(s_cal), s_cal, np.finfo(float).max), alpha)
    v = c["volume"]

    def contains(x, r):
        lp = japan.log_density(model, *_f64(x, r))
        return np.isfinite(lp) & (lp >= tau)

    def volume(x):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        area, draws, converged = japan.areas(model, np.asarray(x, dtype=float), tau, seed, device, int(v["block"]),
                                             int(v["max_level"]), float(v["tolerance_pct"]))
        volume.certificate = {"volume_mc_draws": draws, "volume_converged": converged,
                              "volume_device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
        return area

    return Fitted("japan", tau, model, volume=volume, contains=contains, train_seconds=train_seconds,
                  n_params=sum(p.numel() for p in model.parameters()), selected_epoch=model.best_epoch,
                  zero_volume_ok=True)


# ------------------------------------------------------------------------------------------
# learned scores
# ------------------------------------------------------------------------------------------
def train_settings(cfg, method, seed, n_train, learning_rate, batch_size):
    s = cfg["score_learning"]
    return TrainSettings(learning_rate=float(learning_rate), batch_size=min(int(batch_size), max(n_train, 1)),
                         max_epochs=int(cfg[method]["max_epochs"]), patience=int(s["patience"]),
                         grad_clip_norm=float(s["grad_clip_norm"]), coverage_tolerance=float(s["coverage_tolerance"]),
                         checkpoint_every=int(s["checkpoint_every"]), min_selection_epoch=int(s["min_selection_epoch"]),
                         tau=float(s["tau"]), kappa_cov=float(s["kappa_cov"]), seed=seed)


def build_icnn(data, cfg, encoder_hidden_dims, encoder_input="xf"):
    c = cfg["icnn"]
    uses_f = encoder_input in ("xf", "f", "id_xf", "id_f")
    return ICNN(data.input_dim, data.d, point_predictor=data.point_model if uses_f else None,
                encoder_input=encoder_input, encoder_hidden_dims=list(encoder_hidden_dims),
                hidden_dim=c["hidden_dim"], depth=c["depth"], epsilon=c["strong_convexity"],
                train_area_directions=c["train_area_directions"], eval_area_directions=c["eval_area_directions"],
                train_volume_directions=c["train_volume_directions"], eval_volume_directions=c["eval_volume_directions"],
                whiten_momentum=c["whiten"]["momentum"], whiten_shrink=c["whiten"]["shrink"],
                whiten_warmup_steps=c["whiten"]["warmup_steps"],
                root_finding=c["root_finding"], set_boundary=c["set_boundary"])


def build_spline(data, cfg, encoder_hidden_dims, num_knots, norm="inf"):
    knots = [compute_knots(data.r_score[:, j], num_knots) for j in range(data.d)]
    return SplineScore(data.input_dim, data.d, data.point_model, [k[0] for k in knots], [k[1] for k in knots],
                       encoder_hidden_dims=list(encoder_hidden_dims), minimum_slope=cfg["spline"]["minimum_slope"],
                       norm=norm, **cfg["spline"]["learned_p"])


def fit_learned_score(build, data, cfg, settings, device):
    """The gamma-grid search over the two loss weights; returns (winner, q_hat, extra)."""
    s = cfg["score_learning"]
    f32 = np.float32
    best, candidates = search_lambdas(build, data.x_score.astype(f32), data.r_score.astype(f32),
                                      data.x_val.astype(f32), data.r_val.astype(f32), float(cfg["alpha"]), settings,
                                      [float(g) for g in s["gamma_miss"]], [float(g) for g in s["gamma_cov"]], device)
    res = best["result"]
    model = res.model.to("cpu").eval()           # also moves the shared point predictor back
    with torch.no_grad():
        q = conformal_threshold(model.score(_t(data.x_cal), _t(data.r_cal)).numpy().reshape(-1), float(cfg["alpha"]))
    extra = {k: best[k] for k in ("gamma_miss", "gamma_cov", "lambda_miss", "lambda_cov",
                                  "lambda_miss_ref", "lambda_cov_ref", "selection_rule")}
    extra.update({"validation_coverage": res.val_coverage, "validation_size": res.val_size,
                  "checkpoint_rule": res.selection_rule,
                  "lambda_candidates": [{k: v for k, v in c.items() if k != "result"} for c in candidates]})
    return res, q, extra


def run_spline(data, cfg, alpha, seed, tuned, norm="inf", device="cpu"):
    """norm="inf": the spline of the paper's main results (rotated box); norm="l1": CoCoNet_Spline-l1 (same model,
    coordinate scores summed: an asymmetric polytope); norm="lp": CoCoNet_Spline-lp (the coordinate scores under a
    learned l_p(x) norm, p(x) >= 1). All three are trained with the spline's tuned settings."""
    settings = train_settings(cfg, "spline", seed, len(data.x_score), tuned["learning_rate"], tuned["batch_size"])
    t0 = time.time()
    res, q, extra = fit_learned_score(lambda: build_spline(data, cfg, tuned["encoder_hidden_dims"], tuned["num_knots"], norm),
                                      data, cfg, settings, device)
    model = res.model
    if norm == "lp":
        p = model.exponent(_t(data.x_test)).numpy()
        extra = {**extra, "p_mean": float(p.mean()), "p_min": float(p.min()), "p_max": float(p.max())}

    def volume(x):
        with torch.no_grad():
            return torch.exp(model.log_volume(_t(x), q)).numpy().reshape(-1)

    def contains(x, r):
        with torch.no_grad():
            return model.score(_t(x), _t(r)).numpy().reshape(-1) <= q

    def gauge(device):
        model.to(device)
        return (lambda xt, rt: model.score(xt, rt)), _t(data.x_test).to(device), q

    return Fitted({"inf": "spline", "l1": "spline_l1", "lp": "spline_lp"}[norm], q, model, volume, contains, time.time() - t0,
                  sum(p.numel() for p in model.parameters()), res.selected_epoch,
                  extra={"tuned": tuned, **extra}, history=res.history, gauge=gauge)


class IcnnTestVolume:
    """Test-set volumes of an ICNN: per-point seeded whitening, budgets M and 2M from one pass.
    V(2M) is reported together with the doubling check |V(2M)^(1/d) / V(M)^(1/d) - 1|."""

    MAX_RAYS_PER_CHUNK = 2_000_000

    def __init__(self, model, q, cfg, device):
        self.model, self.q, self.device = model, q, device
        self.rounds = int(cfg["rounds"])
        self.refine_dirs = int(cfg["refine_directions"])
        budgets = cfg["budget_by_dim"]
        self.m = int(budgets.get(model.residual_dim, budgets["default"]))
        self.tolerance = float(cfg["convergence_tolerance"])
        self.certificate = {}

    def __call__(self, x):
        x_t = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        self.model.to(self.device)
        try:
            m1, m2 = self.m, 2 * self.m
            per = max(1, self.MAX_RAYS_PER_CHUNK // m2)
            v1, v2 = [], []
            with torch.no_grad():
                for i in range(0, len(x_t), per):
                    xb = x_t[i:i + per]
                    lv = log_volume_converged(self.model, xb, self.q, [m1, m2], point_seeds=list(range(i, i + len(xb))),
                                              rounds=self.rounds, refine_dirs=self.refine_dirs)
                    v1.append(torch.exp(lv[m1]).cpu().numpy().reshape(-1))
                    v2.append(torch.exp(lv[m2]).cpu().numpy().reshape(-1))
        finally:
            self.model.to("cpu")
        v1, v2 = np.concatenate(v1), np.concatenate(v2)
        ok = np.isfinite(v1) & np.isfinite(v2) & (v1 > 0) & (v2 > 0)
        d = self.model.residual_dim
        change = float((np.mean(v2[ok]) / np.mean(v1[ok])) ** (1.0 / d) - 1.0) if ok.any() else float("nan")
        self.certificate = {"test_budget_M": m1, "test_budget_reported_M": m2,
                            "test_budget_root_change_pct": 100.0 * change,
                            "test_budget_converged": bool(abs(change) < self.tolerance),
                            "test_volume_device": torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu"}
        return v2


def run_icnn(data, cfg, alpha, seed, tuned, device, encoder_input="xf"):
    settings = train_settings(cfg, "icnn", seed, len(data.x_score), tuned["learning_rate"], tuned["batch_size"])
    t0 = time.time()
    res, q, extra = fit_learned_score(lambda: build_icnn(data, cfg, tuned["encoder_hidden_dims"], encoder_input),
                                      data, cfg, settings, device)
    model = res.model

    def contains(x, r):
        with torch.no_grad():
            return model.score(_t(x), _t(r)).numpy().reshape(-1) <= q

    return Fitted("icnn", q, model, IcnnTestVolume(model, q, cfg["icnn"]["test_volume"], device), contains,
                  time.time() - t0, sum(p.numel() for p in model.parameters()), res.selected_epoch,
                  extra={"tuned": tuned, "encoder_input": encoder_input, **extra}, history=res.history)


# ------------------------------------------------------------------------------------------
# dispatch and evaluation
# ------------------------------------------------------------------------------------------
def run_method(method, data, cfg, tuned=None, device="cpu", encoder_input="xf"):
    alpha = float(cfg["alpha"])
    set_seed(data.seed)
    if method == "absolute_residual":
        return run_absolute_residual(data, alpha)
    if method == "locally_weighted":
        return run_locally_weighted(data, cfg, alpha)
    if method == "empirical_copula":
        return run_empirical_copula(data, cfg, alpha)
    if method in ("global_ellipsoid", "local_ellipsoid"):
        return run_ellipsoid(method, data, cfg, alpha)
    if method in ("mvcs", "mvcs_free"):
        return run_mvcs(data, cfg, alpha, data.seed, convex=(method == "mvcs"))
    if method == "mvcs_learned_center":
        return run_mvcs_learned_center(data, cfg, alpha, data.seed)
    if method in ("mvcs_multi", "mvcs_multi_free"):
        return run_mvcs_multi(data, cfg, alpha, data.seed, convex=(method == "mvcs_multi"))
    if method == "pbs":
        return run_pbs(data, cfg, alpha, data.seed)
    if method == "gcqr":
        return run_gcqr(data, cfg, alpha, data.seed, device)
    if method == "grcp":
        return run_grcp(data, cfg, alpha, data.seed)
    if method in ("otcp", "otcp_plus"):
        return run_otcp(data, cfg, alpha, data.seed, plus=(method == "otcp_plus"))
    if method == "contra":
        return run_contra(data, cfg, alpha, data.seed)
    if method == "japan":
        return run_japan(data, cfg, alpha, data.seed)
    if method in ("spline", "spline_l1"):
        return run_spline(data, cfg, alpha, data.seed, tuned, norm="inf" if method == "spline" else "l1")
    if method == "spline_lp":                          # ray volumes in training: on the GPU when one is visible
        return run_spline(data, cfg, alpha, data.seed, tuned, norm="lp", device=device)
    if method == "icnn":
        return run_icnn(data, cfg, alpha, data.seed, tuned, device, encoder_input)
    raise ValueError(f"unknown method {method!r}")


def evaluate(fit, data, alpha):
    """Joint test coverage and mean test volume on the original target scale. A cell with a
    NaN or non-positive volume is marked invalid (zero is allowed for the Monte Carlo baselines), one with
    an infinite volume (an unbounded GCQR / GRCP region) is marked unbounded with infinite size. A Monte
    Carlo volume with too few hits keeps status success and is flagged by volume_measurable = False."""
    covered = fit.contains(data.x_test, data.r_test)
    v_std = np.asarray(fit.volume(data.x_test), dtype=float)
    invalid = int((np.isnan(v_std) | np.isneginf(v_std) | ((v_std < 0) if fit.zero_volume_ok else (v_std <= 0))).sum())
    unbounded = invalid == 0 and bool(np.isposinf(v_std).any())
    v = v_std * np.exp(float(np.sum(np.log(data.target_std))))
    d = data.d
    row = {"dataset": data.dataset, "seed": data.seed, "method": fit.method, "d": d, "alpha": alpha,
           "coverage": float(np.mean(covered)),
           "volume": float(np.mean(v)) if invalid == 0 else float("nan"),
           "volume_standardized": float(np.mean(v_std)) if invalid == 0 else float("nan"),
           "size": float(np.mean(v) ** (1.0 / d)) if invalid == 0 else float("nan"),
           "q_hat": fit.q_hat, "n_test": int(len(covered)), "n_invalid_volumes": invalid,
           "status": "success" if invalid == 0 else "invalid",
           "train_seconds": fit.train_seconds, "n_params": fit.n_params, "selected_epoch": fit.selected_epoch,
           "n_pred": data.n_pred, "n_score": data.n_score, "n_cal": data.n_cal, "input_dim": data.input_dim,
           "max_rows": data.max_rows, "row_fingerprint": data.row_fingerprint, "residual_sha": data.residual_sha,
           "point_predictor_file": data.point_predictor_file}
    row.update(getattr(fit.volume, "certificate", {}))     # the ICNN doubling check
    if hasattr(fit.volume, "doubling"):                    # PBS: mean volume at each budget
        row["volume_by_budget_standardized"] = fit.volume.doubling
    row.update({k: v for k, v in fit.extra.items() if k not in ("lambda_candidates", "tuning_candidates")})
    if unbounded:
        row["status"] = "unbounded"
    return row


def estimator_volume(fit, data, cfg, device):
    """The region's volume measured with the shared Monte Carlo estimator instead of its closed
    form. Budgets start at 2^14 and 2^15 and double until the rule in pick_budget is met."""
    e = cfg["volume_estimator"]
    score, rows, tau = fit.gauge(device)
    gauge = Gauge(score, data.d, cfg["icnn"]["set_boundary"])
    reported, largest = int(e["reported_budget"]), int(e["max_budget"])
    top = reported
    while True:
        budgets = [b for b in (2 ** k for k in range(14, 40)) if b <= top]
        with torch.no_grad():
            lv = estimate_log_volumes(gauge, rows, tau, budgets, rounds=int(e["rounds"]),
                                      refine_dirs=int(e["refine_directions"]))
        mean_v = {b: float(np.mean(np.exp(lv[b]))) for b in budgets}
        budget, converged = pick_budget(mean_v, data.d, reported, float(e["tolerance_pct"]))
        if converged or top >= largest:
            break
        top *= 4 if top == reported else 2
    jac = float(np.exp(np.sum(np.log(data.target_std))))
    return {"volume": mean_v[budget] * jac, "volume_standardized": mean_v[budget],
            "size": (mean_v[budget] * jac) ** (1.0 / data.d),
            "volume_budget": budget, "volume_converged": converged,
            "volume_by_budget_standardized": mean_v}
