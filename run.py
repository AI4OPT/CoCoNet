"""Run one method on one dataset for one or more seeds.

    python run.py --dataset enb --method icnn
    python run.py --dataset enb --method spline --seeds 0 1
    python run.py --dataset enb --method spline_l1 --seeds 0 1
    python run.py --dataset enb --method spline_lp --seeds 0 1

Per (dataset, seed): fit the MLP point predictor, tune icnn / spline (once; the choice is saved in
<output-dir>/tuning and reused by later runs; spline_l1 and spline_lp reuse the spline's), train and calibrate the method, evaluate on the
test split and write <output-dir>/<dataset>/<method>/seed<S>/row.json.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from coconet import pipeline  # noqa: E402
from coconet.models.icnn import ENCODER_INPUTS  # noqa: E402
from coconet.tuning import tune_icnn, tune_spline  # noqa: E402
from coconet.utils import load_yaml, read_json, write_json  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="a key of configs/datasets.yaml")
    p.add_argument("--method", required=True, choices=pipeline.ALL_METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="default: the config's seeds")
    p.add_argument("--config", default=str(REPO / "configs" / "experiment.yaml"))
    p.add_argument("--datasets", default=str(REPO / "configs" / "datasets.yaml"))
    p.add_argument("--point-predictor-dir", default=None,
                   help="load saved predictors (from fit_point_predictor.py) instead of fitting them")
    p.add_argument("--tuning-dir", default=None, help="default: <output-dir>/tuning")
    p.add_argument("--encoder-input", default="xf", choices=ENCODER_INPUTS,
                   help="icnn only: what the encoder sees (xf = [x, F(x)], the default model)")
    p.add_argument("--max-rows", type=int, default=None,
                   help="row cap in place of the dataset's (the encoder ablation uses 10000)")
    p.add_argument("--volume", default="estimator", choices=("estimator", "closed_form"),
                   help="multivariate methods other than icnn and pbs: measure the region with the shared Monte Carlo "
                        "estimator (as the reported numbers do), or report its closed-form volume")
    p.add_argument("--output-dir", default=str(REPO / "results"))
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    datasets = load_yaml(args.datasets)
    if args.dataset not in datasets:
        sys.exit(f"unknown dataset {args.dataset!r}; see configs/datasets.yaml")
    if args.max_rows is not None:
        datasets[args.dataset]["max_rows"] = args.max_rows
    d = int(datasets[args.dataset]["output_dim"])
    if args.method not in pipeline.methods_for(d):
        sys.exit(f"{args.method} does not apply at d={d}; choose from {pipeline.methods_for(d)}")
    if args.encoder_input != "xf" and args.method != "icnn":
        sys.exit("--encoder-input applies to icnn only")
    seeds = args.seeds if args.seeds is not None else list(cfg["seeds"])

    device = "cuda" if args.method in ("icnn", "gcqr", "spline_lp") and torch.cuda.is_available() else "cpu"

    rows, failed = [], 0
    for seed in seeds:
        method_dir = args.method if args.encoder_input == "xf" else f"{args.method}_{args.encoder_input}"
        out = Path(args.output_dir) / args.dataset / method_dir / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"=== {args.dataset} / {method_dir} / seed {seed} ===")
        data = pipeline.prepare_data(args.dataset, seed, cfg, datasets,
                                     Path(args.point_predictor_dir) if args.point_predictor_dir else None)
        print(f"d={data.d} input_dim={data.input_dim} n_pred={data.n_pred} n_score={data.n_score} "
              f"n_cal={data.n_cal} n_test={data.n_test} residual_sha={data.residual_sha}")

        try:
            tuned = None
            if args.method in ("icnn", "spline", "spline_l1", "spline_lp"):
                # Every encoder-ablation arm reuses the settings tuned for the default model ([x, F(x)]);
                # the l_1 and l_p splines reuse the settings tuned for the spline.
                tuned_as = "icnn" if args.method == "icnn" else "spline"
                tuning_dir = Path(args.tuning_dir) if args.tuning_dir else Path(args.output_dir) / "tuning"
                path = tuning_dir / tuned_as / f"{args.dataset}__seed{seed}.json"
                if not path.exists():
                    print(f"tuning {tuned_as} ...")
                    sel = tune_icnn(data, cfg, seed, device) if tuned_as == "icnn" else tune_spline(data, cfg, seed)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(sel.pop("candidates")).to_csv(path.with_name(path.stem + "__candidates.csv"), index=False)
                    write_json(path, sel)
                tuned = read_json(path)
                for key in ("row_fingerprint", "residual_sha"):
                    if tuned[key] != getattr(data, key):
                        sys.exit(f"{path} was tuned on other data ({key} differs); use another --output-dir or --tuning-dir")
                print("tuned settings:", {k: tuned[k] for k in ("learning_rate", "batch_size", "encoder_hidden_dims", "num_knots")
                                           if k in tuned})

            fit = pipeline.run_method(args.method, data, cfg, tuned, device, args.encoder_input)
            row = pipeline.evaluate(fit, data, float(cfg["alpha"]))
            if args.volume == "estimator" and fit.gauge is not None and data.d > 1:
                vdev = "cuda" if torch.cuda.is_available() else "cpu"
                est = pipeline.estimator_volume(fit, data, cfg, vdev)
                row.update({"volume_closed_form": row["volume"], "size_closed_form": row["size"], **est})
                row["status"] = "success" if np.isfinite(row["volume"]) and row["volume"] > 0 else "invalid"
        except Exception as exc:
            print(f"FAILED: {exc!r}")
            row = {"dataset": args.dataset, "seed": seed, "method": method_dir, "d": data.d,
                   "status": "failed", "error": repr(exc)[:500]}
            write_json(out / "row.json", row)
            failed += 1
            continue
        row["method"] = method_dir          # an ablation arm is recorded as its own method
        write_json(out / "row.json", row)
        if fit.history:
            pd.DataFrame(fit.history).to_csv(out / "training_history.csv", index=False)
        cands = fit.extra.get("lambda_candidates") or fit.extra.get("tuning_candidates")
        if cands:
            pd.DataFrame(cands).to_csv(out / "candidates.csv", index=False)
        if isinstance(fit.model, torch.nn.Module):
            torch.save(fit.model.state_dict(), out / "model_state.pt")
        elif isinstance(getattr(fit.model, "model", None), torch.nn.Module):
            torch.save(fit.model.model.state_dict(), out / "model_state.pt")
        print(f"RESULT {args.dataset} {method_dir} seed={seed} status={row['status']} "
              f"coverage={row['coverage']:.4f} size={row['size']:.6g} volume={row['volume']:.6g}")
        rows.append(row)

    rows = [r for r in rows if r["status"] == "success"]
    if len(rows) > 1:
        vol = np.array([r["volume"] for r in rows])
        cov = np.array([r["coverage"] for r in rows])
        print(f"AVERAGE over seeds {[r['seed'] for r in rows]}: size {vol.mean() ** (1.0 / d):.4f} "
              f"+- {np.std(vol ** (1.0 / d)):.4f}  coverage {cov.mean():.4f} +- {np.std(cov):.4f}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
