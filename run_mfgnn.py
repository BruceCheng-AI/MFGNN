from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import gc
import hashlib
import json
import os
import random
import shutil
import sys
import types
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


SCENARIO_DIRS = {
    "full_test": "Full Test Set",
    "all_anomalous": "all_events",
    "abnormal_weather": "Abnormal Weather",
    "public_holiday": "Holiday",
    "major_event": "Major Event",
}
SOURCE_SCENARIO_DIRS = {
    "full_test": "Full Test Set",
    "all_anomalous": "all_events",
    "abnormal_weather_specific": "Abnormal Weather",
    "public_holiday_specific": "Holiday",
    "major_event_specific": "Major Event",
}
CONFIG_PATTERN = "h{horizon}_hd{hidden_dim}"
EPS = 1e-8


def workspace_root() -> Path:
    return Path(__file__).resolve().parent


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_int_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_config(config_name: str) -> tuple[int, int]:
    parts = config_name.lower().split("_")
    if len(parts) != 2 or not parts[0].startswith("h") or not parts[1].startswith("hd"):
        raise ValueError(f"Invalid config '{config_name}'. Expected format like h4_hd64.")
    return int(parts[0][1:]), int(parts[1][2:])


def config_name(horizon: int, hidden_dim: int) -> str:
    return CONFIG_PATTERN.format(horizon=horizon, hidden_dim=hidden_dim)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_hashes(data_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for name in ["StreetSZ.geo", "StreetSZ.rel", "StreetSZ.dyna", "StreetSZ.ext", "StreetSZ.fut"]:
        path = data_dir / name
        hashes[name] = file_hash(path) if path.exists() else "missing"
    return hashes


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def safe_reset_run_dir(run_dir: Path, allowed_root: Path) -> None:
    if not run_dir.exists():
        return
    resolved_run = run_dir.resolve()
    resolved_root = allowed_root.resolve()
    try:
        resolved_run.relative_to(resolved_root)
    except ValueError as exc:
        raise RuntimeError(f"Refusing to delete run directory outside output root: {resolved_run}") from exc
    shutil.rmtree(resolved_run)


def metric_values(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    prediction = prediction.astype(np.float64)
    truth = truth.astype(np.float64)
    diff = prediction - truth
    mse = float(np.mean(diff**2))
    swape_speed = float(
        2.0
        * np.sum(np.abs(diff[..., 0]))
        / (np.sum(np.abs(truth[..., 0])) + np.sum(np.abs(prediction[..., 0])) + EPS)
        * 100.0
    )
    swape_tpi = float(
        2.0
        * np.sum(np.abs(diff[..., 1]))
        / (np.sum(np.abs(truth[..., 1])) + np.sum(np.abs(prediction[..., 1])) + EPS)
        * 100.0
    )
    return {
        "MAE": float(np.mean(np.abs(diff))),
        "RMSE": float(np.sqrt(mse)),
        "MSE": mse,
        "sWAPE_speed": swape_speed,
        "sWAPE_TPI": swape_tpi,
        "Macro_sWAPE": float((swape_speed + swape_tpi) / 2.0),
        "legacy_MAPE_target_plus_0_1": float(np.mean(np.abs(diff) / (truth + 0.1)) * 100.0),
    }


def load_flat_pair(output_dir: Path, scenario_dir_name: str) -> tuple[np.ndarray, np.ndarray]:
    scenario_dir = output_dir / scenario_dir_name
    prediction_path = scenario_dir / "outputs_flat.npy"
    truth_path = scenario_dir / "targets_flat.npy"
    if not prediction_path.exists() or not truth_path.exists():
        raise FileNotFoundError(f"Missing outputs_flat/targets_flat under {scenario_dir}")
    return np.load(prediction_path), np.load(truth_path)


def reshape_flat(flat: np.ndarray, horizon: int, num_nodes: int, target_dim: int) -> np.ndarray:
    scalar_per_sample = horizon * num_nodes * target_dim
    if flat.size % scalar_per_sample != 0:
        raise ValueError(
            f"Flat array of size {flat.size} cannot be reshaped by horizon={horizon}, "
            f"num_nodes={num_nodes}, target_dim={target_dim}."
        )
    return flat.reshape((-1, horizon, num_nodes, target_dim))


def scenario_indices(test_loader) -> dict[str, np.ndarray]:
    ind_hor = test_loader.dataset.data["ind_hor_seq"]
    weather = np.nonzero((ind_hor[:, :, :, 0] != 0).any(axis=(1, 2)))[0]
    holiday = np.nonzero((ind_hor[:, :, :, 1] != 0).any(axis=(1, 2)))[0]
    event = np.nonzero((ind_hor[:, :, :, 2] != 0).any(axis=(1, 2)))[0]
    all_anomalous = np.unique(np.concatenate([weather, holiday, event]))
    return {
        "full_test": np.arange(ind_hor.shape[0]),
        "all_anomalous": all_anomalous,
        "abnormal_weather": weather,
        "public_holiday": holiday,
        "major_event": event,
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@contextlib.contextmanager
def pushd(path: Path):
    original = Path.cwd()
    path.mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(original)


def import_old_modules(root: Path):
    install_lion_fallback()
    notebooks_dir = root
    if str(notebooks_dir) not in sys.path:
        sys.path.insert(0, str(notebooks_dir))
    from scripts.preprocessing import load
    from scripts import meta_learning

    meta_learning.plt.show = lambda *args, **kwargs: None
    return load, meta_learning


def install_lion_fallback() -> None:
    if "lion_pytorch" in sys.modules:
        return
    try:
        import lion_pytorch  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    import torch
    from torch.optim import Optimizer

    class Lion(Optimizer):
        def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
            if lr <= 0.0:
                raise ValueError(f"Invalid learning rate: {lr}")
            defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
            super().__init__(params, defaults)

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                lr = group["lr"]
                beta1, beta2 = group["betas"]
                wd = group["weight_decay"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    if grad.is_sparse:
                        raise RuntimeError("Lion does not support sparse gradients")
                    if wd != 0:
                        p.mul_(1 - lr * wd)
                    state = self.state[p]
                    if len(state) == 0:
                        state["exp_avg"] = torch.zeros_like(p)
                    exp_avg = state["exp_avg"]
                    update = exp_avg * beta1 + grad * (1 - beta1)
                    p.add_(update.sign(), alpha=-lr)
                    exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)
            return loss

    module = types.ModuleType("lion_pytorch")
    module.Lion = Lion
    sys.modules["lion_pytorch"] = module


def patch_old_seed(meta_learning, seed: int) -> None:
    def seeded(_seed: int | None = None) -> None:
        del _seed
        set_all_seeds(seed)
        meta_learning.random.seed(seed)
        meta_learning.np.random.seed(seed)
        meta_learning.torch.manual_seed(seed)
        if meta_learning.torch.cuda.is_available():
            meta_learning.torch.cuda.manual_seed_all(seed)

    meta_learning.set_random_seed = seeded


def summarize_outputs(run_dir: Path, output_dir: Path, horizon: int, hidden_dim: int, seed: int, test_loader) -> dict:
    num_nodes = len(test_loader.dataset.node)
    target_dim = 2
    indices = scenario_indices(test_loader)
    write_json(
        run_dir / "scenario_counts.json",
        {
            name: {
                "sample_count": int(values.shape[0]),
                "selected_scalar_count": int(values.shape[0] * horizon * num_nodes * target_dim),
            }
            for name, values in indices.items()
        },
    )

    rows: list[dict[str, object]] = []
    arrays_dir = run_dir / "scenario_arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)
    for scenario_name, scenario_dir_name in SOURCE_SCENARIO_DIRS.items():
        pred_flat, truth_flat = load_flat_pair(output_dir, scenario_dir_name)
        prediction = reshape_flat(pred_flat, horizon, num_nodes, target_dim)
        truth = reshape_flat(truth_flat, horizon, num_nodes, target_dim)
        metrics = metric_values(prediction, truth)
        np.save(arrays_dir / f"{scenario_name}_predictions.npy", prediction)
        np.save(arrays_dir / f"{scenario_name}_ground_truth.npy", truth)
        rows.append(
            {
                "config": config_name(horizon, hidden_dim),
                "horizon": horizon,
                "hidden_dim": hidden_dim,
                "seed": seed,
                "scenario": scenario_name,
                "scenario_source": "old_script_saved_directory",
                "sample_count": int(prediction.shape[0]),
                "selected_scalar_count": int(prediction.size),
                **metrics,
            }
        )

    full_prediction = np.load(arrays_dir / "full_test_predictions.npy")
    full_truth = np.load(arrays_dir / "full_test_ground_truth.npy")
    np.save(run_dir / "predictions.npy", full_prediction)
    np.save(run_dir / "ground_truth.npy", full_truth)

    all_prediction = np.load(arrays_dir / "all_anomalous_predictions.npy")
    all_truth = np.load(arrays_dir / "all_anomalous_ground_truth.npy")
    all_indices = indices["all_anomalous"]
    np.save(run_dir / "all_events_test_indices.npy", all_indices)
    for scenario_name in ["abnormal_weather", "public_holiday", "major_event"]:
        selected = np.isin(all_indices, indices[scenario_name])
        if not selected.any():
            continue
        filtered_pred = all_prediction[selected]
        filtered_truth = all_truth[selected]
        np.save(arrays_dir / f"{scenario_name}_all_events_filtered_predictions.npy", filtered_pred)
        np.save(arrays_dir / f"{scenario_name}_all_events_filtered_ground_truth.npy", filtered_truth)
        rows.append(
            {
                "config": config_name(horizon, hidden_dim),
                "horizon": horizon,
                "hidden_dim": hidden_dim,
                "seed": seed,
                "scenario": scenario_name,
                "scenario_source": "all_events_finetune_filtered",
                "sample_count": int(filtered_pred.shape[0]),
                "selected_scalar_count": int(filtered_pred.size),
                **metric_values(filtered_pred, filtered_truth),
            }
        )

    metrics_table = pd.DataFrame(rows)
    metrics_path = run_dir / "scenario_metrics.csv"
    metrics_table.to_csv(metrics_path, index=False)
    return {
        "scenario_metrics": str(metrics_path),
        "predictions": str(run_dir / "predictions.npy"),
        "ground_truth": str(run_dir / "ground_truth.npy"),
        "old_output_dir": str(output_dir),
        "full_test_shape": list(full_prediction.shape),
    }


def run_one(args: argparse.Namespace, config: str, seed: int) -> dict[str, object]:
    root = workspace_root()
    data_dir = args.data_dir.resolve()
    output_root = args.output_root.resolve()
    horizon, hidden_dim = parse_config(config)
    run_dir = output_root / config / f"h{horizon}" / f"seed{seed}"
    manifest_path = run_dir / "run_manifest.json"

    if args.skip_existing and (run_dir / "predictions.npy").exists() and (run_dir / "ground_truth.npy").exists():
        return {"run_dir": str(run_dir), "status": "skipped_existing"}
    if args.overwrite:
        safe_reset_run_dir(run_dir, output_root)
    elif run_dir.exists() and (run_dir / "run_manifest.json").exists() and not args.skip_existing:
        raise RuntimeError(f"Run directory already exists. Use --overwrite or --skip-existing: {run_dir}")

    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "running",
        "start_time": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config": config,
        "horizon": horizon,
        "hidden_dim": hidden_dim,
        "seed": seed,
        "data_dir": str(data_dir),
        "data_hashes": data_hashes(data_dir),
        "parameters": {
            "sequence_length": args.sequence_length,
            "batch_size": args.batch_size,
            "train_val_ratio": args.train_val_ratio,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "meta_lr": args.meta_lr,
            "meta_epochs": args.meta_epochs,
            "outer_lr_policy": "gcacs" if args.gcacs else "fixed",
            "threshold": args.threshold,
            "scaling_factor": args.scaling_factor,
            "adapt_steps": args.adapt_steps,
            "task_batch_size": 4,
            "fine_tune_epochs": args.fine_tune_epochs,
            "fast_lr": args.fast_lr,
            "num_heads": 4,
            "edge_hidden_dim": 32,
            "num_layers": 2,
            "dropout": 0.1,
        },
        "seed_note": "This runner seeds Python random, NumPy, PyTorch CPU/CUDA, and monkeypatches the old hard-coded seed calls.",
        "legacy_note": "Old notebook outputs may not be bitwise reproduced because the original helper did not seed Python random.",
    }
    write_json(manifest_path, manifest)

    load, meta_learning = import_old_modules(root)
    patch_old_seed(meta_learning, seed)
    set_all_seeds(seed)

    geo = pd.read_csv(data_dir / "StreetSZ.geo")
    rel = pd.read_csv(data_dir / "StreetSZ.rel")
    dyna = pd.read_csv(data_dir / "StreetSZ.dyna")
    ext = pd.read_csv(data_dir / "StreetSZ.ext")
    fut = pd.read_csv(data_dir / "StreetSZ.fut")

    train_val_loader, train_loader, val_loader, test_loader, adjacency_matrix, stats = load(
        geo=geo,
        rel=rel,
        dyna=dyna,
        ext=ext,
        fut=fut,
        sequence_length=args.sequence_length,
        forecast_horizon=horizon,
        batch_size=args.batch_size,
        num_workers=0,
        train_val_ratio=args.train_val_ratio,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )
    del train_loader, val_loader

    import torch

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    work_dir = run_dir / "_work"
    with pushd(work_dir):
        model, old_output_dir = meta_learning.meta_learing(
            train_val_loader=train_val_loader,
            hidden_dim=hidden_dim,
            meta_lr=args.meta_lr,
            adapt_steps=args.adapt_steps,
            epochs=args.meta_epochs,
            adjacency_matrix=adjacency_matrix,
            use_gcacs=args.gcacs,
            threshold=args.threshold,
            scaling_factor=args.scaling_factor,
            device=device,
            forecast_horizon=horizon,
        )
        old_output_path = Path(old_output_dir).resolve()
        meta_learning.fine_tune(
            model=model,
            train_val_loader=train_val_loader,
            test_loader=test_loader,
            epochs=args.fine_tune_epochs,
            fast_lr=args.fast_lr,
            adjacency_matrix=adjacency_matrix,
            outputs_dir=str(old_output_path),
            stats=stats,
        )

    summary = summarize_outputs(
        run_dir=run_dir,
        output_dir=old_output_path,
        horizon=horizon,
        hidden_dim=hidden_dim,
        seed=seed,
        test_loader=test_loader,
    )
    manifest.update(
        {
            "status": "complete",
            "artifact_complete": True,
            "end_time": dt.datetime.now(dt.timezone.utc).isoformat(),
            "summary": summary,
        }
    )
    write_json(manifest_path, manifest)
    try:
        del model
        torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()
    return {"run_dir": str(run_dir), "status": "complete", **summary}


def iter_requested_runs(configs: Iterable[str], seeds: Iterable[int]):
    for config in configs:
        for seed in seeds:
            yield config, seed


def parse_args() -> argparse.Namespace:
    root = workspace_root()
    parser = argparse.ArgumentParser(description="Reproduce the archived IJTST MFGNN runs.")
    parser.add_argument("--data-dir", "--dataset-dir", type=Path, default=root / "StreetSZ")
    parser.add_argument("--output-root", type=Path, default=root / "paper_runs")
    parser.add_argument("--configs", type=str, default="h4_hd64,h8_hd64")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-val-ratio", type=float, default=0.7)
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--meta-lr", type=float, default=1e-3)
    parser.add_argument("--meta-epochs", type=int, default=400)
    parser.add_argument("--threshold", "--gcacs-threshold", type=float, default=0.2)
    parser.add_argument("--gcacs", action="store_true", help="Apply gradient-cosine scaling to the outer AdamW step; write runs under the gcacs subdirectory.")
    parser.add_argument("--scaling-factor", type=float, default=0.6)
    parser.add_argument("--adapt-steps", type=int, default=2)
    parser.add_argument("--fine-tune-epochs", type=int, default=3)
    parser.add_argument("--fast-lr", type=float, default=5e-4)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configs = parse_csv(args.configs)
    seeds = parse_int_csv(args.seeds)
    planned = [{"config": config, "horizon": parse_config(config)[0], "hidden_dim": parse_config(config)[1], "seed": seed} for config, seed in iter_requested_runs(configs, seeds)]
    if args.gcacs:
        args.output_root = args.output_root / "gcacs"
    if args.dry_run:
        print(json.dumps({"planned_runs": planned, "outer_lr_policy": "gcacs" if args.gcacs else "fixed", "meta_epochs": args.meta_epochs, "fine_tune_epochs": args.fine_tune_epochs, "threshold": args.threshold, "scaling_factor": args.scaling_factor}, ensure_ascii=False, indent=2))
        return

    results: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    args.output_root.mkdir(parents=True, exist_ok=True)
    for config, seed in iter_requested_runs(configs, seeds):
        try:
            print(f"Running source MFGNN config={config} seed={seed}")
            result = run_one(args, config, seed)
            results.append(result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        except Exception as exc:
            failure = {"config": config, "seed": seed, "status": "failed", "error": repr(exc)}
            failures.append(failure)
            print(json.dumps(failure, ensure_ascii=True, indent=2))
            if not args.keep_going:
                raise
    write_json(
        args.output_root / "run_source_mfgnn_manifest.json",
        {
            "planned_runs": planned,
            "results": results,
            "failures": failures,
            "num_complete": sum(1 for result in results if result.get("status") in {"complete", "skipped_existing"}),
            "num_failed": len(failures),
        },
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
