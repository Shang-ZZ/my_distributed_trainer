"""
Hyperparameter sweep with Optuna.

Usage
-----
# Basic sweep using a sweep config preset
python scripts/sweep.py +sweep=tiny_msa_sweep

# Override base experiment and sweep config on the fly
python scripts/sweep.py model=tiny_msa data=msa_translation \
    sweep.n_trials=50 sweep.metric=val_loss

# Specify study name and storage (for parallelism / persistence)
python scripts/sweep.py +sweep=tiny_msa_sweep \
    sweep.storage=sqlite:///sweep.db \
    sweep.study_name=msa_v1

The sweep config lives in configs/sweep/*.yaml.
Each trial receives a Hydra DictConfig with Optuna-suggested values
merged on top of the base config.
"""

import os
import sys

import hydra
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ─────────────────────────────────────────────────────────────────────────────
# Optuna objective
# ─────────────────────────────────────────────────────────────────────────────

def _suggest(trial, name: str, spec: dict):
    """Map a search_space entry to an Optuna suggestion."""
    kind = spec["type"]
    if kind == "loguniform":
        return trial.suggest_float(name, spec["low"], spec["high"], log=True)
    if kind == "uniform":
        return trial.suggest_float(name, spec["low"], spec["high"])
    if kind == "int":
        return trial.suggest_int(name, spec["low"], spec["high"], step=spec.get("step", 1))
    if kind == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"Unknown sweep type: {kind}")


def _set_nested(cfg_dict: dict, dotted_key: str, value) -> None:
    """Set cfg_dict[a][b][c] = value for dotted_key = 'a.b.c'."""
    parts = dotted_key.split(".")
    d = cfg_dict
    for part in parts[:-1]:
        d = d.setdefault(part, {})
    d[parts[-1]] = value


def build_objective(base_cfg: DictConfig):
    """Return a closure that Optuna can call as objective(trial)."""

    def objective(trial):
        import copy
        from omegaconf import OmegaConf

        from callbacks import (BLEUCallback, CheckpointCallback,
                               EarlyStoppingCallback, MetricLoggerCallback)
        from data import build_dataset
        from models import build_model
        from trainers import DistributedTrainer

        sweep_cfg    = base_cfg.get("sweep", {})
        search_space = sweep_cfg.get("search_space", {})
        metric       = sweep_cfg.get("metric", "val_loss")
        direction    = sweep_cfg.get("direction", "minimize")
        max_epochs   = sweep_cfg.get("max_epochs_per_trial",
                                     base_cfg.trainer.get("num_epochs", 10))

        # ── 1. Build per-trial config ────────────────────────────────────────
        cfg_dict = OmegaConf.to_container(base_cfg, resolve=True)

        suggested: dict = {}
        for param_name, spec in search_space.items():
            value = _suggest(trial, param_name, spec)
            suggested[param_name] = value
            _set_nested(cfg_dict, param_name, value)

        # Cap epochs for speed
        cfg_dict.setdefault("trainer", {})["num_epochs"] = max_epochs

        # Unique output dir per trial
        trial_dir = os.path.join(
            base_cfg.get("output_dir", "outputs"),
            "sweep",
            f"trial_{trial.number:04d}",
        )
        cfg_dict["output_dir"] = trial_dir

        cfg = OmegaConf.create(cfg_dict)

        print(f"\n[Trial {trial.number}] Suggested: {suggested}")

        # ── 2. Run training ──────────────────────────────────────────────────
        try:
            model       = build_model(cfg.model)
            data_module = build_dataset(cfg.data)

            callbacks = [
                MetricLoggerCallback(),
                CheckpointCallback(monitor=metric,
                                   mode="min" if direction == "minimize" else "max",
                                   save_top_k=1),
                EarlyStoppingCallback(monitor=metric, patience=5),
            ]

            trainer = DistributedTrainer(cfg, model, data_module, callbacks)
            final   = trainer.train()

        except Exception as exc:
            print(f"[Trial {trial.number}] FAILED: {exc}")
            return float("inf") if direction == "minimize" else float("-inf")

        result = final.get(metric, float("inf"))
        print(f"[Trial {trial.number}] {metric}={result:.4f}")
        return result

    return objective


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    try:
        import optuna
    except ImportError:
        raise ImportError("Optuna required: pip install optuna")

    sweep_cfg  = cfg.get("sweep", {})
    n_trials   = sweep_cfg.get("n_trials", 20)
    metric     = sweep_cfg.get("metric", "val_loss")
    direction  = sweep_cfg.get("direction", "minimize")
    study_name = sweep_cfg.get("study_name", cfg.get("experiment_name", "sweep"))
    storage    = sweep_cfg.get("storage", None)   # e.g. "sqlite:///sweep.db"

    print(OmegaConf.to_yaml(cfg))
    print(f"\nStarting Optuna sweep: {n_trials} trials | metric={metric} | direction={direction}")

    # Pruner: stop bad trials early based on intermediate metrics
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction=direction,
        pruner=pruner,
        load_if_exists=True,
    )

    study.optimize(build_objective(cfg), n_trials=n_trials, show_progress_bar=True)

    print("\n" + "=" * 60)
    print(f"Best trial:  #{study.best_trial.number}")
    print(f"Best {metric}: {study.best_value:.4f}")
    print(f"Best params:  {study.best_params}")

    # Save summary
    results_path = os.path.join(cfg.get("output_dir", "outputs"), "sweep_results.txt")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, "w") as f:
        f.write(f"Best trial: #{study.best_trial.number}\n")
        f.write(f"Best {metric}: {study.best_value:.4f}\n")
        f.write(f"Best params:\n")
        for k, v in study.best_params.items():
            f.write(f"  {k}: {v}\n")
    print(f"Results saved → {results_path}")


if __name__ == "__main__":
    main()
