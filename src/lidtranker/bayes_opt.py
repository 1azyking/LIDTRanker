import gc
import logging
from typing import Optional

import numpy as np
import optuna
import optuna.visualization as vis
import torch

from .train import train

def run_bayesian_optimization_cv(
        folds: list[dict],
        n_trials: int = 30,
        timeout: Optional[int] = None,
        study_name: str = "pairwise_bayes_opt_cv",
        device: Optional[torch.device] = None,
        visualize: bool = False,
        hparam_space: Optional[dict] = None,
        weight_type: Optional[str] = None,
        random_seed: Optional[int] = 42,
) -> optuna.study.Study:
    """
    Run Bayesian hyperparameter optimization with cross-validation.

    Args:
        folds: list[dict]
            A list of folds, where each fold is a dict containing:
            {
                "train": DataLoader,
                "valid": DataLoader,
                "valid_pure": DataLoader,
            }
        n_trials: int, default=30
            Number of hyperparameter configurations (Optuna trials) to evaluate.
        timeout: Optional[int], default=None
            Maximum total optimization time (in seconds). If None, runs until `n_trials` is done.
        study_name: str, default="pairwise_bayes_opt_cv"
            Name of the Optuna study (useful for saving, resuming, or logging multiple experiments).
        device: Optional[torch.device], default=None
            Device for training ("cuda" or "cpu"). Automatically selects GPU if available.
        visualize: bool, default=False
            If True, displays Optuna optimization history and parameter importance plots
            after training completes (requires `optuna.visualization`).
        hparam_space (Optional[dict], optional): Optional[dict]
            Custom hyperparameter search space, expected keys including:
            {
                "hidden_dims": dict,  # dict[str, list[int]], e.g., {"h64": [64], "h64_32": [64, 32]},
                    defines network hidden layer sizes
                "dropout": tuple,  # tuple[float, float], dropout rate range, e.g., (0.2, 0.6)
                "noise_std": tuple,  # tuple[float, float], Gaussian noise std range, e.g., (0.0, 0.1)
                "lr": tuple,  # tuple[float, float, str], learning rate range with optional "log" scaling,
                    e.g., (1e-5, 1e-3, "log")
                "max_lr_factor": tuple,  # tuple[float, float, str], factor for max learning rate (max_lr = lr * factor)
                "weight_decay": tuple,  # tuple[float, float, str], weight decay range for optimizer
                "grad_clip": tuple,  # tuple[float, float], gradient clipping range
                "margin": tuple,  # tuple[float, float], margin for pairwise loss
            }
            If provided, all keys must exist in this default space; otherwise a ValueError is raised.
        weight_type: str, optional
            Type of pair weights used to train the model. Expected values are: 'fusion', 'confidence',
            or 'weight'. If not provided, it would be trained with equal weights.
        random_seed: int, optional
            Random seed for reproducibility, defaults to 42.

    Returns:
        study: optuna.study.Study
            The Optuna study object containing:
            - best_params: dict of the best hyperparameters
            - best_value: best mean validation score (negative value since we minimize)
            - trials: all individual trial results for analysis or visualization
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hparam_space_default = {
        "hidden_dims": {
            "h64": [64],
            "h128_64": [128, 64],
            "h256_128_64": [256, 128, 64]
        },
        "dropout": (0.2, 0.6),
        "noise_std": (0.0, 0.1),
        "lr": (1e-5, 1e-3, "log"),
        "max_lr_factor": (1.0, 3.0, "log"),  # max_lr = lr * factor
        "weight_decay": (1e-6, 1e-3, "log"),
        "grad_clip": (0.5, 5.0),
        "margin": (0.2, 1.0),
    }
    if hparam_space is None:
        hparam_space = hparam_space_default.copy()
    else:
        invalid_keys = [k for k in hparam_space.keys() if k not in hparam_space_default]
        if invalid_keys:
            error_msg = ValueError(f"Invalid hyperparameter keys: {invalid_keys}. "
                                   f"Must be in default: {list(hparam_space_default.keys())}")
            logging.error(error_msg)
            raise error_msg

    # Define the objective function that Optuna will call for each trial
    def objective(trial):
        # Sample hyperparameters
        key = trial.suggest_categorical("hidden_dims", list(hparam_space["hidden_dims"].keys()))
        hidden_dims = hparam_space["hidden_dims"][key]

        dropout = trial.suggest_float("dropout", *hparam_space["dropout"])
        noise_std = trial.suggest_float("noise_std", *hparam_space["noise_std"])

        lr_low, lr_high, log_lr = hparam_space["lr"]
        lr = trial.suggest_float("lr", lr_low, lr_high, log=log_lr)

        factor_low, factor_high, log_factor = hparam_space["max_lr_factor"]
        factor = trial.suggest_float("max_lr_factor", factor_low, factor_high, log=log_factor)
        max_lr = lr * factor

        wd_low, wd_high, log_wd = hparam_space["weight_decay"]
        weight_decay = trial.suggest_float("weight_decay", wd_low, wd_high, log=log_wd)

        grad_clip = trial.suggest_float("grad_clip", *hparam_space["grad_clip"])
        margin = trial.suggest_float("margin", *hparam_space["margin"])

        val_scores = []  # collect validation performance from all folds
        for i, fold in enumerate(folds):
            tr_loader = fold["train"]
            val_loader = fold["valid"]
            val_pure_loader = fold["valid_pure"]

            model, _, _, _ = train(
                tr_loader=tr_loader,
                val_loader=val_loader,
                val_pure_loader=val_pure_loader,
                # hyperparameters to be optimized
                hidden_dims=hidden_dims,
                dropout=dropout,
                noise_std=noise_std,
                lr=lr,
                max_lr=max_lr,
                weight_decay=weight_decay,
                grad_clip=grad_clip,
                margin=margin,
                # fixed parameters
                use_weight_norm=True,
                use_onecycle=True,
                weight_type=weight_type,
                tau=0.0,
                num_epochs=100,
                patience=10,
                verbose=False,
                device=device
            )
            _, val_pure_acc, _, _ = model.infer(val_pure_loader, evaluate=True, weight_type=None, tau=0.)

            val_scores.append(val_pure_acc)

            # Free memory
            torch.cuda.empty_cache()
            gc.collect()

        # Compute mean validation score across all folds
        mean_val_score = np.mean(val_scores)

        # Report current performance to Optuna (enables pruning)
        trial.report(mean_val_score, step=0)
        if trial.should_prune():
            raise optuna.TrialPruned()

        # Optuna minimizes by default, so we return the negative score
        return -mean_val_score

    # sampler = optuna.samplers.TPESampler(seed=random_seed)
    # pruner = optuna.pruners.MedianPruner(n_warmup_steps=5)

    sampler = optuna.samplers.TPESampler(seed=random_seed, n_startup_trials=5, multivariate=True, group=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)

    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner
    )

    initial_params_1 = {
        "hidden_dims": "h64",
        "dropout": 0.4,
        "noise_std": 0.01,
        "lr": 1e-3,
        "max_lr_factor": 3.0,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "margin": 0.5,
    }

    initial_params_2 = {
        "hidden_dims": "h64",
        "dropout": 0.341613272457514,
        "noise_std": 0.0349405496806603,
        "lr": 0.000634110558341768,
        "max_lr_factor": 2.32078566825268,
        "weight_decay": 4.1501875561635e-05,
        "grad_clip": 1.07047645670206,
        "margin": 0.200032504577855,
    }

    # initial_params_3 = {
    #     "hidden_dims": "h256_128_64",
    #     "dropout": 0.5014278517499544,
    #     "noise_std": 0.016290224355997238,
    #     "lr": 0.0001297249765904288,
    #     "max_lr_factor": 2.2935548917274264,
    #     "weight_decay": 3.113792023079542e-05,
    #     "grad_clip": 2.171364322231833,
    #     "margin": 0.46315164389498664,
    # }

    for initial_params in [initial_params_1, initial_params_2]:
        study.enqueue_trial(initial_params)

    # Run optimization
    study.optimize(objective, n_trials=n_trials, timeout=timeout, gc_after_trial=True)

    # Print results
    logging.info("Best hyperparameters (CV averaged)")
    for k, v in study.best_params.items():
        logging.info(f"{k:15s} : {v}")
    logging.info(f"Best CV Mean Val Pure Acc: {-study.best_value:.4f}")

    # Optional: visualize the optimization history
    if visualize:
        try:
            vis.plot_optimization_history(study).show()
            if n_trials >= 10:
                vis.plot_param_importances(study).show()
        except Exception as e:
            logging.warning(f"Failed to visualize optimization: {e}")

    return study
