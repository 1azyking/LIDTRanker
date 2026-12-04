import os
import logging
from copy import deepcopy
from typing import Optional, Union

import numpy as np
import torch

from .data import load_data
from .evaluate import predict_ensemble_pairs, evaluate
from .model import LIDTScorer, LIDTRanker
from .utils import resolve_path

def train(
        tr_loader,
        val_loader,
        val_pure_loader,
        model_seed: int = 42,
        hidden_dims: Optional[list[int]] = None,
        dropout: float = 0.4,
        noise_std: float = 0.01,
        use_weight_norm: bool = True,
        num_epochs: int = 100,
        patience: Optional[int] = 10,
        lr: float = 1e-3,
        max_lr: float = 3e-3,
        weight_decay: float = 1e-4,
        device: Optional[torch.device] = None,
        model_path: Optional[str] = None,
        init_model: Optional[Union[str, LIDTRanker]] = None,
        verbose: bool = True,
        grad_clip: Optional[float] = 1.0,
        margin: float = 0.5,
        use_onecycle: bool = True,
        weight_type: str = None,
        tau: float = 0.0,
) -> tuple[LIDTRanker, float, float, float]:
    hidden_dims = [32] if hidden_dims is None else hidden_dims
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_file = resolve_path(model_path, "model.pth") if model_path else None

    np.random.seed(model_seed)
    torch.manual_seed(model_seed)

    in_dim = tr_loader.dataset.feature_dim

    scorer = LIDTScorer(
        in_dim, hidden_dims=hidden_dims, dropout=dropout, noise_std=noise_std, use_weight_norm=use_weight_norm
    ).to(device)
    model = LIDTRanker(scorer, device=device).to(device)

    if init_model is not None:
        if isinstance(init_model, str):
            state_dict = torch.load(init_model, map_location=device)
            if verbose:
                logging.info(f"Warm-start training from model file: {init_model}")
        elif isinstance(init_model, LIDTRanker):
            state_dict = deepcopy(init_model.state_dict())
            if verbose:
                logging.info("Warm-start training from in-memory model")
        else:
            raise TypeError("init_model must be None, a file path (str), or a LIDTRanker")

        model.load_state_dict(state_dict)

    best_val_loss = float("inf")
    best_tr_acc, best_val_acc, best_val_pure_acc = 0.0, 0.0, 0.0
    best_model = None
    best_epoch = 1
    wait = 0

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if use_onecycle:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            steps_per_epoch=len(tr_loader),
            epochs=num_epochs,
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    if verbose:
        logging.info(f"LIDTScorer hyperparameters: "
                     f"in_dim={in_dim}, hidden_dims={hidden_dims}, dropout={dropout}, "
                     f"noise_std={noise_std}, lr={lr}, max_lr={max_lr}, "
                     f"grad_clip={grad_clip}, margin={margin}, weight_decay={weight_decay}, "
                     f"use_weight_norm={use_weight_norm}, use_onecycle={use_onecycle}, weight_type={weight_type}")
        if weight_type is not None:
            logging.info(f"Start training with {weight_type}...")
        else:
            logging.info("Start training without pair weights...")

    for epoch in range(1, num_epochs + 1):
        tr_loss_epoch = model.train_epoch(
            tr_loader,
            optimizer,
            scheduler=(scheduler if use_onecycle else None),
            grad_clip=grad_clip,
            margin=margin,
            weight_type=weight_type,
        )

        if not use_onecycle:
            scheduler.step()

        val_loss, val_acc, _, _ = model.infer(val_loader, evaluate=True, weight_type=weight_type, tau=tau)
        _, val_pure_acc, _, _ = model.infer(val_pure_loader, evaluate=True, weight_type=weight_type, tau=tau)
        tr_loss, tr_acc, _, _ = model.infer(tr_loader, evaluate=True, weight_type=weight_type, tau=tau)

        if verbose:
            logging.info(
                f"Epoch {epoch:03d} | "
                f"Tr loss {tr_loss:.4f} | Tr Acc {tr_acc:.4f} | "
                f"Val loss {val_loss:.4f} | Val Acc {val_acc:.4f} | "
                f"Val Pure Acc {val_pure_acc:.4f}"
            )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_tr_acc = tr_acc
            best_val_acc = val_acc
            best_val_pure_acc = val_pure_acc
            best_model = deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            if patience is not None:
                wait += 1
                if wait >= patience:
                    logging.info(
                        f"Early stopped at epoch {epoch}, "
                        f"best model was from Epoch {best_epoch} | "
                        f"Val Acc {best_val_acc:.4f} | "
                        f"Val Pure Acc {best_val_pure_acc:.4f} | "
                        f"Tr Acc {best_tr_acc:.4f}"
                    )
                    break
    else:
        logging.info(
            f"Training stopped at epoch {num_epochs}, "
            f"best model was from Epoch {best_epoch} | "
            f"Val Acc {best_val_acc:.4f} | "
            f"Val Pure Acc {best_val_pure_acc:.4f} | "
            f"Tr Acc {best_tr_acc:.4f}"
        )

    model_evl = LIDTRanker(
        LIDTScorer(
            in_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            noise_std=0.0,
            use_weight_norm=use_weight_norm
        ),
        device=device).to(device)
    model_evl.load_state_dict(best_model)

    if model_file:
        torch.save(model_evl.state_dict(), model_file)

    return model_evl, best_val_acc, best_val_pure_acc, best_tr_acc

def train_ensemble(
        pair_csv,
        feat_csv,
        test_size=0.1,
        valid_size=0.1,
        num_models=100,
        random_seed=42,
        hidden_dims: Optional[list[int]] = None,
        dropout: float = 0.4,
        noise_std: float = 0.01,
        use_weight_norm: bool = True,
        lr: float = 1e-3,
        max_lr: float = 3e-3,
        weight_decay: float = 1e-4,
        device: Optional[torch.device] = None,
        model_path: Optional[str] = None,
        grad_clip: Optional[float] = 1.0,
        margin: float = 0.5,
        use_onecycle: bool = True,
        weight_type: str = None,
        threshold=0.8,
        scaler=None,
        test_mat_ids=None,
        independent_test=True,
        drop_tie: bool = True,
) -> list[LIDTRanker]:
    hidden_dims = [64] if hidden_dims is None else hidden_dims
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if independent_test:
        assert test_size > 0, ValueError("test_size should be greater than 0 when keeping independent test set.")
    else:
        if test_size > 0:
            logging.info("independent_test=False, test_size is ignored and merged into valid_size.")
            test_size = min(1.0, valid_size + test_size)
        valid_size = 0.0

    if model_path:
        if not os.path.isdir(model_path):
            error_msg = f"model_path {model_path} is invalid"
            logging.error(error_msg)
            raise ValueError(error_msg)

    data_loaders = load_data(
        pair_csv,
        feat_csv,
        data_seed=random_seed,
        test_size=test_size,
        valid_size=valid_size,
        drop_tie=drop_tie,
        tr_batch_size=64,
        te_batch_size=128,
        inverse_test=False,
        tie_test=True,
        num_models=num_models,
        scaler=scaler,
        test_mat_ids=test_mat_ids,
        independent_test=independent_test,
    )

    tr_val_loaders = data_loaders["models"]
    in_dim = tr_val_loaders[0]["valid"].dataset.feature_dim

    np.random.seed(random_seed)
    model_seeds = np.random.choice(np.arange(0, 100), size=num_models)
    models, val_accs, val_pure_accs, tr_accs = [], [], [], []

    logging.info(f"LIDTScorer hyperparameters: "
                 f"in_dim={in_dim}, hidden_dims={hidden_dims}, dropout={dropout}, "
                 f"noise_std={noise_std}, lr={lr}, max_lr={max_lr}, "
                 f"grad_clip={grad_clip}, margin={margin}, weight_decay={weight_decay}, "
                 f"use_weight_norm={use_weight_norm}, use_onecycle={use_onecycle}, weight_type={weight_type}")
    if weight_type is not None:
        logging.info(f"Start training {num_models} models with {weight_type}...")
    else:
        logging.info(f"Start training {num_models} models without pair weights...")

    for i in range(num_models):
        model_file = os.path.join(model_path, f"model_{i + 1}.pth") if model_path else None

        train_loader = tr_val_loaders[i]["train"]
        valid_loader = tr_val_loaders[i]["valid"]
        valid_pure_loader = tr_val_loaders[i]["valid_pure"]
        model_seed = int(model_seeds[i])

        logging.info(f"Training {i + 1} / {num_models} model")

        model, val_acc, val_pure_acc, tr_acc = train(
            tr_loader=train_loader,
            val_loader=valid_loader,
            val_pure_loader=valid_pure_loader,
            model_seed=model_seed,
            device=device,
            hidden_dims=hidden_dims,
            dropout=dropout,
            noise_std=noise_std,
            use_weight_norm=use_weight_norm,
            num_epochs=100,
            patience=10,
            lr=lr,
            max_lr=max_lr,
            weight_decay=weight_decay,
            model_path=model_file,
            verbose=False,
            grad_clip=grad_clip,
            margin=margin,
            use_onecycle=use_onecycle,
            weight_type=weight_type,
        )

        models.append(model)
        val_accs.append(val_acc)
        val_pure_accs.append(val_pure_acc)
        tr_accs.append(tr_acc)

    logging.info(f"Average performance of {num_models} models")

    val_acc_avg = np.mean(val_accs)
    val_acc_std = np.std(val_accs)
    val_pure_acc_avg = np.mean(val_pure_accs)
    val_pure_acc_std = np.std(val_pure_accs)
    tr_acc_avg = np.mean(tr_accs)
    tr_acc_std = np.std(tr_accs)
    logging.info(f"Val Acc {val_acc_avg:.4f} +- {val_acc_std:.4f} | "
                 f"Val Pure Acc {val_pure_acc_avg:.4f} +- {val_pure_acc_std:.4f} | "
                 f"Tr Acc {tr_acc_avg:.4f} +- {tr_acc_std:.4f}")

    if independent_test:
        test_loader = data_loaders["test"]
        tie_loader = data_loaders["tie"]
        test_pure_loader = data_loaders["pure"]

        test_materials = np.unique(test_pure_loader.dataset.pairs.reshape(-1))
        logging.info(f"Test materials: {test_materials}")

        test_preds = predict_ensemble_pairs(
            test_loader,
            models=models,
            hidden_dims=hidden_dims,
            threshold=threshold,
            device=device,
        )
        test_correct = int(np.sum(test_preds == test_loader.dataset.labels))
        test_samples = len(test_preds)
        logging.info(f"Te Acc {(test_correct / test_samples):.4f} | {test_correct} / {test_samples}")

        test_pure_preds = predict_ensemble_pairs(
            test_pure_loader,
            models=models,
            hidden_dims=hidden_dims,
            threshold=threshold,
            device=device,
        )
        test_pure_correct = int(np.sum(test_pure_preds == test_pure_loader.dataset.labels))
        test_pure_samples = len(test_pure_preds)
        logging.info(f"Te Pure Acc {(test_pure_correct / test_pure_samples):.4f} | "
                     f"{test_pure_correct} / {test_pure_samples}")

        tie_preds = predict_ensemble_pairs(
            tie_loader,
            models=models,
            hidden_dims=hidden_dims,
            threshold=threshold,
            device=device,
        )
        tie_correct = int(np.sum(tie_preds == tie_loader.dataset.labels))
        tie_samples = len(tie_preds)
        logging.info(f"Tie Acc {(tie_correct / tie_samples):.4f} | {tie_correct} / {tie_samples}")

    return models


if __name__ == "__main__":
    pair_csv = "PATH/TO/data/test/pairwise_data.csv"
    feat_csv = "PATH/TO/data/test/feature.csv"

    work_dir = "PATH/TO/runs/test"
    if not os.path.exists(work_dir):
        raise FileNotFoundError(work_dir)

    log_file = os.path.join(work_dir, "train.log")
    model_path = os.path.join(work_dir, "models")
    os.makedirs(model_path, exist_ok=True)

    # predefined test materials
    test_mat_ids = [86, 87, 88, 155, 156, 157]

    # if tau=0.0, the Comparator outputs {-1,1}; otherwise, it outputs {-1,0,1}
    # this parameter is recommended to be used during inference
    tau = 0.0

    # train single model
    data_loaders = load_data(
        pair_csv=pair_csv,
        feat_csv=feat_csv,
        data_seed=28,
        test_size=0.1,
        valid_size=0.1,
        drop_tie=True,
        tr_batch_size=64,
        te_batch_size=128,
        inverse_test=True,
        tie_test=True,
        num_models=1,
        scaler=None,  # might be MinMaxScaler, PCA, etc.
        test_mat_ids=test_mat_ids,
    )

    weight_type = "fusion"

    model_evl, *rest = train(
        tr_loader=data_loaders["models"][0]["train"],
        val_loader=data_loaders["models"][0]["valid"],
        val_pure_loader=data_loaders["models"][0]["valid_pure"],
        model_seed=100,
        hidden_dims=[64],
        dropout=0.4,
        noise_std=0.01,
        num_epochs=100,
        patience=10,
        lr=1e-3,
        max_lr=3e-3,
        weight_decay=1e-4,
        device=None,
        model_path=model_path,
        verbose=True,
        grad_clip=1.0,
        margin=0.5,
        use_onecycle=False,
        weight_type=weight_type,
        tau=tau,
    )

    # evaluate single model
    evaluate(model_evl, data_loaders["test"], weight_type=weight_type, tau=tau)
    evaluate(model_evl, data_loaders["pure"], weight_type=weight_type, tau=tau)

    # train multiple voters
    models = train_ensemble(
        pair_csv,
        feat_csv,
        test_size=0.1,
        valid_size=0.1,
        num_models=100,
        dropout=0.4,
        model_path=model_path,
        random_seed=42,
        threshold=0.8,
        scaler=None,
        test_mat_ids=test_mat_ids,
        independent_test=True,
    )
