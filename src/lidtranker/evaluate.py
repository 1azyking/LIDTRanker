import logging
from typing import Optional
import numpy as np
import torch
from torch.utils.data import DataLoader

from .model import LIDTScorer, LIDTRanker

def evaluate(
        model: LIDTRanker,
        te_loader: DataLoader,
        te_inv_loader: DataLoader=None,
        weight_type: str = None,
        tau: float=0.0,
) -> None:
    _, acc, preds, trues = model.infer(te_loader, evaluate=True, weight_type=weight_type, tau=tau)
    num_test = len(preds)

    str_acc = f"{weight_type} Acc" if weight_type is not None else "Acc"
    logging.info(f"Test set of {num_test} samples: {str_acc} {acc:.4f}")

    if te_inv_loader:
        inv_error_count = 0
        _, _, preds_inv, trues_inv = model.infer(te_inv_loader, evaluate=True, weight_type=weight_type, tau=tau)
        if num_test == len(preds_inv):
            for i in range(len(preds_inv)):
                if preds_inv[i] + preds[i] != 0:
                    inv_error_count += 1
            logging.info(f"{inv_error_count} samples of {len(preds_inv)} do not conform to antisymmetry")
        else:
            logging.warning("Number of samples in test set and its inverse are not equal")

    return

def predict(
        te_loader,
        model: Optional[LIDTRanker]=None,
        model_file: Optional[str]=None,
        hidden_dims: Optional[list[int]] = None,
        device=None,
        tau: float=0.0,
) -> list[int]:
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    hidden_dims = [64] if hidden_dims is None else hidden_dims
    in_dim = te_loader.dataset.feature_dim

    if model:
        model = model.to(device)
    elif model_file:
        scorer = LIDTScorer(in_dim, hidden_dims=hidden_dims,).to(device)
        model = LIDTRanker(scorer).to(device)
        model.load_state_dict(torch.load(model_file, map_location=device))
    else:
        error_msg = "Either model or model_file must be specified"
        logging.error(error_msg)
        raise ValueError(error_msg)

    preds = model.infer(te_loader, evaluate=False, weight_type=None, tau=tau)
    return preds

def aggregate_predictions(
        preds_voter: list,
        threshold=0.8,
        tau=0.0,
) -> list[int]:
    if 0 <= threshold <= 1:
        vote_score = 2 * threshold - 1
    else:
        error_msg = f"threshold {threshold} is invalid, expected between 0 and 1"
        logging.error(error_msg)
        raise ValueError(error_msg)

    preds_voter = np.asarray(preds_voter, dtype=int)  # (n_models, n_samples)
    n_models, n_samples = preds_voter.shape

    # map {-1,0,1} to {0,1,2} to enable np.bincount (non-negative integers only)
    label_to_col = {-1: 0, 0: 1, 1: 2}
    mapped = np.vectorize(label_to_col.get)(preds_voter, 1)
    votes_count = np.apply_along_axis(
        lambda row: np.bincount(row, minlength=3), axis=0, arr=mapped
    )  # (3, n_samples)
    votes_count = votes_count.T  # (n_samples, 3)
    votes_frac = votes_count / n_models

    final_preds = np.zeros(n_samples, dtype=int)

    # --- Case 1: Binary voters (tau == 0.0) ---
    if tau == 0.0:
        frac_pos, frac_neg = votes_frac[:, 2], votes_frac[:, 0]
        avg_score = frac_pos - frac_neg  # ∈ [-1, 1]

        final_preds[avg_score >= vote_score] = 1
        final_preds[avg_score <= -vote_score] = -1
        # (avg_score between [-vote_score, vote_score]) -> 0

    # --- Case 2: Ternary voters (tau != 0.0) ---
    else:
        max_counts = votes_count.max(axis=1, keepdims=True)
        # if there is a unique major class, take it
        # otherwise, return 0
        unique_major = (votes_count == max_counts).sum(axis=1) == 1
        majors = np.argmax(votes_count, axis=1)
        # map {0,1,2} back to {-1,0,1}
        col_to_label = np.array([-1, 0, 1])
        final_preds[unique_major] = col_to_label[majors[unique_major]]
        final_preds[~unique_major] = 0

    return final_preds.tolist()

def predict_ensemble_pairs(
        te_loader: DataLoader,
        models: Optional[list[LIDTRanker]] = None,
        model_files: Optional[list[str]] = None,
        hidden_dims: Optional[list[int]] = None,
        threshold=0.8,
        tau=0.0,
        device=None,
) -> list[int]:
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    hidden_dims = [64] if hidden_dims is None else hidden_dims

    preds_voter = []

    if models:
        for model in models:
            model = model.to(device)
            preds = predict(
                te_loader,
                model=model,
                hidden_dims=hidden_dims,
                device=device,
                tau=tau,
            )
            preds_voter.append(preds)
    elif model_files:
        for model_file in model_files:
            preds = predict(
                te_loader,
                model_file=model_file,
                hidden_dims=hidden_dims,
                device=device,
                tau=tau,
            )
            preds_voter.append(preds)
    else:
        error_msg = "Either models or model_files must be specified"
        logging.error(error_msg)
        raise ValueError(error_msg)

    return aggregate_predictions(preds_voter, threshold)
