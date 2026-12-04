"""Evaluate a ranker on the fixed sulfide test set with selectable embedding and weights."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from lidtranker.data import load_data
from lidtranker.train import train

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
parser.add_argument("--features", type=Path, help="Override the eg_mp feature CSV.")
parser.add_argument("--pairs", type=Path, help="Override the strong-confidence pair CSV.")
parser.add_argument("--weight-type", choices=["confidence", "equal"], default="confidence")
parser.add_argument("--seed", type=int, default=214)
args = parser.parse_args()
sulfides = args.archive / "datasets" / "sulfide"
features = args.features or sulfides / "eg_mp.csv"
pairs = args.pairs or sulfides / "pairs_strong.csv"
ids = [1, 2, 6, 18, 22, 26, 29, 33, 35, 55, 56, 67, 75, 89, 126, 131, 144, 146, 185, 187]
splits = load_data(
    str(pairs), str(features), data_seed=args.seed, test_size=0.1, valid_size=0.05,
    drop_tie=True, tr_batch_size=64, te_batch_size=128, inverse_test=True,
    tie_test=True, num_models=1, scaler=None, test_mat_ids=ids, independent_test=True, cv=5,
)
target = pd.read_csv(sulfides / "literature_lidt.csv").set_index("matID").loc[ids, "LDT"]
test = pd.read_csv(features).set_index("matID").loc[ids]
matrix = torch.tensor(test.to_numpy(), dtype=torch.float32)
rows = []
for split in splits["models"]:
    model, *_ = train(
        tr_loader=split["train"], val_loader=split["valid"], val_pure_loader=split["valid_pure"],
        model_seed=100, hidden_dims=[64], dropout=0.469352385661668,
        noise_std=0.00513631553405453, lr=0.000794769694300506,
        max_lr=0.0021278806654675096, weight_decay=1.05896015173966e-06,
        grad_clip=2.63764394624505, margin=0.23319468163917, use_onecycle=True,
        use_weight_norm=True, num_epochs=100, patience=10,
        weight_type=None if args.weight_type == "equal" else args.weight_type,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    _, accuracy, _, _ = model.infer(splits["pure"], weight_type="equal")
    rows.append((accuracy, spearmanr(model.score(matrix), target).statistic))
print(pd.DataFrame(rows, columns=["pacc", "spc"]).to_csv(index=False), end="")
