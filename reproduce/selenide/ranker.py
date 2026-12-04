"""Fixed-parameter LIDTRanker S-only, Se-only and joint transfer.

Run with the ldtnet environment: python ranker.py [--output-dir PATH].
Outputs are under scripts/results/ranker by default. No hyperparameter search.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from protocol import (DATA, HERE, labeled_frame, material_splits,
                      save_split_manifest, save_strategy_predictions, write_metrics)
from lidtranker.data import PairwiseDataset
from lidtranker.train import train


# Exactly the current ranker.ipynb and ranker-Se.ipynb settings. Both now use
# weight_type=None. Sequential starts from the S-only selected checkpoint.
PARAMS = dict(
    model_seed=100,
    weight_type=None,
    hidden_dims=[64],
    dropout=0.469352385661668,
    noise_std=0.00513631553405453,
    lr=0.000794769694300506,
    max_lr=0.000794769694300506 * 2.67735506364558,
    weight_decay=1.05896015173966e-6,
    grad_clip=2.63764394624505,
    margin=0.23319468163917,
    use_onecycle=True,
    use_weight_norm=True,
    tau=0.0,
    num_epochs=100,
    patience=10,
    verbose=False,
    device="cuda" if torch.cuda.is_available() else "cpu"
)
JOINT_PAIR_CSV = DATA / "joint/pairs_moderate.csv"


def joint_loaders(parts, frame):
    """Train on both systems; validate on pairs touching either notebook's valid IDs."""
    train_ids = set(parts["S"]["train"] + parts["Se"]["train"])
    valid_ids = set(parts["S"]["valid"] + parts["Se"]["valid"])
    test_ids = set(parts["S"]["test"] + parts["Se"]["test"])
    assert train_ids.isdisjoint(valid_ids | test_ids) and valid_ids.isdisjoint(test_ids)
    pool = train_ids | valid_ids
    pairs = pd.read_csv(JOINT_PAIR_CSV)
    pairs = pairs[(pairs["label"] != 0) & pairs["matID_A"].isin(pool) & pairs["matID_B"].isin(pool)].copy()
    train_pairs = pairs[pairs["matID_A"].isin(train_ids) & pairs["matID_B"].isin(train_ids)]
    valid_pairs = pairs[~(pairs["matID_A"].isin(train_ids) & pairs["matID_B"].isin(train_ids))]
    valid_pure_pairs = valid_pairs[valid_pairs["matID_A"].isin(valid_ids) & valid_pairs["matID_B"].isin(valid_ids)]
    assert len(train_pairs) and len(valid_pairs) and len(valid_pure_pairs)
    assert not (set(pairs["matID_A"]) | set(pairs["matID_B"])) & test_ids
    feature_cols = list(frame.columns[:-1])
    feature_dict = {int(mid): torch.tensor(row, dtype=torch.float32)
                    for mid, row in zip(frame.index, frame[feature_cols].to_numpy(dtype="float32"))}

    def loader(pair_frame, batch, shuffle):
        dataset = PairwiseDataset(pair_frame, feature_dict, drop_tie=True,
                                  shuffle=shuffle, random_seed=42)
        return DataLoader(dataset, batch_size=batch, shuffle=False)

    print("joint pairs", len(train_pairs), len(valid_pairs), len(valid_pure_pairs), flush=True)
    return {"train": loader(train_pairs, 64, True),
            "valid": loader(valid_pairs, 128, False),
            "valid_pure": loader(valid_pure_pairs, 128, False)}


def fit(loaders):
    model, val_acc, valid_pure_acc, train_acc = train(
        tr_loader=loaders["train"],
        val_loader=loaders["valid"],
        val_pure_loader=loaders["valid_pure"],
        **PARAMS,
    )
    print("checkpoint accuracies", {"train": train_acc, "valid": val_acc,
                                   "valid_pure": valid_pure_acc}, flush=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(HERE / "results/ranker"))
    parser.add_argument("--check-splits", action="store_true", help="print splits without training")
    args = parser.parse_args()
    parts, notebook_loaders = material_splits()
    print({system: {key: len(ids) for key, ids in split.items()} for system, split in parts.items()})
    if args.check_splits:
        return

    frame = labeled_frame("embedding")
    output_dir = Path(args.output_dir)
    save_split_manifest(output_dir, parts, "ranker", PARAMS,
                        {"feature_set": "256 eg_mp embedding components",
                         "joint_pair_csv": str(JOINT_PAIR_CSV),
                         "checkpoint_selection": "minimum pairwise validation loss; patience 10"})
    rows = []
    for strategy in ("s_only", "se_only", "joint"):
        if strategy == "s_only":
            loaders = notebook_loaders["S"]["models"][0]
        elif strategy == "se_only":
            loaders = notebook_loaders["Se"]["models"][0]
        else:
            loaders = joint_loaders(parts, frame)
        print("training", strategy, flush=True)
        model = fit(loaders)
        torch.save({"state_dict": model.state_dict(), "params": PARAMS, "strategy": strategy,
                    "train_ids": (parts["S"]["train"] + parts["Se"]["train"] if strategy == "joint" else
                                  parts["S"]["train"] if strategy == "s_only" else parts["Se"]["train"]),
                    "valid_ids": (parts["S"]["valid"] + parts["Se"]["valid"] if strategy == "joint" else
                                  parts["S"]["valid"] if strategy == "s_only" else parts["Se"]["valid"])},
                   output_dir / f"{strategy}.pt")

        def predictor(test_ids):
            x = torch.tensor(frame.loc[test_ids, frame.columns[:-1]].to_numpy(dtype="float32"))
            return model.score(x)

        rows.extend(save_strategy_predictions(output_dir, "ranker", strategy, frame,
                                              predictor, regression=False))
        write_metrics(output_dir, rows)


if __name__ == "__main__":
    main()