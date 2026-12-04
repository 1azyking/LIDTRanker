"""Fixed-parameter MLP S-only, Se-only and joint transfer.

Run with the ldtnet environment: python mlp.py [--output-dir PATH].
Outputs are under scripts/results/mlp by default. No hyperparameter search.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from protocol import HERE, labeled_frame, material_splits, save_split_manifest, save_strategy_predictions, write_metrics
from model_mlp import LabelScaler, make_loader, predict, mse_loss
from lidtranker.model import LIDTScorer


# Exactly mlp.ipynb's fixed configuration and validation-MSE checkpoint rule.
PARAMS = dict(
    model_seed=4433,
    hidden_dims=[32],
    dropout=0.5038835115948683,
    noise_std=0.008851660733255415,
    lr=0.0008022075671617503,
    max_lr_factor=2.8238220756905394,
    weight_decay=0.00047091909436446485,
    grad_clip=1.4053151234982413,
    num_epochs=100,
    patience=10,
)


def fit(frame, train_ids, valid_ids, device):
    np.random.seed(PARAMS["model_seed"])
    torch.manual_seed(PARAMS["model_seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(PARAMS["model_seed"])
    scaler = LabelScaler(frame.loc[train_ids, "LDT"].to_numpy(dtype=np.float32))
    train_loader = make_loader(frame, train_ids, scaler, shuffle=True)
    valid_loader = make_loader(frame, valid_ids, scaler, shuffle=False)
    model = LIDTScorer(frame.shape[1] - 1, hidden_dims=PARAMS["hidden_dims"],
                   dropout=PARAMS["dropout"], noise_std=PARAMS["noise_std"],
                   use_weight_norm=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PARAMS["lr"],
                                  weight_decay=PARAMS["weight_decay"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=PARAMS["lr"] * PARAMS["max_lr_factor"],
        steps_per_epoch=len(train_loader), epochs=PARAMS["num_epochs"])
    best_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0
    for epoch in range(1, PARAMS["num_epochs"] + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = F.mse_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), PARAMS["grad_clip"])
            optimizer.step()
            scheduler.step()
        valid_loss = mse_loss(model, valid_loader, device)
        predict(model, train_loader, device)  # Match mlp.ipynb's RNG-consuming train pass.
        if valid_loss < best_loss - 1e-6:
            best_loss, best_state, best_epoch, wait = valid_loss, deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= PARAMS["patience"]:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, scaler, best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(HERE / "results/mlp"))
    parser.add_argument("--check-splits", action="store_true", help="print splits without training")
    args = parser.parse_args()
    parts, _ = material_splits()
    print({system: {key: len(ids) for key, ids in split.items()} for system, split in parts.items()})
    if args.check_splits:
        return

    torch.set_num_threads(4)
    device = torch.device("cuda:1" if torch.cuda.is_available() and torch.cuda.device_count() > 1 else
                          "cuda:0" if torch.cuda.is_available() else "cpu")
    frame = labeled_frame("embedding")
    output_dir = Path(args.output_dir)
    save_split_manifest(output_dir, parts, "mlp", PARAMS,
                        {"feature_set": "256 eg_mp embedding components",
                         "checkpoint_selection": "minimum validation MSE; patience 10"})
    rows = []
    for strategy, train_ids, valid_ids in (
        ("s_only", parts["S"]["train"], parts["S"]["valid"]),
        ("se_only", parts["Se"]["train"], parts["Se"]["valid"]),
        ("joint", parts["S"]["train"] + parts["Se"]["train"], parts["S"]["valid"] + parts["Se"]["valid"]),
    ):
        print("training", strategy, flush=True)
        model, scaler, best_epoch = fit(frame, train_ids, valid_ids, device)
        torch.save({"state_dict": model.state_dict(), "scaler_mean": scaler.mean,
                    "scaler_std": scaler.std, "params": PARAMS, "best_epoch": best_epoch,
                    "train_ids": train_ids, "valid_ids": valid_ids}, output_dir / f"{strategy}.pt")
        print(strategy, "best validation epoch", best_epoch, flush=True)

        def predictor(test_ids):
            loader = make_loader(frame, test_ids, scaler, shuffle=False)
            return scaler.inverse(predict(model, loader, device))

        rows.extend(save_strategy_predictions(output_dir, "mlp", strategy, frame,
                                              predictor, regression=True))
        write_metrics(output_dir, rows)


if __name__ == "__main__":
    main()
