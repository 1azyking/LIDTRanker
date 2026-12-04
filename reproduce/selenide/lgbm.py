"""Fixed-parameter LightGBM S-only, Se-only, and joint transfer experiment.

Run with the ldtnet environment: python lgbm.py [--output-dir PATH].
Outputs are under scripts/results/lgbm by default. No hyperparameter search.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMRegressor

from protocol import HERE, labeled_frame, material_splits, save_split_manifest, save_strategy_predictions, write_metrics
from model_lgbm import LabelScaler, select_features


# Exactly lgbm.ipynb's fixed small-leaf configuration.
PARAMS = dict(
    num_leaves=19,
    max_depth=6,
    learning_rate=0.011413282480386063,
    n_estimators=92,
    min_child_samples=7,
    subsample=0.9745507658835603,
    colsample_bytree=0.9910791442556968,
    random_state=42,
    verbosity=-1,
    n_jobs=4,
    subsample_freq=0,
)


def fit(frame, ids):
    columns = list(frame.columns[:-1])
    train = frame.loc[ids].sample(frac=1, random_state=26)
    scaler = LabelScaler(train["LDT"].to_numpy(dtype=float))
    y = scaler.transform(train["LDT"].to_numpy(dtype=float))
    selected = select_features(train[columns].to_numpy(dtype=float), y, columns)
    model = LGBMRegressor(**PARAMS)
    model.fit(train[selected], y)
    return model, scaler, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(HERE / "results/lgbm"))
    parser.add_argument("--check-splits", action="store_true", help="print splits without training")
    args = parser.parse_args()
    parts, _ = material_splits()
    print({system: {key: len(ids) for key, ids in split.items()} for system, split in parts.items()})
    if args.check_splits:
        return

    output_dir = Path(args.output_dir)
    frame = labeled_frame("crystal81")
    save_split_manifest(output_dir, parts, "lgbm", PARAMS,
                        {"feature_set": "first 81 crystal features", "sequential": "not run"})
    rows = []
    for strategy, ids in (
        ("s_only", parts["S"]["train"]),
        ("se_only", parts["Se"]["train"]),
        ("joint", parts["S"]["train"] + parts["Se"]["train"]),
    ):
        print("training", strategy, flush=True)
        model, scaler, selected = fit(frame, ids)
        joblib.dump({"model": model, "label_scaler": scaler, "features": selected,
                     "params": PARAMS, "train_ids": ids}, output_dir / f"{strategy}.joblib")
        (output_dir / f"{strategy}_selected_features.json").write_text(json.dumps(selected, indent=2) + "\n")
        rows.extend(save_strategy_predictions(
            output_dir, "lgbm", strategy, frame,
            lambda test_ids: scaler.inverse(model.predict(frame.loc[test_ids, selected])),
            regression=True))
        write_metrics(output_dir, rows)


if __name__ == "__main__":
    main()
