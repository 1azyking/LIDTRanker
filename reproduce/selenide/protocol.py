"""Shared material splits, data, metrics, and output for the three transfer runs."""

import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("LIDTRANKER_ARCHIVE", Path(__file__).resolve().parents[3] / "archive")).resolve()
DATA = ROOT / "datasets"
HERE = Path.cwd() / "outputs"


from lidtranker.data import load_data  # noqa: E402
from metrics import ranking_metrics, regression_metrics  # noqa: E402

TEST_IDS = {
    "S": [1, 2, 6, 18, 22, 26, 29, 33, 35, 55, 56, 67, 75, 89, 126, 131, 144, 146, 185, 187],
    "Se": [308, 317, 321, 332, 338, 341, 345, 346, 347, 351],
}
PAIR_CSV = {
    "S": DATA / "sulfide/pairs_moderate.csv",
    "Se": DATA / "selenide/pairs_moderate.csv",
}
EMBEDDING_CSV = {
    "S": DATA / "sulfide/eg_mp.csv",
    "Se": DATA / "selenide/eg_mp.csv",
}
CRYSTAL_CSV = {"S": DATA / "sulfide/crystal_descriptors.csv", "Se": DATA / "selenide/crystal_descriptors.csv"}
LABEL_CSV = {"S": DATA / "sulfide/literature_lidt.csv", "Se": DATA / "selenide/literature_lidt.csv"}


def material_splits():
    """Recreate the two notebook splits with their exact load_data arguments."""
    loaders = {}
    parts = {}
    for system, seed in (("S", int(os.environ.get("LIDTRANKER_S_SEED", "9999"))),
                         ("Se", int(os.environ.get("LIDTRANKER_SE_SEED", "9998")))):
        result = load_data(
            pair_csv=str(PAIR_CSV[system]),
            feat_csv=str(EMBEDDING_CSV[system]),
            data_seed=seed,
            test_size=0.1,
            valid_size=0.05,
            drop_tie=True,
            tr_batch_size=64,
            te_batch_size=128,
            inverse_test=True,
            tie_test=True,
            num_models=1,
            scaler=None,
            test_mat_ids=TEST_IDS[system],
            independent_test=True,
            cv=1,
        )
        valid = sorted(np.unique(result["models"][0]["valid_pure"].dataset.pairs.reshape(-1)).astype(int).tolist())
        test = sorted(np.unique(result["pure"].dataset.pairs.reshape(-1)).astype(int).tolist())
        all_ids = pd.read_csv(EMBEDDING_CSV[system], usecols=["matID"])["matID"].astype(int).tolist()
        train = [mid for mid in all_ids if mid not in set(valid + test)]
        assert test == sorted(TEST_IDS[system])
        assert len(set(all_ids)) == len(all_ids)
        assert len(train) + len(valid) + len(test) == len(all_ids)
        assert not (set(train) & set(valid) or set(train) & set(test) or set(valid) & set(test))
        parts[system] = {"train": train, "valid": valid, "test": test}
        loaders[system] = result
    # assert parts["S"]["valid"] == [4, 8, 30, 72, 88, 95, 101, 136, 173, 204, 214]
    # assert parts["Se"]["valid"] == [305, 323, 343, 348]
    # assert [len(parts[s][p]) for s, p in (("S", "train"), ("S", "valid"), ("S", "test"),
    #                                        ("Se", "train"), ("Se", "valid"), ("Se", "test"))] == [169, 11, 20, 47, 4, 10]
    return parts, loaders


def labeled_frame(kind):
    """Concatenate S and Se features and LDT labels, preserving notebook columns."""
    source = CRYSTAL_CSV if kind == "crystal81" else EMBEDDING_CSV
    frames = []
    for system in ("S", "Se"):
        raw = pd.read_csv(source[system])
        columns = list(raw.columns[1:82]) if kind == "crystal81" else list(raw.columns[1:])
        frame = raw.set_index("matID")[columns].copy()
        ldt = pd.read_csv(LABEL_CSV[system]).set_index("matID")["LDT"].astype(float)
        frame["LDT"] = ldt.loc[frame.index]
        frames.append(frame)
    assert list(frames[0].columns) == list(frames[1].columns)
    result = pd.concat(frames)
    assert result.index.is_unique and result.notna().all().all()
    assert result.shape[1] == (82 if kind == "crystal81" else 257)
    return result


def save_split_manifest(output_dir, parts, model, params, extra=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": model,
        "split_source": "ranker.ipynb and ranker-Se.ipynb, 5% material validation per system",
        "splits": parts,
        "joint_train": parts["S"]["train"] + parts["Se"]["train"],
        "joint_valid": parts["S"]["valid"] + parts["Se"]["valid"],
        "hyperparameters": params,
    }
    if extra:
        manifest.update(extra)
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def save_strategy_predictions(output_dir, model_name, strategy, frame, predictor, regression):
    """Evaluate both untouched outer test sets and save per-material predictions."""
    rows = []
    for system in ("S", "Se"):
        ids = TEST_IDS[system]
        pred = np.asarray(predictor(ids), dtype=float).reshape(-1)
        true = frame.loc[ids, "LDT"].to_numpy(dtype=float)
        assert pred.shape == true.shape and np.isfinite(pred).all()
        metric = regression_metrics(pred, true) if regression else ranking_metrics(pred, true)
        pd.DataFrame({"matID": ids, "LDT": true, "prediction": pred}).to_csv(
            output_dir / f"{strategy}_{system}_predictions.csv", index=False)
        rows.append({"model": model_name, "strategy": strategy, "test_system": system,
                     "n_test": len(ids), **metric})
    return rows


def write_metrics(output_dir, rows):
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "metrics.csv", index=False)
    print(result.to_string(index=False), flush=True)
