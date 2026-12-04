import os
import json
import zipfile
import tempfile
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from alignn.models.alignn import ALIGNN, ALIGNNConfig
from jarvis.core.atoms import Atoms
from jarvis.core.graphs import Graph

class PairwiseDataset(Dataset):
    """
    Pytorch Dataset for pairwise learning tasks.

    This dataset is designed for training models that compare pairs of materials (A, B),
    predicting which one is better (or if they are tied) based on their feature vectors.

    The input is a dataframe of material pairs with corresponding labels and weights,
    plus a feature dictionary mapping each material ID to its feature vector.

    Args:
        pair_df: pd.DataFrame
            Expected columns include:
                - "matID_A", "matID_B": IDs of the two materials in the pair
                - "label": pairwise outcome (+1 if A > B, -1 if A < B, 0 if tie)
                - "pairIndex": unique integer identifier for each pair
                - "fusion", "weight", "confidence": scalar weights for training
            feature_dict: dict[str, np.ndarray]
            Dictionary mapping material IDs to their feature vectors.
        drop_tie: bool, default=True
            If True, remove pairs where label == 0 (ties).
        inverse: bool, default=False
            If True, swap A/B in each pair and flip label signs.
            (Useful for testing model invariance or creating inverse test sets.)
        shuffle: bool, default=False
            If True, shuffle dataset order randomly using the given seed.
        random_seed: int, default=42
            Random seed for reproducible shuffling.

    Attributes:
        pair_indices: np.ndarray
            Array of unique pair identifiers.
        pairs: np.ndarray
            Nx2 array containing material ID pairs [matID_A, matID_B].
        labels: np.ndarray
            Array of comparison labels (+1 / -1 / 0).
        fusion, weight, confidence: np.ndarray
            Additional scalar weights per pair used for loss computation or weighting.
        feature_dict: dict
            Mapping from material IDs to their feature vectors.
        feature_dim: int
            Dimensionality of feature vectors (inferred from the first entry).

    Returns:
        Each dataset item is a tuple:
            (
                feat_a: np.ndarray,  # feature vector of material A
                feat_b: np.ndarray,  # feature vector of material B
                label: float,  # comparison label (+1 / -1 / 0)
                pair_weight: dict,  # dict of available weighting values
                pair_index: int,  # pair index identifier
            )
    """
    def __init__(
            self,
            pair_df,
            feature_dict,
            drop_tie=True,
            inverse=False,
            shuffle=False,
            random_seed=42,
    ):
        df = pair_df.copy()

        # Optionally remove tie pairs (label is 0)
        if drop_tie:
            df = df[df["label"] != 0]

        # Optionally invert the pair order and flip the label sign
        if inverse:
            df[["matID_A", "matID_B"]] = df[["matID_B", "matID_A"]].values
            df["label"] = -df["label"].values

        # Optionally shuffle dataset for randomization
        if shuffle:
            df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)

        self.pair_indices = df["pairIndex"].values
        self.pairs = df[["matID_A", "matID_B"]].values
        self.labels = df["label"].values

        # Store per-pair auxiliary weights
        self.fusion = df["fusion"].values
        self.weight = df["weight"].values
        self.confidence = df["confidence"].values

        self.feature_dict = feature_dict

        first_key = next(iter(feature_dict))
        self.feature_dim = feature_dict[first_key].shape[0]

    def __len__(self):
        """Return the total number of pairs in the dataset."""
        return len(self.pairs)

    def __getitem__(self, idx):
        """
        Retrieve one data sample by index.

        Args:
            idx: int
                Index of the pair to retrieve.

        Returns:
            tuple:
                feat_a: np.ndarray  # feature vector for material A
                feat_b: np.ndarray  # feature vector for material B
                label: float  # pair label (+1, -1, or 0)
                pair_weight: dict  # {"fusion", "weight", "confidence", "equal": 1.0}
                pair_index: int  # unique identifier of the pair
        """
        pair_index = self.pair_indices[idx]
        a_id, b_id = self.pairs[idx]
        label = self.labels[idx]

        pair_weight = {
            "fusion": self.fusion[idx],
            "weight": self.weight[idx],
            "confidence": self.confidence[idx],
            "equal": 1.0  # constant baseline weight
        }

        feat_a = self.feature_dict[a_id]
        feat_b = self.feature_dict[b_id]

        return feat_a, feat_b, label, pair_weight, pair_index

def load_feature_dict(feature_csv, scaler: Optional = None, train_materials: Optional[list[int]] = None):
    """
    Load a feature dictionary from a CSV file and optionally apply scaling.

    This function reads a CSV file containing material IDs and their corresponding
    feature vectors, constructs a dictionary mapping each `matID` to a PyTorch tensor,
    and optionally applies normalization or standardization using a provided `scaler`.

    Args:
        feature_csv: str
            Path to the CSV file containing features. The expected format:
                - First column: "matID" (unique material identifier)
                - Remaining columns: numerical feature values.
        scaler: Optional[sklearn.preprocessing.Scaler], default=None
            A fitted or unfitted scikit-learn scaler (e.g., `StandardScaler`, `MinMaxScaler`).
            If provided, the function will fit the scaler on features from
            `train_materials` (if not already fitted) and transform all feature vectors.
        train_materials: Optional[list[int]], default=None
            List of material IDs used for fitting the scaler.
            Must be provided when `scaler` is not None.

    Returns:
        feature_dict: dict[str, torch.Tensor]
            Dictionary mapping each material ID to a PyTorch tensor of shape `(n_features,)`.
            - If scaling is applied: tensors are scaled according to the fitted scaler.
            - Otherwise: raw values from the CSV are used.

    Raises:
        ValueError:
            If `scaler` is provided but `train_materials` is missing.
    """
    df = pd.read_csv(feature_csv)
    feature_dict = {}

    feature_cols = df.columns[1:]
    for _, row in df.iterrows():
        feature = row[feature_cols].to_numpy(dtype=np.float32)
        feature_dict[row["matID"]] = feature

    if scaler:
        if not train_materials:
            raise ValueError("train_materials must be provided when scaling")

        train_features = [feature_dict[mat_id] for mat_id in train_materials if mat_id in feature_dict]
        train_features = np.stack(train_features, axis=0)

        # Fit the scaler on training features
        scaler.fit(train_features)

        # Apply scaling to all materials and convert to tensors
        for mat_id in feature_dict:
            feature_new = scaler.transform([feature_dict[mat_id]])[0]
            feature_dict[mat_id] = torch.tensor(feature_new, dtype=torch.float32)

    else:
        # Convert raw numpy feature arrays to tensors (no scaling)
        for mat_id in feature_dict:
            feature_dict[mat_id] = torch.tensor(feature_dict[mat_id], dtype=torch.float32)

    return feature_dict

def split_by_mat(
        feature_df,
        pairwise_df,
        test_size=0.2,
        valid_size=0.0,
        random_state=42,
        drop_tie=True,
        manual_test_mats=None,
        fill_test_mats=False,
):
    """
    Split materials and corresponding pairwise data into train/validation/test sets.

    This function performs a material-level data split, ensuring that
    no material appears in more than one subset (train/valid/test).
    Each pair in `pairwise_df` is assigned to a split based on whether
    either of its materials belongs to the corresponding material subset.

    Args:
        feature_df: pd.DataFrame
            DataFrame containing all materials and their features.
            Must include a "matID" column.
        pairwise_df: pd.DataFrame
            DataFrame of material pairs with columns ["matID_A", "matID_B", "label", ...].
        test_size: float, default=0.2
            Proportion of materials to allocate to the test set.
        valid_size: float, default=0.0
            Proportion of materials to allocate to the validation set (relative to total dataset).
            If 0, no validation split is created.
        random_state: int, default=42
            Random seed for reproducibility in random sampling.
        drop_tie: bool, default=True
            Whether to drop rows in `pairwise_df` where `label == 0` (ties or uncertain pairs).
        manual_test_mats: Optional[list[str]], default=None
            A predefined list of materials to always include in the test set.
        fill_test_mats: bool, default=False
            If True and `manual_test_mats` are fewer than target test size,
            additional materials will be randomly sampled to reach the target proportion.

    Returns:
        splits: dict[str, pd.DataFrame]
            Dictionary containing split DataFrames for:
                - "train": pairs containing only training materials
                - "valid": pairs containing any validation materials (if applicable)
                - "test":  pairs containing any test materials
        mats: dict[str, list[int]]
            Dictionary of material IDs belonging to each subset:
                - "train": list of indices of training materials
                - "valid": list of indices of validation materials (or None)
                - "test":  list of indices of test materials
    """
    all_mats = feature_df["matID"].unique().tolist()
    n_total = len(all_mats)
    target_n_test = round(n_total * test_size)

    # If manual test set is specified, respect it (optionally fill to target size)
    if manual_test_mats is not None:
        manual_test_mats = set(manual_test_mats)
        remaining_mats = [m for m in all_mats if m not in manual_test_mats]

        n_need_extra = 0
        if fill_test_mats:
            n_need_extra = max(0, target_n_test - len(manual_test_mats))
        if n_need_extra > 0:
            # Add randomly sampled materials to reach desired test set size
            extra_mats = np.random.choice(remaining_mats, size=n_need_extra, replace=False)
            test_mats = set(manual_test_mats) | set(extra_mats)
        else:
            test_mats = set(manual_test_mats)
        tr_valid_mats = [m for m in all_mats if m not in test_mats]
    else:
        tr_valid_mats, test_mats = train_test_split(
            all_mats, test_size=test_size, random_state=random_state
        )

    # Optionally create validation set (split from remaining training materials)
    if valid_size > 0:
        relative_valid_size = valid_size / (1 - test_size)
        train_mats, valid_mats = train_test_split(
            tr_valid_mats, test_size=relative_valid_size, random_state=random_state
        )
    else:
        train_mats, valid_mats = tr_valid_mats, []

    train_mats, valid_mats, test_mats = set(train_mats), set(valid_mats), set(test_mats)

    # Drop tie samples if requested
    if drop_tie:
        pairwise_df = pairwise_df[pairwise_df["label"] != 0].copy()
    else:
        pairwise_df = pairwise_df.copy()

    # Assign each pair to a split based on which materials it involves
    def assign_split(row):
        if row["matID_A"] in test_mats or row["matID_B"] in test_mats:
            return "test"
        elif valid_size > 0 and (
            row["matID_A"] in valid_mats or row["matID_B"] in valid_mats
        ):
            return "valid"
        else:
            return "train"

    pairwise_df["split"] = pairwise_df.apply(assign_split, axis=1)

    # Build output dictionaries
    splits = {
        "train": pairwise_df[pairwise_df["split"] == "train"].reset_index(drop=True),
        "valid": (
            pairwise_df[pairwise_df["split"] == "valid"].reset_index(drop=True)
            if valid_size > 0
            else None
        ),
        "test": pairwise_df[pairwise_df["split"] == "test"].reset_index(drop=True),
    }

    mats = {
        "train": list(train_mats),
        "valid": list(valid_mats) if valid_size > 0 else None,
        "test": list(test_mats),
    }

    return splits, mats

def split_by_pair(pairwise_df, test_size=0.2, valid_size=0.0, random_state=42, drop_tie=True):
    """
    Split pairwise data directly into train/validation/test sets at the pair level.

    Unlike `split_by_mat`, this function splits pairs independently,
    meaning the same material may appear in multiple subsets.
    This is suitable when data independence between materials is not required
    or when the goal is to evaluate pairwise generalization only.

    Args:
        pairwise_df: pd.DataFrame
            DataFrame containing material pairs and their labels.
            Must include columns ["matID_A", "matID_B", "label", ...].
        test_size: float, default=0.2
            Proportion of pairs to allocate to the test set.
        valid_size: float, default=0.0
            Proportion of pairs to allocate to the validation set (relative to the total dataset).
            If 0, no validation split is created.
        random_state: int, default=42
            Random seed for reproducibility in random sampling.
        drop_tie: bool, default=True
            Whether to drop pairs where `label == 0` (i.e., ties or ambiguous pairs).

    Returns:
        splits: dict[str, pd.DataFrame]
            Dictionary containing split DataFrames for:
                - "train": training pairs
                - "valid": validation pairs (if applicable)
                - "test":  test pairs
    """
    # Optionally remove tie pairs (label is 0)
    if drop_tie:
        pairwise_df = pairwise_df[pairwise_df["label"] != 0].copy()
    else:
        pairwise_df = pairwise_df.copy()

    # First split into (train + valid) and test subsets
    tr_val_pairs, test_pairs = train_test_split(
        pairwise_df,
        test_size=test_size,
        random_state=random_state
    )

    # Optionally split training data further into train and validation subsets
    if valid_size > 0:
        relative_valid_size = valid_size / (1 - test_size)
        train_pairs, valid_pairs = train_test_split(
            tr_val_pairs,
            test_size=relative_valid_size,
            random_state=random_state
        )
    else:
        train_pairs, valid_pairs = tr_val_pairs, None

    splits = {
        "train": train_pairs.reset_index(drop=True),
        "valid": valid_pairs.reset_index(drop=True) if valid_pairs is not None else None,
        "test": test_pairs.reset_index(drop=True),
    }

    return splits

def extract_alignn_embeddings(
        cifs_path: str,
        model_name: str = "mp_e_form_alignnn",
        model_path: str = "D:/PycharmProjects/alignn/pre-trained/",
        device: Optional[str] = None,
        save_csv_path: Optional[str] = None,
):
    """
    Extract latent embeddings from a pre-trained ALIGNN model for a set of CIF crystal files.

    This function loads a specified pre-trained ALIGNN model, processes all `.cif`
    crystal structure files in the given directory, and extracts graph-level
    representations (embeddings) from the model’s `readout` layer using a forward hook.

    Args:
        cifs_path: str
            Path to a folder containing CIF crystal files to be processed.
        model_name: str, default="mp_e_form_alignnn"
            Name (or partial name) of the target pre-trained ALIGNN model to load.
        model_path: str, default="D:/PycharmProjects/alignn/pre-trained/"
            Directory containing zipped pre-trained ALIGNN models (`.zip` files).
        device: Optional[str]
            Device to run the model on ("cuda" or "cpu"). Automatically detects GPU if available.
        save_csv_path: Optional[str]
            Optional path to save the extracted embeddings as a CSV file.

    Returns:
        embs: dict[str, list[float]]
            A dictionary mapping material IDs (derived from CIF filenames)
            to their corresponding ALIGNN embedding vectors.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_file, str_alignn_prop = None, None

    # Locate model zip file matching the given model_name
    for filename in os.listdir(model_path):
        if model_name in filename:
            model_file = os.path.join(model_path, filename)
            str_alignn_prop = filename[:-4]
            break
    assert str_alignn_prop is not None, f"model of {model_name} not found in {model_path}"

    # Read model checkpoint and configuration from the zip archive
    with zipfile.ZipFile(model_file, "r") as zp:
        names = zp.namelist()
        chks, cfg = [], []
        for name in names:
            if "checkpoint" in name and "pt" in name:
                chks.append(name)
            if "config.json" in name:
                cfg.append(name)
        config = json.loads(zp.read(cfg[0]))
        data = zp.read(chks[0])

    # Initialize ALIGNN model from config and load pretrained weights
    model = ALIGNN(ALIGNNConfig(**config["model"]))
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        filename = tmp.name
        tmp.write(data)
        tmp.flush()
    model.load_state_dict(torch.load(filename, map_location=device)["model"])
    os.remove(filename)
    model.to(device)
    model.eval()

    ids, gs, lgs, lats, error_ids = [], [], [], [], []

    # Convert CIF files into ALIGNN-compatible DGL graphs
    for filename in os.listdir(cifs_path):
        if filename.endswith(".cif"):
            cif_file = os.path.join(cifs_path, filename)
            try:
                atoms = Atoms.from_cif(cif_file, use_cif2cell=False)
                g, lg = Graph.atom_dgl_multigraph(atoms)
                lat = torch.tensor(atoms.lattice_mat)
                ids.append(filename[:-4])
                gs.append(g.to(device))
                lgs.append(lg.to(device))
                lats.append(lat.to(device))
            except Exception as e:
                error_ids.append(filename[:-4])
                print(f"Error processing {filename}: {e}")

    if len(error_ids) > 0:
        print(f"{len(error_ids)} errors occurred in cif_to_Atoms: {error_ids}")

    # Register forward hook on model’s readout layer to capture embeddings
    embeddings = {}
    def hook_fn(module, input, output):
        embeddings["current"] = output.detach().cpu()

    handle = model.readout.register_forward_hook(hook_fn)

    # Forward each structure through the model to extract embeddings
    embs = {}
    for i, mat_id in enumerate(ids):
        with torch.no_grad():
            pred = model([gs[i], lgs[i], lats[i]])
        embs[mat_id] = embeddings["current"].flatten().tolist()

    # Clean up the hook to avoid side effects
    handle.remove()

    if save_csv_path:
        df = pd.DataFrame.from_dict(embs, orient="index")
        df.index.name = "matID"
        df.columns = [f"feat{i+1}" for i in range(df.shape[1])]
        df.to_csv(save_csv_path)
        print(f"Embeddings saved to {save_csv_path}")

    return embs


def load_data(
        pair_csv,
        feat_csv,
        data_seed: int = 28,
        test_size: float = 0.1,
        valid_size: float = 0.1,
        drop_tie: bool = True,
        tr_batch_size: int = 64,
        te_batch_size: int = 128,
        inverse_test: bool = False,
        tie_test: bool = True,
        num_models: int = 1,
        test_mat_ids: list[int] = None,
        independent_test: bool = True,
        fill_test_mats: bool = False,
        cv: int = 1,
        scaler=None,
) -> dict:
    """
    Prepare pairwise datasets and dataloaders for model training, validation, and testing.

    This function integrates dataset splitting, feature normalization, and DataLoader
    construction for flexible experimental setups — including:
        (1) Independent test set evaluation
        (2) K-fold cross-validation
        (3) Multiple model ensembles with random splits

    Args:
        pair_csv: str
            Path to the CSV file containing material pairwise comparison data.
        feat_csv: str
            Path to the CSV file containing per-material features.
        data_seed: int, default=28
            Random seed for reproducibility of splits.
        test_size: float, default=0.1
            Fraction of data (by materials) reserved for test (must be larger than 0).
        valid_size: float, default=0.1
            Fraction reserved for validation (from remaining after test split; might be 0 if not needed).
        drop_tie: bool, default=True
            Whether to exclude pairs with label == 0 (ties).
        tr_batch_size: int, default=64
            Batch size for training DataLoaders.
        te_batch_size: int, default=128
            Batch size for validation and test DataLoaders.
        inverse_test: bool, default=False
            If True, creates an additional DataLoader with inverted pair order.
        tie_test: bool, default=True
            If True, creates a special test DataLoader with tie pairs only.
        num_models: int, default=1
            Number of independent training splits (for ensemble experiments).
        test_mat_ids: list[int], optional
            Manually specified material IDs for test set, overriding random selection.
        independent_test: bool, default=True
            If True, creates a completely independent test set split by materials.
        fill_test_mats: bool, default=False
            Whether to fill up the manually provided test materials to reach target test size.
        cv: int, default=1
            Number of folds for cross-validation. If >1, overrides `num_models`.
        scaler: sklearn Scaler, optional
            Feature scaler to normalize material feature vectors.

    Returns:
        data_loaders: dict
            Dictionary containing:
                - `"models"`: list of folds/splits, each with train/valid/valid_pure DataLoaders.
                - `"test"`: independent test DataLoader (if applicable).
                - `"pure"`, `"inverse"`, `"tie"`: optional evaluation sets.
    """
    pair_df = pd.read_csv(pair_csv)
    feat_df = pd.read_csv(feat_csv)

    # Cross-validation or single-model mode determines whether test set is independent
    # independent_test = True if num_models == 1 else independent_test

    # Split materials into train/valid/test sets at the material level
    splits, mats = split_by_mat(
        feat_df,
        pair_df,
        test_size=test_size,
        valid_size=valid_size,
        random_state=data_seed,
        drop_tie=drop_tie,
        manual_test_mats=test_mat_ids,
        fill_test_mats=fill_test_mats,
    )

    tr_pairs, te_pairs, val_pairs = splits["train"], splits["test"], splits["valid"]
    tr_mats, te_mats, val_mats = mats["train"], mats["test"], mats["valid"]

    if independent_test:
        remain_pairs = pd.concat([tr_pairs, val_pairs], ignore_index=True)
        if valid_size == 0:
            remain_mats = tr_mats
        else:
            remain_mats = np.concatenate((tr_mats, val_mats), axis=0)

        feat_dict = load_feature_dict(feat_csv, scaler=scaler, train_materials=tr_mats)

        # Independent test set loader
        te_pair_data = PairwiseDataset(te_pairs, feat_dict, drop_tie=drop_tie)
        te_loader = DataLoader(te_pair_data, batch_size=te_batch_size, shuffle=False)
        data_loaders = {"test": te_loader, "models": []}

        # Pure test set where both materials belong to test materials only
        pure_te_pairs = te_pairs[
            te_pairs["matID_A"].isin(te_mats) & te_pairs["matID_B"].isin(te_mats)
        ].copy()
        pure_te_pair_data = PairwiseDataset(pure_te_pairs, feat_dict, drop_tie=drop_tie)
        pure_te_loader = DataLoader(pure_te_pair_data, batch_size=te_batch_size, shuffle=False)
        data_loaders.update({"pure": pure_te_loader})

        # Optional inverse-order test loader
        if inverse_test:
            te_inv_pair_data = PairwiseDataset(te_pairs, feat_dict, drop_tie=drop_tie, inverse=True)
            te_inv_loader = DataLoader(te_inv_pair_data, batch_size=te_batch_size, shuffle=False)
            data_loaders.update({"inverse": te_inv_loader})

        # Optional tie-pair-only evaluation loader
        if tie_test:
            all_tie_pairs = pair_df[pair_df["label"] == 0].reset_index(drop=True)
            tie_dataset = PairwiseDataset(all_tie_pairs, feat_dict, drop_tie=False)
            tie_loader = DataLoader(tie_dataset, batch_size=te_batch_size, shuffle=False)
            data_loaders.update({"tie": tie_loader})

    else:
        # No independent test set: use all data for model training splits
        remain_pairs = pd.concat([tr_pairs, val_pairs, te_pairs], ignore_index=True)
        if valid_size > 0:
            remain_mats = np.concatenate((tr_mats, val_mats, te_mats), axis=0)
        else:
            remain_mats = np.concatenate((tr_mats, te_mats), axis=0)

        feat_dict = load_feature_dict(feat_csv, scaler=scaler)
        data_loaders = {"models": []}

    np.random.seed(data_seed)

    if cv > 1:
        # Cross-validation mode
        remain_pairs = remain_pairs.sample(frac=1, random_state=data_seed).reset_index(drop=True)
        np.random.shuffle(remain_mats)
        fold_size = len(remain_mats) // cv
        test_size_cv = 1 / cv
        num_iterations = cv
    else:
        # Single/multi-model mode
        data_seeds = np.random.choice(np.arange(0, 10000), size=num_models, replace=False)
        remain_valid_size = valid_size / (1 - test_size) if independent_test else test_size
        num_iterations = num_models

    for i in range(num_iterations):
        if cv > 1:
            start_idx = i * fold_size
            end_idx = (i + 1) * fold_size if i < cv - 1 else len(remain_mats)
            val_mats_i = remain_mats[start_idx:end_idx].tolist()
            splits_i, mats_i = split_by_mat(
                feat_df,
                remain_pairs,
                test_size=test_size_cv,
                valid_size=0.0,
                fill_test_mats=False,
                manual_test_mats=val_mats_i,
                drop_tie=drop_tie,
            )
        elif remain_valid_size > 0:
            splits_i, mats_i = split_by_mat(
                feat_df,
                remain_pairs,
                test_size=remain_valid_size,
                valid_size=0.0,
                random_state=int(data_seeds[i]),
                drop_tie=drop_tie
            )
        else:
            splits_i, mats_i = splits, mats

        tr_pairs, val_pairs = splits_i["train"], splits_i["test"]

        tr_pair_data = PairwiseDataset(tr_pairs, feat_dict, drop_tie=drop_tie, shuffle=True)
        val_pair_data = PairwiseDataset(val_pairs, feat_dict, drop_tie=drop_tie)

        tr_loader = DataLoader(tr_pair_data, batch_size=tr_batch_size, shuffle=False)
        val_loader = DataLoader(val_pair_data, batch_size=te_batch_size, shuffle=False)

        val_pure_pairs = val_pairs[
            (val_pairs["matID_A"].isin(mats_i["test"])) &
            (val_pairs["matID_B"].isin(mats_i["test"]))
            ].copy()
        val_pure_data = PairwiseDataset(val_pure_pairs, feat_dict, drop_tie=drop_tie)
        val_pure_loader = DataLoader(val_pure_data, batch_size=te_batch_size, shuffle=False)

        data_loaders["models"].append({
            "train": tr_loader,
            "valid": val_loader,
            "valid_pure": val_pure_loader
        })

    return data_loaders