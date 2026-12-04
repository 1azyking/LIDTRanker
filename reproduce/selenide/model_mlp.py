import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset


TRAIN_SHUFFLE_SEED = 42


TRAIN_BATCH_SIZE = 64


EVAL_BATCH_SIZE = 64


class ArrayDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class LabelScaler:
    def __init__(self, y_train: np.ndarray):
        y_train = np.asarray(y_train, dtype=np.float32)
        self.mean = float(y_train.mean())
        self.std = float(y_train.std()) + 1e-8

    def transform(self, y):
        return (y - self.mean) / self.std

    def inverse(self, y):
        return y * self.std + self.mean


def make_loader(labeled: pd.DataFrame, mat_ids: list[int], scaler: LabelScaler, shuffle: bool) -> DataLoader:
    frame = labeled.loc[mat_ids]
    if shuffle:
        frame = frame.sample(frac=1, random_state=TRAIN_SHUFFLE_SEED)
    X = frame.iloc[:, :-1].to_numpy(dtype=np.float32)
    y = scaler.transform(frame["LDT"].to_numpy(dtype=np.float32))
    batch_size = TRAIN_BATCH_SIZE if shuffle else EVAL_BATCH_SIZE
    return DataLoader(ArrayDataset(X, y), batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    outputs = [model(xb.to(device)).cpu() for xb, _ in loader]
    return torch.cat(outputs).numpy()


@torch.no_grad()
def mse_loss(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss, total_samples = 0.0, 0
    for xb, yb in loader:
        pred = model(xb.to(device))
        total_loss += F.mse_loss(pred, yb.to(device), reduction="sum").item()
        total_samples += xb.size(0)
    return total_loss / total_samples
