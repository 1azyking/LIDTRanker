import numpy as np
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class GaussianNoise(nn.Module):
    def __init__(self, std: float = 0.01):
        super().__init__()
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.std > 0.0:
            return x + torch.randn_like(x) * self.std
        return x

class LIDTScorer(nn.Module):
    def __init__(
            self,
            in_dim: int,
            hidden_dims: Optional[list[int]] = None,
            dropout: float = 0.4,
            noise_std: float = 0.0,
            use_weight_norm: bool = True,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(in_dim)
        self.noise = GaussianNoise(noise_std)
        self.input_dropout = nn.Dropout(dropout)

        layers: list[nn.Module] = []
        prev = in_dim
        hidden_dims = [64] if hidden_dims is None else hidden_dims
        for h in hidden_dims:
            lin = nn.Linear(prev, h)
            if use_weight_norm:
                lin = nn.utils.parametrizations.weight_norm(lin)
            layers.append(lin)
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        lin = nn.Linear(prev, 1)
        if use_weight_norm:
            lin = nn.utils.parametrizations.weight_norm(lin)
        layers.append(lin)

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        x = self.noise(x)
        x = self.input_dropout(x)
        return self.net(x).squeeze(-1)

class LIDTRanker(nn.Module):
    def __init__(self, scorer: LIDTScorer, device: Optional[torch.device] = None):
        super().__init__()
        self.scorer = scorer
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.to(device)

    def forward_f(self, xi: torch.Tensor, xj: torch.Tensor) -> torch.Tensor:
        gi = self.scorer(xi)
        gj = self.scorer(xj)
        return gi - gj

    def predict_label(self, xi: torch.Tensor, xj: torch.Tensor, tau: float = 0.0) -> np.ndarray:
        prob = torch.sigmoid(self.forward_f(xi, xj))
        pred = torch.zeros_like(prob)
        pred[prob > 0.5 + tau] = 1
        pred[prob < 0.5 - tau] = -1
        return pred.long().cpu().numpy()

    @staticmethod
    def margin_loss(f, labels, weights=None, margin: float = 0.5, reduction="sum"):
        loss_per_sample = F.relu(-labels * f + margin)
        if weights is not None:
            loss_per_sample = loss_per_sample * weights
        if reduction == "sum":
            return loss_per_sample.sum()
        elif reduction == "mean":
            return loss_per_sample.mean()
        else:
            return loss_per_sample

    def train_epoch(
            self,
            train_loader,
            optimizer,
            scheduler=None,
            grad_clip: Optional[float] = None,
            margin: float = 0.5,
            weight_type: str = None,
    ) -> float:
        self.train()
        total_loss, total_weight = 0.0, 0.0

        for xb, xj, y, w, *rest in train_loader:
            xb = xb.to(self.device)  # (batch_size, feature_dim)
            xj = xj.to(self.device)
            y = y.to(self.device).float()  # integer to float

            weight_type = weight_type if weight_type is not None else "equal"
            w = w[weight_type].to(self.device)

            f = self.forward_f(xb, xj)
            # sum of weight * loss over a batch
            loss = self.margin_loss(f, y, w, margin=margin, reduction="sum")

            optimizer.zero_grad()
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(self.parameters(), grad_clip)
            optimizer.step()

            total_loss += loss.item()
            total_weight += w.sum().item()

            if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                scheduler.step()

        # weighted average loss over all samples
        avg = total_loss / total_weight

        return avg

    @torch.no_grad()
    def infer(
            self,
            infer_loader,
            evaluate: bool = True,
            weight_type: str = None,
            tau: float = 0.0,
    ):
        self.eval()
        preds, trues = [], []
        weights_all = []
        total_loss, total_weight = 0.0, 0.0

        for batch in infer_loader:
            xb, xj, y_true, w, *rest = batch
            xb = xb.to(self.device)
            xj = xj.to(self.device)
            y_true = y_true.to(self.device).float()

            weight_type = weight_type if weight_type is not None else "equal"
            w = w[weight_type].to(self.device)

            pred = self.predict_label(xb, xj, tau=tau)
            preds.extend(pred.tolist())

            if evaluate:
                y_pred = self.forward_f(xb, xj)
                loss = self.margin_loss(y_pred, y_true, w, reduction="sum")
                total_loss += loss.item()
                total_weight += w.sum().item()

                trues.extend(y_true.cpu().numpy().astype(int).tolist())
                weights_all.extend(w.cpu().numpy().tolist())

        if evaluate:
            wa_loss = total_loss / total_weight

            correct = (np.array(preds) == np.array(trues)).astype(float)
            wa_acc = np.sum(correct * np.array(weights_all)) / np.sum(weights_all)

            return wa_loss, wa_acc, preds, trues
        else:
            return preds

    @torch.no_grad()
    def score(self, x: torch.Tensor) -> np.ndarray:
        self.eval()
        x = x.to(self.device)
        return self.scorer(x).detach().cpu().numpy()
