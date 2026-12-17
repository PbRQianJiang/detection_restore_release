"""Surface features and weighted residual score corrector (Trestore)."""

from collections import Counter

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from .conditions import TRESTORE_CONDITION_WEIGHTS


def surface_features(text):
    """Return Distinct-2, trigram repeat ratio, and character entropy."""
    words = text.split()
    bigrams = list(zip(words[:-1], words[1:]))
    trigrams = list(zip(words[:-2], words[1:-1], words[2:]))
    counts = Counter(trigrams)
    repeat_ratio = sum(count for count in counts.values() if count > 1) / max(1, len(trigrams))

    char_counts = np.asarray(list(Counter(text).values()), dtype=np.float64)
    if char_counts.size:
        probabilities = char_counts / char_counts.sum()
        char_entropy = float(-(probabilities * np.log2(probabilities)).sum())
    else:
        char_entropy = 0.0

    distinct2 = len(set(bigrams)) / max(1, len(bigrams))
    return np.asarray([distinct2, repeat_ratio, char_entropy], dtype=np.float32)


class Trestore:
    """Three-feature MLP that predicts a residual offset to detector scores."""

    def __init__(self, condition_weights=None, steps=500, learning_rate=0.01,
                 l2=0.01, seed=20261208, device="cpu"):
        self.condition_weights = dict(condition_weights or TRESTORE_CONDITION_WEIGHTS)
        self.steps = int(steps)
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.scaler = None
        self.network = None

    def fit(self, base_scores, features, labels, conditions):
        """Fit on user-provided training examples.

        ``labels`` uses 0 for human and 1 for AI. Every condition is weighted
        according to ``condition_weights``; the two highest-stochasticity
        conditions receive twice the default weight.
        """
        base = np.asarray(base_scores, dtype=np.float32).reshape(-1)
        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=np.float32).reshape(-1)
        conditions = np.asarray(conditions, dtype=object).reshape(-1)
        n = len(base)
        if x.shape != (n, 3) or len(y) != n or len(conditions) != n:
            raise ValueError("expected N scores, N x 3 features, N labels, and N conditions")
        if not np.isfinite(base).all() or not np.isfinite(x).all():
            raise ValueError("training scores and features must be finite")
        if not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("labels must be 0 (human) or 1 (AI)")

        weights = np.zeros(n, dtype=np.float32)
        present_conditions = sorted(set(conditions.tolist()))
        for condition in present_conditions:
            if condition not in self.condition_weights:
                raise ValueError(f"unknown condition: {condition}")
            condition_mask = conditions == condition
            condition_weight = float(self.condition_weights[condition])
            for label in (0.0, 1.0):
                mask = condition_mask & (y == label)
                count = int(mask.sum())
                if count:
                    weights[mask] = 0.5 * condition_weight / count
        if not np.any(weights):
            raise ValueError("no weighted training examples")

        self.scaler = StandardScaler().fit(x)
        x_tensor = torch.as_tensor(self.scaler.transform(x), device=self.device, dtype=torch.float32)
        score_tensor = torch.as_tensor(base, device=self.device, dtype=torch.float32)
        label_tensor = torch.as_tensor(y, device=self.device, dtype=torch.float32)
        weight_tensor = torch.as_tensor(weights, device=self.device, dtype=torch.float32)

        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        self.network = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 1)).to(self.device)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.learning_rate)
        self.network.train()
        for _ in range(self.steps):
            optimizer.zero_grad(set_to_none=True)
            offset = self.network(x_tensor).squeeze(-1)
            per_example = F.binary_cross_entropy_with_logits(
                score_tensor + offset, label_tensor, reduction="none"
            )
            loss = (per_example * weight_tensor).sum() / weight_tensor.sum()
            loss = loss + self.l2 * sum(parameter.square().sum() for parameter in self.network.parameters())
            loss.backward()
            optimizer.step()
        self.network.eval()
        return self

    @torch.no_grad()
    def predict(self, base_scores, features):
        """Return detector scores after adding the learned residual offset."""
        if self.network is None or self.scaler is None:
            raise RuntimeError("call fit before predict")
        base = np.asarray(base_scores, dtype=np.float32).reshape(-1)
        x = np.asarray(features, dtype=np.float32)
        if x.shape != (len(base), 3):
            raise ValueError("expected one three-dimensional feature vector per score")
        x_tensor = torch.as_tensor(self.scaler.transform(x), device=self.device, dtype=torch.float32)
        offset = self.network(x_tensor).squeeze(-1).detach().cpu().numpy()
        return base + offset
