import numpy as np
import torch
from torch.nn import functional as F


# Compute masked class-weighted stage loss from training labels only.
class StageLoss:
    # Configure the target column and number of stages.
    def __init__(self, classes=3, target='stage', mask='stage_mask'):
        self.classes, self.target, self.mask = classes, target, mask
        self.weight = None

    # Fit inverse-frequency weights on explicitly selected training rows.
    def fit(self, dataset, device):
        meta = dataset.selected_meta
        y = meta.loc[meta.stage_loss_mask.astype(bool), 'event_stage_id'].to_numpy(int)
        counts = np.bincount(y, minlength=self.classes).astype(float)
        if not len(y):
            raise ValueError('No valid stage targets in training data')
        self.weight = torch.tensor(counts.sum() / (self.classes * np.maximum(counts, 1)), dtype=torch.float32, device=device)

    # Ignore masked targets while retaining a differentiable empty loss.
    def __call__(self, logits, batch):
        mask = batch[self.mask].bool()
        return F.cross_entropy(logits.float()[mask], batch[self.target][mask], weight=self.weight) if mask.any() else logits.sum() * 0


# Compute masked vent-forecast loss with a training-only imbalance weight.
class ForecastLoss:
    # Configure the target and availability keys.
    def __init__(self, target='forecast', mask='forecast_mask'):
        self.target, self.mask, self.weight = target, mask, None

    # Estimate the negative-to-positive ratio from valid training targets.
    def fit(self, dataset, device):
        meta = dataset.selected_meta
        y = meta.loc[meta.forecast_loss_mask.astype(bool), 'vent_within_30s'].to_numpy(int)
        if not len(y):
            raise ValueError('No valid forecast targets in training data')
        self.weight = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32, device=device)

    # Suppress undefined post-vent targets in the binary loss.
    def __call__(self, logits, batch):
        mask = batch[self.mask].bool()
        return F.binary_cross_entropy_with_logits(logits.float()[mask], batch[self.target][mask], pos_weight=self.weight) if mask.any() else logits.sum() * 0
