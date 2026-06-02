"""
Loss functions for LMTFNet.

  - CenterLoss:   pulls intra-class feature embeddings toward class centers.
                  Used for all experiments (single or multi-condition training).

  - MMDLoss:      Gaussian-kernel MMD between same-class features from different
                  working conditions. Only applied when >=2 source conditions
                  are present in the training batch (i.e., Exp 2D).

  - CombinedLoss: wrapper that computes CE + lambda_c * CenterLoss
                  + lambda_m * MMDLoss, returning a dict of loss values
                  for logging.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CenterLoss(nn.Module):
    """
    Center Loss (Wen et al., ECCV 2016).
    Penalises the average squared distance between each sample's feature
    and its class center.

    Centers are updated via a separate SGD step (lr=center_lr) to decouple
    them from the main optimizer.

    Args:
        num_classes: number of fault categories
        feat_dim:    dimensionality of the feature embedding
        center_lr:   learning rate for center update (separate from main optimizer)
    """

    def __init__(self, num_classes: int, feat_dim: int, center_lr: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.center_lr = center_lr
        self.centers = nn.Parameter(
            torch.zeros(num_classes, feat_dim), requires_grad=False
        )
        nn.init.normal_(self.centers, mean=0.0, std=0.01)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, feat_dim) feature vectors
            labels:   (B,) class labels

        Returns:
            loss: scalar center loss
        """
        batch_size = features.size(0)
        # Distance between each sample and all centers
        dist = torch.cdist(features, self.centers)  # (B, num_classes)
        # Select distance to the true class center
        labels = labels.long()
        loss = dist[torch.arange(batch_size), labels].pow(2).mean()
        return loss

    def update_centers(self, features: torch.Tensor, labels: torch.Tensor):
        """
        Online center update (gradient-free).
        delta_c = sum of (c_j - x_i) for x_i in class j, normalised by count.
        Centers are updated as: c_j <- c_j - lr * delta_c_j
        """
        labels = labels.long()
        for cls in range(self.num_classes):
            mask = labels == cls
            if mask.sum() == 0:
                continue
            cls_feats = features[mask].detach()
            delta = self.centers[cls] - cls_feats.mean(dim=0)
            self.centers[cls] = self.centers[cls] - self.center_lr * delta


def _gaussian_kernel(x: torch.Tensor, y: torch.Tensor,
                     bandwidth: float = 1.0) -> torch.Tensor:
    """Gaussian (RBF) kernel K(x, y) = exp(-||x-y||^2 / (2*bandwidth^2))."""
    diff = x.unsqueeze(1) - y.unsqueeze(0)  # (n, m, d)
    sq_dist = (diff ** 2).sum(dim=-1)         # (n, m)
    return torch.exp(-sq_dist / (2 * bandwidth ** 2))


def _mmd_two_samples(x: torch.Tensor, y: torch.Tensor,
                     bandwidth: float = 1.0) -> torch.Tensor:
    """Unbiased estimate of squared MMD between two sample sets x and y."""
    Kxx = _gaussian_kernel(x, x, bandwidth)
    Kyy = _gaussian_kernel(y, y, bandwidth)
    Kxy = _gaussian_kernel(x, y, bandwidth)
    n, m = x.size(0), y.size(0)
    # Unbiased: exclude diagonal
    mmd = (Kxx.sum() - Kxx.trace()) / (n * (n - 1) + 1e-8) \
        + (Kyy.sum() - Kyy.trace()) / (m * (m - 1) + 1e-8) \
        - 2 * Kxy.mean()
    return mmd.clamp(min=0.0)


class MMDLoss(nn.Module):
    """
    Per-class MMD loss between feature distributions from different conditions.

    For each class c, collects features from condition A and condition B,
    then computes MMD(F_A_c, F_B_c). Averages over all classes and condition pairs.

    Only meaningful when the training batch contains >=2 conditions.
    Caller is responsible for disabling this loss for single-condition training.

    Args:
        bandwidth: Gaussian kernel bandwidth. Use None for median heuristic.
        min_samples: minimum samples per (class, condition) to compute MMD;
                     pairs below this threshold are skipped.
    """

    def __init__(self, bandwidth: Optional[float] = 1.0, min_samples: int = 4):
        super().__init__()
        self.bandwidth = bandwidth
        self.min_samples = min_samples

    def forward(self, features: torch.Tensor, labels: torch.Tensor,
                conditions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features:   (B, feat_dim) feature vectors
            labels:     (B,) class labels
            conditions: (B,) condition labels

        Returns:
            mmd_loss: scalar (0.0 if no valid pairs found)
        """
        unique_classes = labels.unique()
        unique_conditions = conditions.unique()

        if len(unique_conditions) < 2:
            return features.new_zeros(1).squeeze()

        total_mmd = features.new_zeros(1).squeeze()
        count = 0

        bw = self.bandwidth
        if bw is None:
            # Median heuristic
            with torch.no_grad():
                dists = torch.cdist(features, features)
                bw = float(dists.median().clamp(min=1e-4))

        for cls in unique_classes:
            cls_mask = labels == cls
            cls_feats = features[cls_mask]
            cls_conds = conditions[cls_mask]

            cond_list = cls_conds.unique()
            if len(cond_list) < 2:
                continue

            cond_feats = {}
            for cnd in cond_list:
                f = cls_feats[cls_conds == cnd]
                if len(f) >= self.min_samples:
                    cond_feats[int(cnd)] = f

            cond_ids = list(cond_feats.keys())
            for i in range(len(cond_ids)):
                for j in range(i + 1, len(cond_ids)):
                    mmd = _mmd_two_samples(cond_feats[cond_ids[i]],
                                           cond_feats[cond_ids[j]], bw)
                    total_mmd = total_mmd + mmd
                    count += 1

        if count == 0:
            return features.new_zeros(1).squeeze()

        return total_mmd / count


class CombinedLoss(nn.Module):
    """
    Combined loss: CE + lambda_center * CenterLoss + lambda_mmd * MMDLoss.

    Args:
        num_classes:   number of fault categories
        feat_dim:      feature embedding dimension (must match model output)
        lambda_center: weight for center loss
        lambda_mmd:    weight for MMD loss (set to 0.0 to disable)
        center_lr:     learning rate for center update
        mmd_bandwidth: Gaussian kernel bandwidth for MMD
    """

    def __init__(self, num_classes: int, feat_dim: int,
                 lambda_center: float = 0.01, lambda_mmd: float = 0.1,
                 center_lr: float = 0.5, mmd_bandwidth: float = 1.0):
        super().__init__()
        self.lambda_center = lambda_center
        self.lambda_mmd = lambda_mmd

        self.ce = nn.CrossEntropyLoss()
        self.center = CenterLoss(num_classes, feat_dim, center_lr)
        self.mmd = MMDLoss(bandwidth=mmd_bandwidth) if lambda_mmd > 0.0 else None

    def forward(self, logits: torch.Tensor, features: torch.Tensor,
                labels: torch.Tensor, conditions: torch.Tensor,
                use_mmd: bool = False) -> dict:
        """
        Args:
            logits:     (B, num_classes) classification output
            features:   (B, feat_dim) embedding before classifier
            labels:     (B,) ground-truth labels
            conditions: (B,) condition labels
            use_mmd:    whether to include MMD loss this step

        Returns:
            dict with keys: 'total', 'ce', 'center', 'mmd'
        """
        ce_loss = self.ce(logits, labels)
        center_loss = self.center(features, labels)

        mmd_loss = torch.zeros(1, device=logits.device).squeeze()
        if use_mmd and self.mmd is not None and self.lambda_mmd > 0.0:
            mmd_loss = self.mmd(features, labels, conditions)

        total = ce_loss + self.lambda_center * center_loss + self.lambda_mmd * mmd_loss

        return {
            "total": total,
            "ce": ce_loss.detach(),
            "center": center_loss.detach(),
            "mmd": mmd_loss.detach(),
        }
