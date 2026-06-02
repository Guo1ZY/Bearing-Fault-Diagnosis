"""
Baseline models for comparison:
  - CNN1D:   Simple 4-layer 1D CNN (most basic baseline)
  - WDCNN:   Wide first-kernel 1D CNN (Zhang et al., Sensors 2017)
  - MSCNN:   Multi-scale CNN with standard (non-DS) convolutions
  - DSConvNet: Single-branch DSConv model (no freq branch, no multi-scale)

All models expose the same interface:
  forward(x) -> (logits, features)
  where features is the penultimate embedding before the classifier FC layer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .modules import DepthwiseSeparableConv1d, SEBlock1d
except ImportError:
    from modules import DepthwiseSeparableConv1d, SEBlock1d


# ---------------------------------------------------------------------------
# CNN1D — simple 4-layer 1D CNN
# ---------------------------------------------------------------------------

class CNN1D(nn.Module):
    """
    Simple 4-layer 1D-CNN baseline.
    Input: (B, 1, 1024)
    """

    def __init__(self, num_classes: int = 4, input_length: int = 1024):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=64, stride=2, padding=32, bias=False),
            nn.BatchNorm1d(16), nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),

            nn.Conv1d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),

            nn.Conv1d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.feat_dim = 64
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor):
        feat = self.features(x)
        feat = self.gap(feat).squeeze(-1)  # (B, 64)
        logits = self.classifier(feat)
        return logits, feat


# ---------------------------------------------------------------------------
# WDCNN — wide first-kernel 1D CNN (adapted from Zhang et al. 2017)
# ---------------------------------------------------------------------------

class WDCNN(nn.Module):
    """
    Wide-kernel 1D CNN. Uses a large first kernel (64) to capture
    long-range patterns and suppress noise.
    Input: (B, 1, 1024)
    """

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            # Wide first kernel
            nn.Conv1d(1, 16, kernel_size=64, stride=2, padding=32, bias=False),
            nn.BatchNorm1d(16), nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),

            nn.Conv1d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),

            nn.Conv1d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),

            nn.Conv1d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.feat_dim = 64
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor):
        feat = self.features(x)
        feat = self.gap(feat).squeeze(-1)
        logits = self.classifier(feat)
        return logits, feat


# ---------------------------------------------------------------------------
# MSCNN — multi-scale CNN (standard convolutions, no DSConv)
# ---------------------------------------------------------------------------

class MSCNN(nn.Module):
    """
    Multi-scale CNN with parallel standard convolution branches
    (not depthwise separable). Used to isolate the contribution
    of the multi-scale design from the DSConv compression.
    Input: (B, 1, 1024)
    """

    def __init__(self, num_classes: int = 4, branch_channels: int = 16,
                 out_channels: int = 64):
        super().__init__()
        kernel_sizes = (7, 15, 31)

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, branch_channels, k, padding=k // 2, bias=False),
                nn.BatchNorm1d(branch_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2, 2),
            )
            for k in kernel_sizes
        ])

        concat_ch = branch_channels * len(kernel_sizes)
        self.neck = nn.Sequential(
            nn.Conv1d(concat_ch, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels), nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels), nn.ReLU(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.feat_dim = out_channels
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(out_channels, num_classes),
        )

    def forward(self, x: torch.Tensor):
        branch_outs = [b(x) for b in self.branches]
        out = torch.cat(branch_outs, dim=1)
        out = self.neck(out)
        feat = self.gap(out).squeeze(-1)
        logits = self.classifier(feat)
        return logits, feat


# ---------------------------------------------------------------------------
# DSConvNet — lightweight DSConv (no freq branch, no multi-scale)
# Used in ablation A1 (single-scale) variant
# ---------------------------------------------------------------------------

class DSConvNet(nn.Module):
    """
    Single-branch depthwise separable convolution network.
    Single kernel size (no multi-scale). No frequency branch.
    Used as ablation variant A1 (establishes DSConv baseline contribution).
    Input: (B, 1, 1024)
    """

    def __init__(self, num_classes: int = 4, channels: int = 32,
                 kernel_size: int = 15):
        super().__init__()
        self.features = nn.Sequential(
            DepthwiseSeparableConv1d(1, channels // 2, kernel_size,
                                      padding=kernel_size // 2),
            nn.MaxPool1d(2, 2),
            DepthwiseSeparableConv1d(channels // 2, channels, 7, padding=3),
            nn.MaxPool1d(2, 2),
            DepthwiseSeparableConv1d(channels, channels, 5, padding=2),
            nn.MaxPool1d(2, 2),
            DepthwiseSeparableConv1d(channels, channels, 3, padding=1),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.feat_dim = channels
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(channels, num_classes),
        )

    def forward(self, x: torch.Tensor):
        feat = self.features(x)
        feat = self.gap(feat).squeeze(-1)
        logits = self.classifier(feat)
        return logits, feat


# ---------------------------------------------------------------------------
# ECA1DNet — Efficient Channel Attention 1D CNN (2024)
# Reference: ECA-Net style channel attention adapted to 1D signals for
# lightweight bearing fault diagnosis. Used in multiple 2024 papers.
# ---------------------------------------------------------------------------

class ECABlock1d(nn.Module):
    """Efficient Channel Attention for 1D features (no dimensionality reduction)."""
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, L)
        att = self.gap(x).squeeze(-1).unsqueeze(1)  # (B, 1, C)
        att = att.transpose(-1, -2)                   # (B, C, 1)
        att = self.conv(att.transpose(-1, -2))        # (B, 1, C)
        att = att.transpose(-1, -2)                   # (B, C, 1)
        return x * self.sigmoid(att)


class ECA1DNet(nn.Module):
    """
    Lightweight 1D CNN with Efficient Channel Attention.
    Total: ~8K params.
    """

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(1, 16, 64, stride=2, padding=32, bias=False),
            nn.BatchNorm1d(16), nn.ReLU(inplace=True),
            ECABlock1d(16, 3),
            nn.MaxPool1d(2, 2),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            ECABlock1d(32, 3),
            nn.MaxPool1d(2, 2),
        )
        self.block3 = nn.Sequential(
            nn.Conv1d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            ECABlock1d(64, 3),
            nn.MaxPool1d(2, 2),
        )
        self.block4 = nn.Sequential(
            nn.Conv1d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.feat_dim = 64
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        feat = self.block1(x)
        feat = self.block2(feat)
        feat = self.block3(feat)
        feat = self.block4(feat)
        feat = self.gap(feat).squeeze(-1)
        logits = self.classifier(feat)
        return logits, feat


# ---------------------------------------------------------------------------
# Transformer1D — Lightweight 1D Transformer Encoder (2024)
# Uses learnable positional encoding and 2-layer transformer.
# Total: ~35K params (comparable to WDCNN).
# ---------------------------------------------------------------------------

class Transformer1D(nn.Module):
    """
    Lightweight 1D Transformer for bearing fault diagnosis.
    Input signal is projected via strided conv, then processed by
    a 2-layer Transformer encoder with 4 attention heads.
    """

    def __init__(self, num_classes: int = 4, input_length: int = 1024,
                 d_model: int = 64, nhead: int = 4, num_layers: int = 2,
                 dim_feedforward: int = 128, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model

        # Patchify: strided conv to reduce sequence length
        self.patchify = nn.Sequential(
            nn.Conv1d(1, d_model, kernel_size=16, stride=8, padding=8, bias=False),
            nn.BatchNorm1d(d_model),
            nn.ReLU(inplace=True),
        )

        # Learnable positional encoding
        max_len = input_length // 8 + 2
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.feat_dim = d_model
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        # x: (B, 1, L)
        x = self.patchify(x)  # (B, d_model, L')
        x = x.transpose(1, 2)  # (B, L', d_model)
        seq_len = x.size(1)
        x = x + self.pos_embed[:, :seq_len, :]
        x = self.transformer(x)  # (B, L', d_model)
        feat = x.mean(dim=1)     # (B, d_model) global average pooling
        logits = self.classifier(feat)
        return logits, feat


# ---------------------------------------------------------------------------
# ConvNeXt1D — Modernized 1D CNN (2024 style)
# Inverted bottleneck with large kernel, LayerNorm, GELU activation.
# Inspired by ConvNeXt design principles adapted to 1D signals.
# ---------------------------------------------------------------------------

class ConvNeXtBlock1d(nn.Module):
    """ConvNeXt-style block for 1D: depthwise 7x1 -> LN -> 1x1 expand -> GELU -> 1x1 contract."""

    def __init__(self, dim: int, kernel_size: int = 7, expansion: int = 4):
        super().__init__()
        hidden = dim * expansion
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, hidden, 1, bias=False)
        self.act = nn.GELU()
        self.pw2 = nn.Conv1d(hidden, dim, 1, bias=False)
        self.gamma = nn.Parameter(torch.ones(1, dim, 1) * 1e-6)  # layer scale

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        x = self.pw1(x)
        x = self.act(x)
        x = self.pw2(x)
        return residual + self.gamma * x


class ConvNeXt1D(nn.Module):
    """
    ConvNeXt-1D: Modern CNN for bearing fault diagnosis.
    Uses large-kernel depthwise conv + inverted bottleneck.
    Total: ~15K params.
    """

    def __init__(self, num_classes: int = 4, dims: list = [16, 32, 64],
                 depths: list = [2, 2, 2]):
        super().__init__()
        # Stem
        self.stem = nn.Sequential(
            nn.Conv1d(1, dims[0], kernel_size=16, stride=4, padding=8, bias=False),
            nn.BatchNorm1d(dims[0]),
            nn.GELU(),
        )

        # Stages
        self.stages = nn.ModuleList()
        in_dim = dims[0]
        for i, (dim, depth) in enumerate(zip(dims, depths)):
            # Downsample between stages
            if i > 0:
                self.stages.append(
                    nn.Conv1d(in_dim, dim, kernel_size=3, stride=2, padding=1, bias=False)
                )
            else:
                self.stages.append(nn.Identity())

            # ConvNeXt blocks
            for _ in range(depth):
                self.stages.append(ConvNeXtBlock1d(dim))
            in_dim = dim

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.feat_dim = dims[-1]
        self.classifier = nn.Sequential(
            nn.LayerNorm(dims[-1]),
            nn.Linear(dims[-1], num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        feat = self.gap(x).squeeze(-1)
        logits = self.classifier(feat)
        return logits, feat


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_baseline(name: str, num_classes: int = 4, **kwargs) -> nn.Module:
    """
    Args:
        name: one of 'cnn1d', 'wdcnn', 'mscnn', 'dsconv',
              'eca1d', 'transformer1d', 'convnext1d'
        num_classes: number of output classes
    """
    name = name.lower()
    if name == "cnn1d":
        return CNN1D(num_classes=num_classes, **kwargs)
    elif name == "wdcnn":
        return WDCNN(num_classes=num_classes, **kwargs)
    elif name == "mscnn":
        return MSCNN(num_classes=num_classes, **kwargs)
    elif name == "dsconv":
        return DSConvNet(num_classes=num_classes, **kwargs)
    elif name == "eca1d":
        return ECA1DNet(num_classes=num_classes, **kwargs)
    elif name == "transformer1d":
        return Transformer1D(num_classes=num_classes, **kwargs)
    elif name == "convnext1d":
        return ConvNeXt1D(num_classes=num_classes, **kwargs)
    else:
        raise ValueError(f"Unknown baseline: {name}. "
                         f"Choose from cnn1d, wdcnn, mscnn, dsconv, eca1d, transformer1d, convnext1d")
