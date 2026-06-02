"""
Reusable neural network building blocks for LMTFNet and baselines.

Includes:
  - DepthwiseSeparableConv1d: depthwise + pointwise convolution
  - MultiScaleDSConv: parallel multi-scale DSConv branches
  - LightweightFreqBranch: FFT-based frequency-domain CNN branch
  - GatedFusion: gated concatenation fusion module
  - SEBlock1d: Squeeze-and-Excitation channel attention (for baselines)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DepthwiseSeparableConv1d(nn.Module):
    """
    1-D Depthwise Separable Convolution.
    Depthwise conv (groups=in_channels) followed by pointwise conv (1x1).
    Reduces parameters by ~kernel_size / 2 compared to standard conv.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class MultiScaleDSConv(nn.Module):
    """
    Multi-scale time-domain feature extractor using parallel DSConv branches
    with kernel sizes {k1, k2, k3}.

    Input:  (B, 1, L)
    Output: (B, out_channels, L_out)

    Each branch produces `branch_channels` channels; outputs are concatenated
    then mixed with a 1x1 conv to produce `out_channels` channels.
    """

    def __init__(self, in_channels: int = 1, branch_channels: int = 16,
                 out_channels: int = 32, kernel_sizes: tuple = (7, 15, 31)):
        super().__init__()
        self.kernel_sizes = kernel_sizes

        self.branches = nn.ModuleList([
            nn.Sequential(
                DepthwiseSeparableConv1d(
                    in_channels, branch_channels, k,
                    stride=1, padding=k // 2
                ),
                nn.MaxPool1d(kernel_size=2, stride=2),
            )
            for k in kernel_sizes
        ])

        concat_channels = branch_channels * len(kernel_sizes)
        self.mix = nn.Sequential(
            nn.Conv1d(concat_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch_outs = [branch(x) for branch in self.branches]
        out = torch.cat(branch_outs, dim=1)
        return self.mix(out)


class LightweightFreqBranch(nn.Module):
    """
    Lightweight frequency-domain branch.
    Accepts raw 1-D signal, computes FFT magnitude internally (non-differentiable
    w.r.t. FFT; treated as a fixed feature extractor), then applies 3-layer CNN.

    Input:  (B, 1, L)
    Output: (B, out_channels, L_freq_out)
    """

    def __init__(self, signal_length: int = 1024, out_channels: int = 16,
                 hidden_channels: int = 16):
        super().__init__()
        fft_len = signal_length // 2  # positive frequencies only

        self.cnn = nn.Sequential(
            nn.Conv1d(1, hidden_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, 2),
            nn.Conv1d(hidden_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, L) raw signal tensor
        """
        B, C, L = x.shape
        # Compute FFT magnitude (no gradient through FFT)
        x_np = x.squeeze(1)  # (B, L)
        with torch.no_grad():
            freq = torch.fft.rfft(x_np, n=L, norm="ortho")
            mag = freq.abs()[:, :L // 2]  # (B, L//2)
        # Log-scale for better dynamic range
        mag = torch.log1p(mag).unsqueeze(1)  # (B, 1, L//2)
        return self.cnn(mag)


class GatedFusion(nn.Module):
    """
    Gated fusion module: concatenates time and frequency features,
    applies a sigmoid gate on the frequency stream, then mixes with 1x1 conv.

    Both branches must have the same spatial dimension (after global pooling
    they become vectors, so spatial dim is 1 at fusion stage).
    """

    def __init__(self, time_channels: int, freq_channels: int,
                 out_channels: int):
        super().__init__()
        in_ch = time_channels + freq_channels
        self.gate = nn.Sequential(
            nn.Conv1d(freq_channels, freq_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.mix = nn.Sequential(
            nn.Conv1d(in_ch, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, t_feat: torch.Tensor, f_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t_feat: (B, C_t, L) time branch features
            f_feat: (B, C_f, L) frequency branch features (same spatial L)
        """
        gated_f = self.gate(f_feat) * f_feat
        fused = torch.cat([t_feat, gated_f], dim=1)
        return self.mix(fused)


class SEBlock1d(nn.Module):
    """Squeeze-and-Excitation channel attention for 1-D feature maps."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.se(x).unsqueeze(-1)  # (B, C, 1)
        return x * scale
