"""
LMTFNet: Lightweight Multi-Scale Time-Frequency Fusion Network.

Architecture:
  Time Branch:  MultiScaleDSConv (kernels 7/15/31, depthwise separable)
  Freq Branch:  LightweightFreqBranch (FFT magnitude + 3-layer CNN)
  Fusion:       GatedFusion (concat + sigmoid gate + 1x1 conv)
  Classifier:   GlobalAvgPool -> Dropout -> FC

Ablation variants (controlled by constructor flags):
  - no_freq_branch:   disables frequency branch (time-only)
  - single_scale:     uses single kernel size in time branch (no multi-scale)
  - use_std_conv:     replaces DSConv with standard convolution in time branch

forward() returns (logits, features) for compatibility with CombinedLoss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .modules import (
        MultiScaleDSConv,
        LightweightFreqBranch,
        GatedFusion,
        DepthwiseSeparableConv1d,
    )
except ImportError:
    from modules import (
        MultiScaleDSConv,
        LightweightFreqBranch,
        GatedFusion,
        DepthwiseSeparableConv1d,
    )


class LMTFNet(nn.Module):
    """
    Lightweight Multi-Scale Time-Frequency Fusion Network.

    Args:
        num_classes:     number of fault categories
        input_length:    signal window length (default 1024)
        time_channels:   output channels of the time branch
        time_kernels:    kernel sizes for the multi-scale time branch
        freq_channels:   output channels of the frequency branch
        fusion_channels: channels after fusion mixing
        dropout:         dropout rate before classifier
        no_freq_branch:  ablation — disable frequency branch
        single_scale:    ablation — use only a single (middle) kernel
        use_std_conv:    ablation — use standard conv instead of DSConv
    """

    def __init__(
        self,
        num_classes: int = 4,
        input_length: int = 1024,
        time_channels: int = 32,
        time_kernels: tuple = (7, 15, 31),
        freq_channels: int = 16,
        fusion_channels: int = 64,
        dropout: float = 0.3,
        no_freq_branch: bool = False,
        single_scale: bool = False,
        use_std_conv: bool = False,
    ):
        super().__init__()
        self.no_freq_branch = no_freq_branch
        self.use_std_conv = use_std_conv

        # ---- Time Branch ----
        effective_kernels = (time_kernels[len(time_kernels) // 2],) if single_scale else time_kernels
        branch_ch = time_channels // len(effective_kernels)
        branch_ch = max(branch_ch, 8)  # floor at 8

        if use_std_conv:
            # Standard conv branches (ablation: replaces DSConv)
            self.time_branch = _StdMultiScaleBranch(
                in_channels=1,
                branch_channels=branch_ch,
                out_channels=time_channels,
                kernel_sizes=effective_kernels,
            )
        else:
            self.time_branch = MultiScaleDSConv(
                in_channels=1,
                branch_channels=branch_ch,
                out_channels=time_channels,
                kernel_sizes=effective_kernels,
            )

        # Additional downsampling after time branch to reduce sequence length
        self.time_downsample = nn.Sequential(
            DepthwiseSeparableConv1d(time_channels, time_channels, 3, padding=1),
            nn.MaxPool1d(2, 2),
        )

        # ---- Frequency Branch ----
        if not no_freq_branch:
            self.freq_branch = LightweightFreqBranch(
                signal_length=input_length,
                out_channels=freq_channels,
                hidden_channels=freq_channels,
            )
            # Adapt freq spatial dimension to match time branch via GAP
            self.freq_gap = nn.AdaptiveAvgPool1d(None)  # kept as-is; fused after GAP

            # ---- Fusion ----
            self.fusion = GatedFusion(
                time_channels=time_channels,
                freq_channels=freq_channels,
                out_channels=fusion_channels,
            )
            self.feat_dim = fusion_channels
        else:
            # No fusion; classifier directly on time features
            self.freq_branch = None
            self.fusion = None
            self.feat_dim = time_channels

        # ---- Classifier ----
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feat_dim, num_classes),
        )

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, 1, L) raw vibration signal

        Returns:
            logits:   (B, num_classes)
            features: (B, feat_dim) embedding before classifier
        """
        # ---- Time Branch ----
        t = self.time_branch(x)        # (B, time_channels, L/2)
        t = self.time_downsample(t)    # (B, time_channels, L/4)

        if not self.no_freq_branch:
            # ---- Frequency Branch ----
            f = self.freq_branch(x)    # (B, freq_channels, L_f)

            # Align spatial dimensions via AdaptiveAvgPool to match time branch
            t_len = t.size(-1)
            f = F.adaptive_avg_pool1d(f, t_len)  # (B, freq_channels, L/4)

            # ---- Fusion ----
            fused = self.fusion(t, f)  # (B, fusion_channels, L/4)
            feat = self.gap(fused).squeeze(-1)  # (B, fusion_channels)
        else:
            feat = self.gap(t).squeeze(-1)       # (B, time_channels)

        logits = self.classifier(feat)
        return logits, feat


# ---------------------------------------------------------------------------
# Helper: standard convolution multi-scale (for ablation use_std_conv=True)
# ---------------------------------------------------------------------------

class _StdMultiScaleBranch(nn.Module):
    def __init__(self, in_channels, branch_channels, out_channels, kernel_sizes):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, branch_channels, k, padding=k // 2, bias=False),
                nn.BatchNorm1d(branch_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2, 2),
            )
            for k in kernel_sizes
        ])
        self.mix = nn.Sequential(
            nn.Conv1d(branch_channels * len(kernel_sizes), out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.mix(torch.cat([b(x) for b in self.branches], dim=1))


# ---------------------------------------------------------------------------
# Ablation variant builder
# ---------------------------------------------------------------------------

def build_lmtfnet(variant: str = "full", num_classes: int = 4,
                  input_length: int = 1024, **kwargs) -> LMTFNet:
    """
    Build LMTFNet ablation variants.

    Variants (matching ablation table in paper):
      'A1' — single-scale standard conv, no freq branch
      'A2' — multi-scale standard conv, no freq branch
      'A3' — multi-scale DSConv, no freq branch
      'A4' / 'full' — multi-scale DSConv + freq branch (full LMTFNet)
    """
    variant = variant.upper()
    if variant == "A1":
        return LMTFNet(num_classes=num_classes, input_length=input_length,
                       single_scale=True, use_std_conv=True,
                       no_freq_branch=True, **kwargs)
    elif variant == "A2":
        return LMTFNet(num_classes=num_classes, input_length=input_length,
                       single_scale=False, use_std_conv=True,
                       no_freq_branch=True, **kwargs)
    elif variant == "A3":
        return LMTFNet(num_classes=num_classes, input_length=input_length,
                       single_scale=False, use_std_conv=False,
                       no_freq_branch=True, **kwargs)
    elif variant in ("A4", "A5", "FULL"):
        return LMTFNet(num_classes=num_classes, input_length=input_length,
                       single_scale=False, use_std_conv=False,
                       no_freq_branch=False, **kwargs)
    else:
        raise ValueError(f"Unknown variant: {variant}. Choose A1/A2/A3/A4/full")
