"""
Utility functions: seed fixing, metric computation, model complexity,
checkpoint saving/loading, config loading, and logging.
"""

import os
import random
import time
import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42):
    """Fix random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    num_classes: int) -> Dict:
    """
    Compute accuracy, macro-precision, macro-recall, macro-F1, and
    per-class confusion matrix.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------------------
# Model complexity
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure_flops_and_time(model: nn.Module, input_shape: Tuple,
                            device: torch.device, n_repeats: int = 100) -> Dict:
    """
    Measure FLOPs (using thop) and average inference time (CPU).

    Args:
        model:       PyTorch model
        input_shape: (B, C, L) e.g. (1, 1, 1024)
        device:      target device
        n_repeats:   number of inference runs for timing

    Returns:
        dict with 'flops', 'params', 'inference_ms'
    """
    try:
        from thop import profile
        dummy = torch.randn(*input_shape).to(device)
        flops, params = profile(model.to(device), inputs=(dummy,), verbose=False)
    except ImportError:
        flops, params = -1, -1

    # Inference time on CPU
    model_cpu = model.cpu().eval()
    dummy_cpu = torch.randn(*input_shape)
    # Warm-up
    with torch.no_grad():
        for _ in range(10):
            model_cpu(dummy_cpu)
    # Measure
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_repeats):
            model_cpu(dummy_cpu)
    elapsed_ms = (time.perf_counter() - start) / n_repeats * 1000

    return {
        "flops": int(flops),
        "params": int(params) if params != -1 else count_parameters(model),
        "inference_ms": round(elapsed_ms, 3),
    }


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def save_checkpoint(model: nn.Module, optimizer, epoch: int,
                    metrics: dict, path: str):
    """Save model checkpoint with metadata."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metrics": metrics,
    }, path)


def load_checkpoint(model: nn.Module, path: str,
                    optimizer=None, device: torch.device = None):
    """Load checkpoint; returns epoch and metrics dict."""
    ckpt = torch.load(path, map_location=device or "cpu")
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt.get("epoch", 0), ckpt.get("metrics", {})


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

def setup_logger(log_path: str, name: str = "train") -> logging.Logger:
    """Configure file + console logger."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(log_path)
        fh.setLevel(logging.INFO)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                datefmt="%Y-%m-%d %H:%M:%S")
        fh.setFormatter(fmt)
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger


def save_results(results: dict, path: str):
    """Save results dict to a JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {path}")


# ---------------------------------------------------------------------------
# AverageMeter for tracking running metrics
# ---------------------------------------------------------------------------

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count > 0 else 0.0
