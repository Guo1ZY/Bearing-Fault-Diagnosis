"""
CWRU Bearing Dataset loader.

Supports:
  - Downloading raw .mat files from the CWRU bearing data center
  - Non-overlapping, leakage-free within-condition splitting
  - Cross-condition train/test splitting
  - Condition-balanced mini-batch sampling for MMD stability

Usage (standalone):
  python cwru_dataset.py --download --data_dir ../../data/raw/cwru
  python cwru_dataset.py --preprocess --config ../../configs/cwru.yaml
"""

import os
import argparse
import numpy as np
import scipy.io
import yaml
from pathlib import Path
from torch.utils.data import Dataset, Sampler
import torch
from typing import List, Tuple, Optional, Dict
from collections import defaultdict

try:
    from .preprocessing import normalize_signal, slice_signal, leakage_free_split
except ImportError:
    from preprocessing import normalize_signal, slice_signal, leakage_free_split

# ---------------------------------------------------------------------------
# CWRU file catalogue
# Format: (filename, label, condition)
# label:     0=Normal, 1=InnerRace, 2=Ball, 3=OuterRace
# condition: 0=0hp,    1=1hp,       2=2hp,  3=3hp
# ---------------------------------------------------------------------------
CWRU_FILE_CATALOGUE = [
    ("97.mat",  0, 0), ("98.mat",  0, 1), ("99.mat",  0, 2), ("100.mat", 0, 3),
    ("105.mat", 1, 0), ("106.mat", 1, 1), ("107.mat", 1, 2), ("108.mat", 1, 3),
    ("118.mat", 2, 0), ("119.mat", 2, 1), ("120.mat", 2, 2), ("121.mat", 2, 3),
    ("130.mat", 3, 0), ("131.mat", 3, 1), ("132.mat", 3, 2), ("133.mat", 3, 3),
]

CWRU_LABEL_NAMES = {0: "Normal", 1: "InnerRace", 2: "Ball", 3: "OuterRace"}

# ---------------------------------------------------------------------------
# CWRU fault severity catalogues (12kHz Drive End data)
# Severity levels: 0.007", 0.014", 0.021" fault diameters
# label:     0=Normal, 1=InnerRace, 2=Ball, 3=OuterRace
# condition: 0=0hp,    1=1hp,       2=2hp,  3=3hp
# ---------------------------------------------------------------------------

# Normal bearings (shared across all severities — no fault)
CWRU_NORMAL_FILES = [
    ("97.mat",  0, 0), ("98.mat",  0, 1), ("99.mat",  0, 2), ("100.mat", 0, 3),
]

# 0.007 inch fault diameter (original catalogue)
CWRU_007_INCH_FAULT = [
    ("105.mat", 1, 0), ("106.mat", 1, 1), ("107.mat", 1, 2), ("108.mat", 1, 3),
    ("118.mat", 2, 0), ("119.mat", 2, 1), ("120.mat", 2, 2), ("121.mat", 2, 3),
    ("130.mat", 3, 0), ("131.mat", 3, 1), ("132.mat", 3, 2), ("133.mat", 3, 3),
]

# 0.014 inch fault diameter
CWRU_014_INCH_FAULT = [
    ("174.mat", 1, 0), ("175.mat", 1, 1), ("176.mat", 1, 2), ("177.mat", 1, 3),
    ("185.mat", 2, 0), ("186.mat", 2, 1), ("187.mat", 2, 2), ("188.mat", 2, 3),
    ("197.mat", 3, 0), ("198.mat", 3, 1), ("199.mat", 3, 2), ("200.mat", 3, 3),
]

# 0.021 inch fault diameter
CWRU_021_INCH_FAULT = [
    ("214.mat", 1, 0), ("215.mat", 1, 1), ("216.mat", 1, 2), ("217.mat", 1, 3),
    ("225.mat", 2, 0), ("226.mat", 2, 1), ("227.mat", 2, 2), ("228.mat", 2, 3),
    ("237.mat", 3, 0), ("238.mat", 3, 1), ("239.mat", 3, 2), ("240.mat", 3, 3),
]

# All-in-one catalogue for a specific severity
def _build_severity_catalogue(severity: str) -> list:
    """Build (filename, label, condition) catalogue for a given severity level."""
    if severity == "0.007":
        fault_files = CWRU_007_INCH_FAULT
    elif severity == "0.014":
        fault_files = CWRU_014_INCH_FAULT
    elif severity == "0.021":
        fault_files = CWRU_021_INCH_FAULT
    else:
        raise ValueError(f"Unknown severity: {severity}. Choose 0.007, 0.014, 0.021")
    return CWRU_NORMAL_FILES + fault_files

# Default catalogue (0.007 inch, for backward compatibility)
CWRU_FILE_CATALOGUE = _build_severity_catalogue("0.007")

# Official CWRU download URL pattern
CWRU_BASE_URL = "https://engineering.case.edu/sites/default/files/"


def download_cwru(data_dir: str):
    """Download CWRU .mat files to data_dir."""
    import urllib.request
    os.makedirs(data_dir, exist_ok=True)
    for fname, _, _ in CWRU_FILE_CATALOGUE:
        dest = os.path.join(data_dir, fname)
        if os.path.exists(dest):
            print(f"  [skip] {fname} already exists")
            continue
        url = CWRU_BASE_URL + fname
        print(f"  Downloading {url} ...")
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"  [ok] {fname}")
        except Exception as e:
            print(f"  [FAIL] {fname}: {e}")
            print(f"         Please download manually from {url}")


def _extract_de_signal(mat_data: dict, preferred_id: Optional[str] = None) -> np.ndarray:
    """
    Extract the Drive End (DE) accelerometer channel from a loaded .mat dict.
    Handles variable naming differences across CWRU files.
    """
    if preferred_id is not None:
        preferred_keys = [f"X{preferred_id}_DE_time"]
        if preferred_id.isdigit():
            preferred_keys.append(f"X{int(preferred_id):03d}_DE_time")
        for preferred_key in preferred_keys:
            if preferred_key in mat_data:
                return mat_data[preferred_key].flatten().astype(np.float64)

    for key in mat_data:
        if "DE_time" in key and not key.startswith("__"):
            signal = mat_data[key].flatten().astype(np.float64)
            return signal
    raise KeyError(f"Cannot find DE_time channel. Keys: {list(mat_data.keys())}")


def load_cwru_raw(data_dir: str, window_size: int = 1024, stride: int = 1024,
                  normalize: bool = True, severity: str = "0.007") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load all CWRU .mat files, slice into windows, return arrays.

    Args:
        data_dir:    path to CWRU .mat files
        window_size: samples per window
        stride:      stride between windows
        normalize:   z-score normalize each raw recording before windowing
        severity:    fault diameter: "0.007", "0.014", or "0.021"

    Returns:
        signals:    (N, window_size) float32 array
        labels:     (N,) int64 array  [0–3]
        conditions: (N,) int64 array  [0–3]
    """
    catalogue = _build_severity_catalogue(severity)
    all_signals, all_labels, all_conditions = [], [], []

    for fname, label, condition in catalogue:
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            print(f"  [WARNING] {fpath} not found, skipping.")
            continue

        mat = scipy.io.loadmat(fpath)
        raw = _extract_de_signal(mat, preferred_id=Path(fname).stem)

        if normalize:
            raw = normalize_signal(raw)

        windows = slice_signal(raw, window_size, stride)
        n = len(windows)

        all_signals.append(windows)
        all_labels.append(np.full(n, label, dtype=np.int64))
        all_conditions.append(np.full(n, condition, dtype=np.int64))

    if not all_signals:
        raise FileNotFoundError(
            f"No CWRU .mat files found in '{data_dir}'.\n"
            "Download data with:  python src/datasets/cwru_dataset.py --download --data_dir data/raw/cwru\n"
            "Or place .mat files manually (97.mat, 98.mat, ..., 133.mat) in that directory."
        )

    signals = np.concatenate(all_signals, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    conditions = np.concatenate(all_conditions, axis=0)

    return signals, labels, conditions


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class CWRUDataset(Dataset):
    """
    CWRU bearing fault dataset.

    Each item: (signal, label, condition)
      signal:    (1, window_size) float32 tensor
      label:     int64 scalar tensor
      condition: int64 scalar tensor
    """

    def __init__(self, signals: np.ndarray, labels: np.ndarray,
                 conditions: np.ndarray,
                 noise_snr: Optional[float] = None,
                 noise_snr_range: Optional[tuple] = None):
        """
        Args:
            signals:         (N, window_size) float32 array
            labels:          (N,) int64 array
            conditions:      (N,) int64 array
            noise_snr:       fixed SNR (dB) for evaluation noise injection
            noise_snr_range: (min_snr, max_snr) for random noise augmentation
                             during training; sampled uniformly each call
        """
        self.signals = torch.from_numpy(signals).float().unsqueeze(1)  # (N,1,L)
        self.labels = torch.from_numpy(labels).long()
        self.conditions = torch.from_numpy(conditions).long()
        self.noise_snr = noise_snr
        self.noise_snr_range = noise_snr_range

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.signals[idx].clone()  # (1, L)

        # Fixed-SNR evaluation noise
        if self.noise_snr is not None:
            noise_power = (x ** 2).mean() / (10 ** (self.noise_snr / 10.0))
            x = x + torch.randn_like(x) * noise_power.sqrt()

        # Random-SNR training augmentation
        elif self.noise_snr_range is not None:
            import random
            snr = random.uniform(self.noise_snr_range[0], self.noise_snr_range[1])
            noise_power = (x ** 2).mean() / (10 ** (snr / 10.0))
            x = x + torch.randn_like(x) * noise_power.sqrt()

        return x, self.labels[idx], self.conditions[idx]


# ---------------------------------------------------------------------------
# Dataset builders
# ---------------------------------------------------------------------------

def build_same_condition_datasets(cfg: dict) -> Tuple[CWRUDataset, CWRUDataset, CWRUDataset]:
    """
    Build train/val/test datasets using leakage-free within-condition splitting.
    All conditions are pooled; windows are split sequentially per (label, condition) group.
    """
    data_cfg = cfg["data"]
    severity = data_cfg.get("severity", "0.007")
    signals, labels, conditions = load_cwru_raw(
        data_cfg["raw_dir"],
        window_size=data_cfg["window_size"],
        stride=data_cfg["stride"],
        normalize=data_cfg["normalize"],
        severity=severity,
    )

    train_sig, val_sig, test_sig = [], [], []
    train_lbl, val_lbl, test_lbl = [], [], []
    train_cnd, val_cnd, test_cnd = [], [], []

    # Split per (label, condition) group to ensure balanced leakage-free splits
    for lbl in range(data_cfg["num_classes"]):
        for cnd in data_cfg["all_conditions"]:
            mask = (labels == lbl) & (conditions == cnd)
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            # Windows are already in sequential order from load_cwru_raw
            tr_idx, vl_idx, te_idx = leakage_free_split(
                len(idx),
                train_ratio=data_cfg["train_ratio"],
                val_ratio=data_cfg["val_ratio"],
                guard_gap=data_cfg["guard_gap"],
            )
            train_sig.append(signals[idx[tr_idx]])
            val_sig.append(signals[idx[vl_idx]])
            test_sig.append(signals[idx[te_idx]])
            train_lbl.append(labels[idx[tr_idx]])
            val_lbl.append(labels[idx[vl_idx]])
            test_lbl.append(labels[idx[te_idx]])
            train_cnd.append(conditions[idx[tr_idx]])
            val_cnd.append(conditions[idx[vl_idx]])
            test_cnd.append(conditions[idx[te_idx]])

    def _concat(lst_sig, lst_lbl, lst_cnd):
        return (np.concatenate(lst_sig, 0),
                np.concatenate(lst_lbl, 0),
                np.concatenate(lst_cnd, 0))

    train_cfg = cfg.get("training", {})
    noise_range = None
    if train_cfg.get("train_noise_augment", False):
        noise_range = (train_cfg.get("train_noise_snr_min", 0),
                       train_cfg.get("train_noise_snr_max", 20))

    tr = CWRUDataset(*_concat(train_sig, train_lbl, train_cnd), noise_snr_range=noise_range)
    vl = CWRUDataset(*_concat(val_sig, val_lbl, val_cnd))
    te = CWRUDataset(*_concat(test_sig, test_lbl, test_cnd))
    return tr, vl, te


def build_cross_condition_datasets(cfg: dict, exp_name: str,
                                    noise_snr: Optional[float] = None
                                    ) -> Tuple[CWRUDataset, CWRUDataset, CWRUDataset]:
    """
    Build train/val/test datasets for a cross-condition experiment.

    Train: all windows from train_conditions (with leakage-free val split within train)
    Test:  all windows from test_conditions
    Val:   held-out portion of train_conditions

    Args:
        cfg:       full config dict
        exp_name:  key in cfg['experiments']
        noise_snr: if not None, add AWGN to test set at this SNR

    Returns:
        train_dataset, val_dataset, test_dataset
    """
    data_cfg = cfg["data"]
    exp_cfg = cfg["experiments"][exp_name]
    severity = data_cfg.get("severity", "0.007")

    train_conditions = exp_cfg["train_conditions"]
    test_conditions = exp_cfg["test_conditions"]

    signals, labels, conditions = load_cwru_raw(
        data_cfg["raw_dir"],
        window_size=data_cfg["window_size"],
        stride=data_cfg["stride"],
        normalize=data_cfg["normalize"],
        severity=severity,
    )

    # ---- Test set: all windows from test conditions ----
    test_mask = np.isin(conditions, test_conditions)
    test_ds = CWRUDataset(signals[test_mask], labels[test_mask],
                           conditions[test_mask], noise_snr=noise_snr)

    # ---- Train/Val: split within each (label, train_condition) group ----
    tr_sig, val_sig = [], []
    tr_lbl, val_lbl = [], []
    tr_cnd, val_cnd = [], []

    for lbl in range(data_cfg["num_classes"]):
        for cnd in train_conditions:
            mask = (labels == lbl) & (conditions == cnd)
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            n = len(idx)
            # For cross-condition: use 90% train, 10% val (no test from train set)
            n_train = int(n * 0.90)
            guard = data_cfg["guard_gap"]
            tr_idx = np.arange(0, n_train)
            vl_idx = np.arange(n_train + guard, n)

            tr_sig.append(signals[idx[tr_idx]])
            val_sig.append(signals[idx[vl_idx]])
            tr_lbl.append(labels[idx[tr_idx]])
            val_lbl.append(labels[idx[vl_idx]])
            tr_cnd.append(conditions[idx[tr_idx]])
            val_cnd.append(conditions[idx[vl_idx]])

    def _cat(s, l, c):
        return np.concatenate(s, 0), np.concatenate(l, 0), np.concatenate(c, 0)

    train_cfg = cfg.get("training", {})
    noise_range = None
    if train_cfg.get("train_noise_augment", False):
        noise_range = (train_cfg.get("train_noise_snr_min", 0),
                       train_cfg.get("train_noise_snr_max", 20))

    train_ds = CWRUDataset(*_cat(tr_sig, tr_lbl, tr_cnd), noise_snr_range=noise_range)
    val_ds = CWRUDataset(*_cat(val_sig, val_lbl, val_cnd))

    return train_ds, val_ds, test_ds


# ---------------------------------------------------------------------------
# Condition-balanced sampler (required for stable MMD estimation)
# ---------------------------------------------------------------------------

class ConditionBalancedSampler(Sampler):
    """
    Mini-batch sampler that ensures each batch contains samples from
    at least `min_conditions` different conditions per class.

    Strategy: shuffle indices grouped by (label, condition), then interleave
    them so each batch draws roughly equal samples from each group.
    """

    def __init__(self, dataset: CWRUDataset, batch_size: int,
                 min_conditions: int = 2):
        self.batch_size = batch_size
        self.min_conditions = min_conditions

        labels = dataset.labels.numpy()
        conditions = dataset.conditions.numpy()

        # Build index groups: group[(label, condition)] = list of indices
        self.groups: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for i, (l, c) in enumerate(zip(labels, conditions)):
            self.groups[(int(l), int(c))].append(i)

        self.group_keys = list(self.groups.keys())
        self.n_groups = len(self.group_keys)
        self.total = sum(len(v) for v in self.groups.values())

    def __iter__(self):
        # Shuffle within each group
        shuffled = {}
        for k, v in self.groups.items():
            arr = np.array(v)
            np.random.shuffle(arr)
            shuffled[k] = arr.tolist()

        # Round-robin interleave: pick one index per group per round
        pointers = {k: 0 for k in self.group_keys}
        indices = []
        exhausted = set()

        while len(exhausted) < self.n_groups:
            for k in self.group_keys:
                if k in exhausted:
                    continue
                p = pointers[k]
                if p >= len(shuffled[k]):
                    exhausted.add(k)
                    continue
                indices.append(shuffled[k][p])
                pointers[k] += 1

        return iter(indices)

    def __len__(self):
        return self.total


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--preprocess", action="store_true")
    parser.add_argument("--data_dir", type=str, default="data/raw/cwru")
    parser.add_argument("--config", type=str, default="configs/cwru.yaml")
    args = parser.parse_args()

    if args.download:
        print(f"Downloading CWRU data to {args.data_dir} ...")
        download_cwru(args.data_dir)

    if args.preprocess:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        print("Loading and slicing CWRU data ...")
        signals, labels, conditions = load_cwru_raw(
            cfg["data"]["raw_dir"],
            window_size=cfg["data"]["window_size"],
            stride=cfg["data"]["stride"],
        )
        print(f"  Total windows: {len(signals)}")
        for lbl, name in CWRU_LABEL_NAMES.items():
            n = (labels == lbl).sum()
            print(f"  {name}: {n} windows")
        print("Done.")
