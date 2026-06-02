"""
MFPT Bearing Dataset loader.

Supports:
  - Same-condition classification (leakage-free split)
  - Cross-load experiments using explicit load labels from filenames
  - Noise injection for robustness evaluation

Data source: https://www.mfpt.org/fault-data-sets/
After extraction the folder structure should be:
  data/raw/mfpt/
    1 - Three Baseline Conditions/
      baseline_1.mat  baseline_2.mat  baseline_3.mat      (all 270 lbs)
    2 - Three Outer Race Fault Conditions/
      OuterRaceFault_1.mat  OuterRaceFault_2.mat  OuterRaceFault_3.mat  (270 lbs)
    3 - Seven More Outer Race Fault Conditions/
      OuterRaceFault_vload_1.mat  ...  vload_7.mat    (25-300 lbs)
    4 - Seven Inner Race Fault Conditions/
      InnerRaceFault_vload_1.mat  ...  vload_7.mat     (0-300 lbs)

Load mapping (lbs per file):
  Outer race: vload_1=25, vload_2=50, vload_3=100, vload_4=150,
              vload_5=200, vload_6=250, vload_7=300
  Inner race: vload_1=0,  vload_2=50, vload_3=100, vload_4=150,
              vload_5=200, vload_6=250, vload_7=300

Usage (standalone):
  python mfpt_dataset.py --download --data_dir ../../data/raw/mfpt
  python mfpt_dataset.py --preprocess --config ../../configs/mfpt.yaml
"""

import os
import re
import argparse
import numpy as np
import scipy.io
import yaml
from pathlib import Path
from torch.utils.data import Dataset
import torch
from typing import Tuple, Optional, Dict, List

try:
    from .preprocessing import normalize_signal, slice_signal, leakage_free_split
except ImportError:
    from preprocessing import normalize_signal, slice_signal, leakage_free_split

MFPT_LABEL_NAMES = {0: "Normal", 1: "InnerRace", 2: "OuterRace"}

# MFPT download mirror (official site does not support direct programmatic download)
MFPT_DOWNLOAD_URL = "https://www.mfpt.org/fault-data-sets/"

# Load-to-condition mapping for cross-load experiments
# Condition 0: low load   (0-100 lbs)
# Condition 1: high load  (150-300 lbs)
def _get_condition_from_load(load_lbs: int) -> int:
    if load_lbs <= 100:
        return 0
    else:
        return 1


def _find_signal_key(mat_data: dict) -> np.ndarray:
    """
    Extract the bearing vibration signal from an MFPT .mat file.
    MFPT files contain a struct with field 'bearing' -> subfield 'gs' (vibration).
    """
    for key in mat_data:
        if key.startswith("__"):
            continue
        val = mat_data[key]
        if hasattr(val, "dtype") and val.dtype.names:
            if "gs" in val.dtype.names:
                return val["gs"].flatten().astype(np.float64)
            if "bearing" in val.dtype.names:
                bearing = val["bearing"].flat[0]
                if hasattr(bearing, "dtype") and "gs" in bearing.dtype.names:
                    return bearing["gs"].flatten().astype(np.float64)
    raise KeyError(f"Cannot find vibration signal. Keys: {list(mat_data.keys())}")


def _parse_load_from_filename(fname: str) -> Optional[int]:
    """Parse load (lbs) from MFPT filename conventions.

    Returns None for baseline files (unknown explicit load, treated as 270 lbs).
    OuterRaceFault_vload_1 -> 25, etc.
    InnerRaceFault_vload_7 -> 300
    """
    # vload pattern: OuterRaceFault_vload_1.mat or InnerRaceFault_vload_7.mat
    m = re.search(r'vload_(\d+)', fname)
    if m:
        idx = int(m.group(1))
        # Check if this is InnerRace or OuterRace to apply correct mapping
        if 'Inner' in fname:
            load_map = {1: 0, 2: 50, 3: 100, 4: 150, 5: 200, 6: 250, 7: 300}
        else:
            load_map = {1: 25, 2: 50, 3: 100, 4: 150, 5: 200, 6: 250, 7: 300}
        return load_map.get(idx, None)

    # Standard fault files (non-vload) are at 270 lbs
    if 'OuterRaceFault' in fname and 'vload' not in fname:
        return 270
    if 'baseline' in fname.lower():
        return 270

    return None


def load_mfpt_folder(folder: str, label: int, window_size: int,
                      stride: int, normalize: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load all .mat files in a folder and return (windows, labels, conditions)."""
    all_windows, all_labels, all_conditions = [], [], []

    mat_files = sorted(Path(folder).glob("*.mat"))
    if not mat_files:
        print(f"  [WARNING] No .mat files in {folder}")
        return (np.empty((0, window_size), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.int64))

    for fpath in mat_files:
        try:
            mat = scipy.io.loadmat(str(fpath))
            signal = _find_signal_key(mat)
        except Exception as e:
            print(f"  [WARNING] Failed to load {fpath}: {e}")
            continue

        if normalize:
            signal = normalize_signal(signal)

        windows = slice_signal(signal, window_size, stride)

        # Determine load condition from filename
        load_lbs = _parse_load_from_filename(fpath.name)
        if load_lbs is None:
            load_lbs = 270  # default for baseline
        condition = _get_condition_from_load(load_lbs)

        all_windows.append(windows)
        all_labels.append(np.full(len(windows), label, dtype=np.int64))
        all_conditions.append(np.full(len(windows), condition, dtype=np.int64))

    if not all_windows:
        return (np.empty((0, window_size), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.int64))

    return np.concatenate(all_windows, 0), np.concatenate(all_labels, 0), np.concatenate(all_conditions, 0)


def load_mfpt_raw(cfg: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load all MFPT data. Returns (signals, labels, conditions).
    Condition: 0 = low load (<=100 lbs), 1 = high load (>100 lbs).
    """
    data_cfg = cfg["data"]
    base = data_cfg["raw_dir"]
    wsize = data_cfg["window_size"]
    stride = data_cfg["stride"]
    norm = data_cfg["normalize"]
    subfolders = data_cfg["subfolders"]

    all_sig, all_lbl, all_cnd = [], [], []

    # Normal (label=0)
    folder = os.path.join(base, subfolders["normal"])
    s, l, c = load_mfpt_folder(folder, label=0, window_size=wsize, stride=stride, normalize=norm)
    all_sig.append(s); all_lbl.append(l); all_cnd.append(c)

    # Outer race (label=2): combine two outer-race folders
    for key in ["outer_race_3", "outer_race_7"]:
        folder = os.path.join(base, subfolders[key])
        s, l, c = load_mfpt_folder(folder, label=2, window_size=wsize, stride=stride, normalize=norm)
        all_sig.append(s); all_lbl.append(l); all_cnd.append(c)

    # Inner race (label=1)
    folder = os.path.join(base, subfolders["inner_race"])
    s, l, c = load_mfpt_folder(folder, label=1, window_size=wsize, stride=stride, normalize=norm)
    all_sig.append(s); all_lbl.append(l); all_cnd.append(c)

    signals = np.concatenate(all_sig, 0)
    labels = np.concatenate(all_lbl, 0)
    conditions = np.concatenate(all_cnd, 0)
    return signals, labels, conditions


class MFPTDataset(Dataset):
    """
    MFPT bearing dataset. Each item: (signal, label, condition).
    Condition: 0 = low load, 1 = high load.
    """

    def __init__(self, signals: np.ndarray, labels: np.ndarray,
                 conditions: np.ndarray,
                 noise_snr: Optional[float] = None,
                 noise_snr_range: Optional[tuple] = None):
        self.signals = torch.from_numpy(signals).float().unsqueeze(1)
        self.labels = torch.from_numpy(labels).long()
        self.conditions = torch.from_numpy(conditions).long()
        self.noise_snr = noise_snr
        self.noise_snr_range = noise_snr_range

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.signals[idx].clone()
        if self.noise_snr is not None:
            noise_power = (x ** 2).mean() / (10 ** (self.noise_snr / 10.0))
            x = x + torch.randn_like(x) * noise_power.sqrt()
        elif self.noise_snr_range is not None:
            import random
            snr = random.uniform(self.noise_snr_range[0], self.noise_snr_range[1])
            noise_power = (x ** 2).mean() / (10 ** (snr / 10.0))
            x = x + torch.randn_like(x) * noise_power.sqrt()
        return x, self.labels[idx], self.conditions[idx]


def build_mfpt_datasets(cfg: dict) -> Tuple[MFPTDataset, MFPTDataset, MFPTDataset]:
    """Build train/val/test splits for MFPT (same-condition, leakage-free)."""
    data_cfg = cfg["data"]
    signals, labels, conditions = load_mfpt_raw(cfg)

    tr_sig, val_sig, te_sig = [], [], []
    tr_lbl, val_lbl, te_lbl = [], [], []
    tr_cnd, val_cnd, te_cnd = [], [], []

    for lbl in range(data_cfg["num_classes"]):
        for cnd in sorted(np.unique(conditions).tolist()):
            mask = (labels == lbl) & (conditions == cnd)
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            tr_idx, vl_idx, te_idx = leakage_free_split(
                len(idx),
                train_ratio=data_cfg["train_ratio"],
                val_ratio=data_cfg["val_ratio"],
                guard_gap=data_cfg["guard_gap"],
            )
            tr_sig.append(signals[idx[tr_idx]])
            val_sig.append(signals[idx[vl_idx]])
            te_sig.append(signals[idx[te_idx]])
            tr_lbl.append(labels[idx[tr_idx]])
            val_lbl.append(labels[idx[vl_idx]])
            te_lbl.append(labels[idx[te_idx]])
            tr_cnd.append(conditions[idx[tr_idx]])
            val_cnd.append(conditions[idx[vl_idx]])
            te_cnd.append(conditions[idx[te_idx]])

    def _cat_slc(sig_list, lbl_list, cnd_list):
        return (np.concatenate(sig_list, 0),
                np.concatenate(lbl_list, 0),
                np.concatenate(cnd_list, 0))

    train_cfg = cfg.get("training", {})
    noise_range = None
    if train_cfg.get("train_noise_augment", False):
        noise_range = (train_cfg.get("train_noise_snr_min", 0),
                       train_cfg.get("train_noise_snr_max", 20))

    train_ds = MFPTDataset(*_cat_slc(tr_sig, tr_lbl, tr_cnd), noise_snr_range=noise_range)
    val_ds = MFPTDataset(*_cat_slc(val_sig, val_lbl, val_cnd))
    test_ds = MFPTDataset(*_cat_slc(te_sig, te_lbl, te_cnd))
    return train_ds, val_ds, test_ds


def build_mfpt_cross_condition_datasets(cfg: dict, exp_name: str,
                                         noise_snr: Optional[float] = None
                                         ) -> Tuple[MFPTDataset, MFPTDataset, MFPTDataset]:
    """
    Build train/val/test datasets for a cross-condition MFPT experiment.

    Load conditions: 0 = low load (<=100 lbs), 1 = high load (>100 lbs).
    Experiments (defined in config):
      cross_load_A: train on low load (0), test on high load (1)
      cross_load_B: train on high load (1), test on low load (0)
    """
    data_cfg = cfg["data"]
    exp_cfg = cfg["experiments"][exp_name]

    train_conditions = exp_cfg["train_conditions"]
    test_conditions = exp_cfg["test_conditions"]

    signals, labels, conditions = load_mfpt_raw(cfg)

    # Test set: all windows from test conditions
    test_mask = np.isin(conditions, test_conditions)
    test_ds = MFPTDataset(signals[test_mask], labels[test_mask],
                           conditions[test_mask], noise_snr=noise_snr)

    # Train/Val: leakage-free split within train conditions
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
            n_train = int(n * 0.90)
            guard = data_cfg["guard_gap"]
            tr_idx = np.arange(0, n_train)
            vl_idx = np.arange(min(n_train + guard, n), n)

            if len(vl_idx) == 0:
                continue

            tr_sig.append(signals[idx[tr_idx]])
            val_sig.append(signals[idx[vl_idx]])
            tr_lbl.append(labels[idx[tr_idx]])
            val_lbl.append(labels[idx[vl_idx]])
            tr_cnd.append(conditions[idx[tr_idx]])
            val_cnd.append(conditions[idx[vl_idx]])

    def _cat(sig_list, lbl_list, cnd_list):
        if not sig_list:
            return (np.empty((0, data_cfg["window_size"]), dtype=np.float32),
                    np.empty((0,), dtype=np.int64),
                    np.empty((0,), dtype=np.int64))
        return (np.concatenate(sig_list, 0),
                np.concatenate(lbl_list, 0),
                np.concatenate(cnd_list, 0))

    train_cfg = cfg.get("training", {})
    noise_range = None
    if train_cfg.get("train_noise_augment", False):
        noise_range = (train_cfg.get("train_noise_snr_min", 0),
                       train_cfg.get("train_noise_snr_max", 20))

    train_ds = MFPTDataset(*_cat(tr_sig, tr_lbl, tr_cnd), noise_snr_range=noise_range)
    val_ds = MFPTDataset(*_cat(val_sig, val_lbl, val_cnd))

    return train_ds, val_ds, test_ds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--preprocess", action="store_true")
    parser.add_argument("--data_dir", type=str, default="data/raw/mfpt")
    parser.add_argument("--config", type=str, default="configs/mfpt.yaml")
    args = parser.parse_args()

    if args.download:
        print(f"MFPT does not support direct programmatic download.")
        print(f"Please download manually from: {MFPT_DOWNLOAD_URL}")
        print(f"Extract the ZIP archive to: {args.data_dir}")

    if args.preprocess:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        print("Loading MFPT data ...")
        signals, labels, conditions = load_mfpt_raw(cfg)
        print(f"  Total windows: {len(signals)}")
        for lbl, name in MFPT_LABEL_NAMES.items():
            n = (labels == lbl).sum()
            print(f"  {name}: {n} windows")
        for cnd in sorted(np.unique(conditions)):
            n = (conditions == cnd).sum()
            cname = "Low load (<=100 lbs)" if cnd == 0 else "High load (>100 lbs)"
            print(f"  Condition {cnd} ({cname}): {n} windows")
        print("Done.")
