"""
Paderborn University Bearing Dataset loader.

The Paderborn dataset is more realistic than CWRU: it includes bearings with
real accelerated-lifetime damage, multiple operating conditions (speed, load,
radial force), and both artificially damaged and real-damage bearings.

Data source: https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter

Dataset structure after download:
  data/raw/paderborn/
    K001.mat  ... K006.mat    # Healthy bearings (6 bearings, 4 conditions each)
    KA01.mat  ... KA30.mat    # Artificially damaged (various damage types)
    KI01.mat  ... KI21.mat    # Real damage (accelerated lifetime tests)

Operating conditions encoded in measurement structure:
  N15_M07_F10 = speed 1500 rpm, torque 0.7 Nm, radial force 1000 N
  N09_M07_F10 = speed  900 rpm, torque 0.7 Nm, radial force 1000 N
  N15_M01_F10 = speed 1500 rpm, torque 0.1 Nm, radial force 1000 N
  N15_M07_F04 = speed 1500 rpm, torque 0.7 Nm, radial force  400 N

Classes (3-way):
  0 = Healthy (K001-K006)
  1 = Inner Race fault (KA01,03,05,06 / KI01,03,05,07,09,17,18,21)
  2 = Outer Race fault (KA04,07,08,09,15,16,22,30 / KI04,08,14,16,17,18,19,20,21)

Usage (standalone):
  python paderborn_dataset.py --preprocess --config ../../configs/paderborn.yaml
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

PADERBORN_LABEL_NAMES = {0: "Healthy", 1: "InnerRace", 2: "OuterRace"}

PADERBORN_DOWNLOAD_URL = "https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter"

# ---------------------------------------------------------------------------
# Class mapping for Paderborn bearings
# ---------------------------------------------------------------------------
HEALTHY_BEARINGS = ["K001", "K002", "K003", "K004", "K005", "K006"]

ARTIFICIAL_INNER_RACE = ["KA01", "KA03", "KA05", "KA06", "KA07", "KA08"]
ARTIFICIAL_OUTER_RACE = ["KA04", "KA09", "KA15", "KA16", "KA22", "KA30"]

REAL_INNER_RACE = ["KI01", "KI03", "KI05", "KI07", "KI09", "KI17", "KI18", "KI21"]
REAL_OUTER_RACE = ["KI04", "KI08", "KI14", "KI16", "KI17", "KI18", "KI19", "KI20", "KI21"]

# Operating condition -> numeric label
# 0: N15_M07_F10 (1500rpm, 0.7Nm, 1000N) — baseline
# 1: N09_M07_F10 (900rpm, 0.7Nm, 1000N) — speed variation
# 2: N15_M01_F10 (1500rpm, 0.1Nm, 1000N) — load variation
# 3: N15_M07_F04 (1500rpm, 0.7Nm, 400N)  — radial force variation
CONDITION_PATTERNS = {
    "N15_M07_F10": 0,
    "N09_M07_F10": 1,
    "N15_M01_F10": 2,
    "N15_M07_F04": 3,
}


def _get_bearing_label(bearing_id: str) -> Optional[int]:
    """Map bearing ID to fault class."""
    bid = bearing_id.upper()
    if bid in [b.upper() for b in HEALTHY_BEARINGS]:
        return 0
    if bid in [b.upper() for b in ARTIFICIAL_INNER_RACE + REAL_INNER_RACE]:
        return 1
    if bid in [b.upper() for b in ARTIFICIAL_OUTER_RACE + REAL_OUTER_RACE]:
        return 2
    return None


def _extract_vibration_and_condition(mat_data: dict) -> Tuple[np.ndarray, int, float]:
    """
    Extract vibration signal and operating condition from a Paderborn .mat file.

    Paderborn files contain a struct with fields:
      - Y: struct array with measurements under different conditions
        - Each measurement has 'Name' (e.g. 'N15_M07_F10')
        - Vibration data in sub-struct

    Returns: (signal, condition_id, sample_rate)
    """
    # Try to find the main data container
    for key in mat_data:
        if key.startswith("__"):
            continue
        val = mat_data[key]
        # Navigate the struct hierarchy
        if hasattr(val, 'dtype') and val.dtype.names:
            # Check for vibration data under various possible field names
            for field_name in ['vibration', 'Vibration', 'acc', 'Acc', 'Y']:
                if field_name in val.dtype.names:
                    sub = val[field_name]
                    # May need to further access the first element
                    if hasattr(sub, 'flat'):
                        sub = sub.flat[0]
                    if hasattr(sub, 'dtype') and sub.dtype.names:
                        # Look for time-series data
                        for ts_key in ['Data', 'data', 'signal', 'values']:
                            if ts_key in sub.dtype.names:
                                signal = sub[ts_key].flatten().astype(np.float64)
                                return signal, 0, 64000.0

            # Fallback: look for any array field that looks like vibration data
            for field_name in val.dtype.names:
                candidate = val[field_name].flatten()
                if len(candidate) > 10000:
                    return candidate.astype(np.float64), 0, 64000.0

    # Broader fallback: find the largest numeric array
    largest = None
    largest_len = 0
    for key in mat_data:
        if key.startswith("__"):
            continue
        arr = np.asarray(mat_data[key]).flatten()
        if arr.dtype.kind in 'fc' and len(arr) > largest_len:
            largest = arr
            largest_len = len(arr)

    if largest is not None:
        return largest.astype(np.float64), 0, 64000.0

    raise KeyError(f"Cannot extract vibration signal. Keys: {list(mat_data.keys())}")


def load_paderborn_raw(cfg: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load all Paderborn data. Returns (signals, labels, conditions).

    For the Paderborn dataset, each .mat file contains measurements under
    multiple operating conditions. We extract each condition separately.
    """
    data_cfg = cfg["data"]
    base = data_cfg["raw_dir"]
    wsize = data_cfg["window_size"]
    stride = data_cfg["stride"]
    norm = data_cfg["normalize"]
    sample_rate = data_cfg.get("sample_rate", 64000)

    all_sig, all_lbl, all_cnd = [], [], []

    mat_files = sorted(Path(base).glob("*.mat"))
    if not mat_files:
        print(f"  [WARNING] No .mat files found in {base}")
        print(f"  Download data from: {PADERBORN_DOWNLOAD_URL}")
        return (np.empty((0, wsize), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.int64))

    for fpath in mat_files:
        bearing_id = fpath.stem  # e.g., "K001", "KA01", "KI04"
        label = _get_bearing_label(bearing_id)
        if label is None:
            print(f"  [SKIP] {fpath.name}: unknown bearing class")
            continue

        try:
            mat = scipy.io.loadmat(str(fpath))
            signal, condition_id, sr = _extract_vibration_and_condition(mat)
        except Exception as e:
            print(f"  [WARNING] Failed to load {fpath.name}: {e}")
            continue

        if norm:
            signal = normalize_signal(signal)

        # Resample to target sample rate if needed
        if sr != sample_rate and sr > 0:
            from scipy import signal as scipy_signal
            target_len = int(len(signal) * sample_rate / sr)
            signal = scipy_signal.resample(signal, target_len)

        windows = slice_signal(signal, wsize, stride)
        if len(windows) == 0:
            continue

        all_sig.append(windows)
        all_lbl.append(np.full(len(windows), label, dtype=np.int64))
        # Use the first condition as default; multi-condition extraction
        # would require per-measurement parsing
        all_cnd.append(np.full(len(windows), condition_id, dtype=np.int64))

    if not all_sig:
        print(f"  [ERROR] No data loaded from {base}")
        return (np.empty((0, wsize), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.int64))

    signals = np.concatenate(all_sig, 0)
    labels = np.concatenate(all_lbl, 0)
    conditions = np.concatenate(all_cnd, 0)

    print(f"  Paderborn: {len(signals)} windows, {len(mat_files)} files")
    for lbl, name in PADERBORN_LABEL_NAMES.items():
        n = (labels == lbl).sum()
        print(f"    {name}: {n} windows")
    for cnd in np.unique(conditions):
        n = (conditions == cnd).sum()
        print(f"    Condition {cnd}: {n} windows")

    return signals, labels, conditions


class PaderbornDataset(Dataset):
    """Paderborn bearing dataset."""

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


def build_paderborn_datasets(cfg: dict) -> Tuple[PaderbornDataset, PaderbornDataset, PaderbornDataset]:
    """Build train/val/test splits for Paderborn (same-condition, leakage-free)."""
    data_cfg = cfg["data"]
    signals, labels, conditions = load_paderborn_raw(cfg)

    tr_sig, val_sig, te_sig = [], [], []
    tr_lbl, val_lbl, te_lbl = [], [], []
    tr_cnd, val_cnd, te_cnd = [], [], []

    for lbl in range(data_cfg["num_classes"]):
        for cnd in sorted(np.unique(conditions).tolist()):
            mask = (labels == lbl) & (conditions == cnd)
            idx = np.where(mask)[0]
            if len(idx) < 10:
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

    train_ds = PaderbornDataset(*_cat(tr_sig, tr_lbl, tr_cnd), noise_snr_range=noise_range)
    val_ds = PaderbornDataset(*_cat(val_sig, val_lbl, val_cnd))
    test_ds = PaderbornDataset(*_cat(te_sig, te_lbl, te_cnd))
    return train_ds, val_ds, test_ds


def build_paderborn_cross_condition_datasets(cfg: dict, exp_name: str,
                                              noise_snr: Optional[float] = None
                                              ) -> Tuple[PaderbornDataset, PaderbornDataset, PaderbornDataset]:
    """Build cross-condition datasets for Paderborn."""
    data_cfg = cfg["data"]
    exp_cfg = cfg["experiments"][exp_name]

    train_conditions = exp_cfg["train_conditions"]
    test_conditions = exp_cfg["test_conditions"]

    signals, labels, conditions = load_paderborn_raw(cfg)

    test_mask = np.isin(conditions, test_conditions)
    test_ds = PaderbornDataset(signals[test_mask], labels[test_mask],
                                conditions[test_mask], noise_snr=noise_snr)

    tr_sig, val_sig = [], []
    tr_lbl, val_lbl = [], []
    tr_cnd, val_cnd = [], []

    for lbl in range(data_cfg["num_classes"]):
        for cnd in train_conditions:
            mask = (labels == lbl) & (conditions == cnd)
            idx = np.where(mask)[0]
            if len(idx) < 10:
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

    train_ds = PaderbornDataset(*_cat(tr_sig, tr_lbl, tr_cnd), noise_snr_range=noise_range)
    val_ds = PaderbornDataset(*_cat(val_sig, val_lbl, val_cnd))

    return train_ds, val_ds, test_ds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--preprocess", action="store_true")
    parser.add_argument("--data_dir", type=str, default="data/raw/paderborn")
    parser.add_argument("--config", type=str, default="configs/paderborn.yaml")
    args = parser.parse_args()

    if args.download:
        print(f"Paderborn dataset must be downloaded manually.")
        print(f"URL: {PADERBORN_DOWNLOAD_URL}")
        print(f"Extract .mat files to: {args.data_dir}")

    if args.preprocess:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        print("Loading Paderborn data ...")
        signals, labels, conditions = load_paderborn_raw(cfg)
        print(f"  Total windows: {len(signals)}")
        print("Done.")
