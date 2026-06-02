"""
Signal preprocessing utilities.
Provides z-score normalization, non-overlapping window slicing,
leakage-free sequential splitting, and AWGN noise injection.
"""

import numpy as np


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Z-score normalization of a 1-D signal."""
    mean = signal.mean()
    std = signal.std()
    if std < 1e-8:
        return signal - mean
    return (signal - mean) / std


def slice_signal(signal: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    """
    Slice a 1-D signal into windows.

    Args:
        signal: 1-D numpy array of length N
        window_size: length of each window
        stride: step size between consecutive windows (use stride==window_size
                for non-overlapping, leakage-free slicing)

    Returns:
        windows: (n_windows, window_size) array
    """
    n = len(signal)
    starts = np.arange(0, n - window_size + 1, stride)
    windows = np.stack([signal[s:s + window_size] for s in starts], axis=0)
    return windows.astype(np.float32)


def leakage_free_split(n_windows: int,
                        train_ratio: float = 0.70,
                        val_ratio: float = 0.10,
                        guard_gap: int = 1):
    """
    Sequential split of window indices with a guard gap at each boundary
    to prevent temporal leakage from adjacent windows.

    Args:
        n_windows: total number of windows
        train_ratio: fraction for training
        val_ratio: fraction for validation
        guard_gap: number of windows to skip at each split boundary

    Returns:
        train_idx, val_idx, test_idx: arrays of window indices
    """
    n_train = int(n_windows * train_ratio)
    n_val = int(n_windows * val_ratio)

    train_end = n_train
    val_start = train_end + guard_gap
    val_end = val_start + n_val
    test_start = val_end + guard_gap

    train_idx = np.arange(0, train_end)
    val_idx = np.arange(val_start, val_end)
    test_idx = np.arange(test_start, n_windows)

    return train_idx, val_idx, test_idx


def add_awgn_noise(signal: np.ndarray, snr_db: float) -> np.ndarray:
    """
    Add Additive White Gaussian Noise (AWGN) to a signal at a given SNR.

    Args:
        signal: 1-D or 2-D (n_samples, signal_length) numpy array
        snr_db: target signal-to-noise ratio in decibels

    Returns:
        noisy_signal: same shape as input
    """
    signal_power = np.mean(signal ** 2, axis=-1, keepdims=True)
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise = np.random.randn(*signal.shape).astype(np.float32)
    noise = noise * np.sqrt(noise_power)
    return signal + noise


def compute_fft_magnitude(signal: np.ndarray, n_fft: int = None) -> np.ndarray:
    """
    Compute FFT magnitude spectrum of a 1-D signal.
    Returns only the positive-frequency components (first n_fft//2 bins).

    Args:
        signal: (signal_length,) numpy array
        n_fft: FFT size; defaults to len(signal)

    Returns:
        magnitude: (n_fft//2,) array of magnitude spectrum
    """
    if n_fft is None:
        n_fft = len(signal)
    spectrum = np.fft.rfft(signal, n=n_fft)
    magnitude = np.abs(spectrum).astype(np.float32)
    return magnitude[: n_fft // 2]
