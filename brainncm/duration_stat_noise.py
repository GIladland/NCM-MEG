"""Deterministic duration/statistic-matched Gaussian MEG negative control."""

from __future__ import annotations

import numpy as np


CONTROL_NAME = "duration_stat_matched_gaussian_noise"
RNG_ALGORITHM = "NumPy PCG64 with SeedSequence([base_seed, raw_row_index])"


def duration_stat_matched_noise(
    padded_signal: np.ndarray,
    valid_samples: int,
    *,
    base_seed: int,
    raw_row_index: int,
    std_floor: float = 1e-6,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Replace valid samples by Gaussian noise and retain the zero padded tail.

    The Gaussian's scalar mean and population standard deviation are computed
    only from the row's valid, already training-normalized MEG crop.  Duration,
    channel count, and padded shape are unchanged.  The seed depends only on a
    registered constant and the raw MEG row index; text and labels are unused.
    """

    signal = np.asarray(padded_signal)
    if signal.ndim != 2:
        raise ValueError("MEG signal must have shape channels x samples")
    channels, padded_samples = signal.shape
    valid_samples = int(valid_samples)
    if channels <= 0 or not 0 < valid_samples <= padded_samples:
        raise ValueError("Invalid channel count or valid duration")
    if base_seed < 0 or raw_row_index < 0 or std_floor <= 0:
        raise ValueError("Seeds/row indices must be nonnegative and std_floor positive")

    valid = signal[:, :valid_samples].astype(np.float32, copy=False)
    if not np.isfinite(valid).all():
        raise ValueError("Non-finite source MEG")
    source_mean = float(valid.mean(dtype=np.float64))
    source_std = float(valid.std(dtype=np.float64, ddof=0))
    parameter_std = max(source_std, float(std_floor))
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([int(base_seed), int(raw_row_index)]))
    )
    noise = np.zeros((channels, padded_samples), dtype=np.float32)
    noise[:, :valid_samples] = rng.normal(
        loc=source_mean,
        scale=parameter_std,
        size=(channels, valid_samples),
    ).astype(np.float32)
    realized = noise[:, :valid_samples]
    diagnostics: dict[str, float | int] = {
        "raw_row_index": int(raw_row_index),
        "valid_samples": valid_samples,
        "channels": channels,
        "padded_samples": padded_samples,
        "source_mean": source_mean,
        "source_population_std": source_std,
        "gaussian_parameter_std": parameter_std,
        "noise_realized_mean": float(realized.mean(dtype=np.float64)),
        "noise_realized_population_std": float(realized.std(dtype=np.float64, ddof=0)),
        "padded_tail_nonzero": int(np.count_nonzero(noise[:, valid_samples:])),
    }
    return noise, diagnostics
