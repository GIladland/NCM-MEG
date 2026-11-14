import numpy as np
import pytest

from brainncm.duration_stat_noise import duration_stat_matched_noise


def test_noise_is_row_stable_target_independent_and_zero_padded():
    signal = np.zeros((3, 11), dtype=np.float32)
    signal[:, :7] = np.arange(21, dtype=np.float32).reshape(3, 7) / 3
    first, report = duration_stat_matched_noise(
        signal, 7, base_seed=42, raw_row_index=491
    )
    again, again_report = duration_stat_matched_noise(
        signal, 7, base_seed=42, raw_row_index=491
    )
    other, _ = duration_stat_matched_noise(
        signal, 7, base_seed=42, raw_row_index=492
    )
    assert np.array_equal(first, again)
    assert report == again_report
    assert not np.array_equal(first[:, :7], other[:, :7])
    assert np.count_nonzero(first[:, 7:]) == 0
    assert report["valid_samples"] == 7
    assert report["padded_tail_nonzero"] == 0
    assert report["source_mean"] == pytest.approx(signal[:, :7].mean())
    assert report["source_population_std"] == pytest.approx(
        signal[:, :7].std(ddof=0)
    )


def test_noise_rejects_invalid_duration_and_nonfinite_source():
    signal = np.zeros((2, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        duration_stat_matched_noise(signal, 0, base_seed=42, raw_row_index=0)
    signal[0, 0] = np.nan
    with pytest.raises(ValueError):
        duration_stat_matched_noise(signal, 2, base_seed=42, raw_row_index=0)
