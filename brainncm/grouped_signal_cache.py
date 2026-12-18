"""Warm the existing padded float16 MEG cache using recording-local reads."""

from collections import OrderedDict, defaultdict
import hashlib
import time

import numpy as np


def _read_batches(windows, max_samples, max_gap):
    """Coalesce sorted windows without allocating an unbounded recording slice."""
    batch = []
    for start, end, index in sorted(windows):
        if batch and (start > last + max_gap or end - first > max_samples):
            yield first, last, batch
            batch = []
        if not batch:
            first, last = start, end
        last = max(last, end)
        batch.append((start, end, index))
    if batch:
        yield first, last, batch


def warm_grouped_rows(data, *, budget_bytes, max_samples=16384, max_gap=128):
    """Preserve the legacy cache contents, order and digest for a cold reader.

    Call only after the campaign's recording and normalization audit. All rows
    must be from the registered HDF5 population. The padded cache is installed
    only after every row has been read and validated.
    """
    import h5py

    reader = data.reader
    indices = list(dict.fromkeys(map(int, data.indices)))
    padded_samples = reader.padded_samples
    bytes_required = len(indices) * 306 * padded_samples * 2
    if bytes_required > budget_bytes:
        raise MemoryError("Whole-row MEG cache exceeds its memory budget")
    if reader.cache or reader.files or reader.cache_bytes:
        raise ValueError("Grouped warming requires a cold reader")
    if max_samples < padded_samples or max_gap < 0 or not indices:
        raise ValueError("Invalid read bounds or empty MEG population")

    recordings = defaultdict(list)
    for index in indices:
        if not 0 <= index < len(reader.rows):
            raise ValueError(f"Unknown MEG row {index}")
        row = reader.rows[index]
        start, end = row["start_sample"], row["end_sample"]
        if row["domain"] != "sherlock" or not 0 <= start < end <= start + padded_samples:
            raise ValueError(f"Unsupported MEG window in row {index}")
        recordings[row["h5"]].append((start, end, index))

    started = time.monotonic()
    cache = {}
    source_reads = 0
    samples_read = 0
    for path, windows in recordings.items():
        with h5py.File(path, "r") as file:
            signal = file["data"]
            if signal.ndim != 2 or signal.shape[0] != 306:
                raise ValueError(f"Unexpected MEG geometry in {path}")
            for first, last, batch in _read_batches(windows, max_samples, max_gap):
                if last > signal.shape[1]:
                    raise ValueError(f"Truncated MEG crop in {path}")
                block = signal[:, first:last]
                source_reads += 1
                samples_read += last - first
                for start, end, index in batch:
                    # Same float32 normalization, clipping and float16 assignment
                    # as LazySignals.__getitem__. Only the HDF5 read is shared.
                    crop = block[:, start - first:end - first]
                    normalized = np.clip(
                        (crop.astype(np.float32) - reader.means) / reader.stds, -10, 10
                    )
                    if not np.isfinite(normalized).all():
                        raise ValueError(f"Non-finite MEG in row {index}")
                    padded = np.zeros((306, padded_samples), dtype=np.float16)
                    padded[:, :end - start] = normalized
                    cache[index] = padded

    ordered = OrderedDict((index, cache[index]) for index in indices)
    digest = hashlib.sha256()
    for index, value in ordered.items():
        digest.update(str(index).encode())
        digest.update(memoryview(value).cast("B"))
    reader.cache = ordered
    reader.cache_bytes = bytes_required
    reader.limit = budget_bytes
    return {
        "rows": len(indices),
        "bytes": bytes_required,
        "seconds": time.monotonic() - started,
        "ordered_signal_sha256": digest.hexdigest(),
        "dtype": "original float16",
        "predictions_cached": False,
        "recordings": len(recordings),
        "hdf5_reads": source_reads,
        "samples_read_per_channel": samples_read,
    }
