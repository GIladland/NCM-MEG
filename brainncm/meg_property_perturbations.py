"""Deterministic true-length MEG interventions; no fitted statistics or labels."""
import numpy as np

BANDS = {'alpha': (8., 12.), 'beta': (13., 30.), 'gamma': (30., 80.)}
SEEDS = (101, 102, 103)


def conditions():
    arms = [('intact', 49)]
    for name in ['channel_shuffle', 'time_shift', 'phase_randomized', 'phase_common']:
        arms.extend((name, seed) for seed in SEEDS)
    for band in BANDS:
        arms.extend([(f'remove_{band}', 49), (f'energy_{band}', 49)])
    for window in ['early', 'middle', 'late']:
        arms.extend([(f'mask_{window}', 49), (f'energy_{window}', 49)])
    return arms


def energy_match(original, altered):
    """Broadband control with altered per-channel mean and centered RMS."""
    center = original - original.mean(-1, keepdims=True)
    before = np.sqrt(np.mean(center * center, axis=-1, keepdims=True))
    after = np.std(altered, axis=-1, keepdims=True)
    return altered.mean(-1, keepdims=True) + center * after / np.maximum(before, 1e-12)


def perturb(signal, length, name, seed, row_id, sample_frequency=250.):
    """Input is the original standardized/clipped model input, not raw MEG.

    Original MEG2SEM definitions: per-row sensor permutation; common extreme
    circular time shift; independent-channel random Fourier phase; inclusive
    Fourier-bin removal. Random row transforms use stable row IDs, not batch positions.
    Common-phase offsets additionally preserve cross-spectra. Pads stay zero.
    """
    a = np.asarray(signal, dtype=np.float32)
    if a.ndim != 2 or not 32 < length <= a.shape[-1] or not np.isfinite(a).all():
        raise ValueError('Invalid MEG shape, length or values')
    if np.any(a[:, length:] != 0):
        raise ValueError('Padding must be zero before intervention')
    out = a.copy()
    x = a[:, :length].astype(np.float64)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(row_id)]))
    if name == 'intact':
        return out
    if name == 'channel_shuffle':
        y = x[rng.permutation(len(x))]
    elif name == 'time_shift':
        maximum = max(1, int(.95 * length))
        shift = int(rng.integers(-maximum, maximum + 1))
        y = np.roll(x, shift if shift else 1, axis=-1)
    elif name in ['phase_randomized', 'phase_common']:
        z = np.fft.rfft(x, axis=-1)
        phase = rng.uniform(-np.pi, np.pi, size=z.shape if name == 'phase_randomized' else (1, z.shape[1]))
        if name == 'phase_common':
            altered = z * np.exp(1j * phase)
        else:
            altered = abs(z) * np.exp(1j * phase)
        altered[:, 0] = z[:, 0]
        if length % 2 == 0:
            altered[:, -1] = z[:, -1]
        y = np.fft.irfft(altered, n=length, axis=-1)
    elif name.startswith(('remove_', 'energy_')) and name.split('_', 1)[1] in BANDS:
        band = name.split('_', 1)[1]
        lo, hi = BANDS[band]
        if not 0 < lo < hi < sample_frequency / 2:
            raise ValueError('Band outside represented sampling range')
        spectrum = np.fft.rfft(x, axis=-1)
        frequencies = np.fft.rfftfreq(length, d=1 / sample_frequency)
        spectrum[:, (frequencies >= lo) & (frequencies <= hi)] = 0
        y = np.fft.irfft(spectrum, n=length, axis=-1)
        if name.startswith('energy_'):
            y = energy_match(x, y)
    elif name.startswith(('mask_', 'energy_')) and name.split('_', 1)[1] in ['early', 'middle', 'late']:
        k = ['early', 'middle', 'late'].index(name.split('_', 1)[1])
        y = x.copy()
        y[:, (k * length) // 3:((k + 1) * length) // 3] = 0
        if name.startswith('energy_'):
            y = energy_match(x, y)
    else:
        raise ValueError('Unregistered intervention: ' + name)
    out[:, :length] = y.astype(np.float32)
    if not np.isfinite(out).all() or np.any(out[:, length:] != 0):
        raise ValueError('Invalid transformed input')
    return out
