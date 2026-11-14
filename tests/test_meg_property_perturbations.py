import unittest
import numpy as np
from brainncm.meg_property_perturbations import perturb, conditions


class PerturbationTests(unittest.TestCase):
    def setUp(self):
        self.n = 1000
        self.x = np.zeros((6, 1250), dtype=np.float32)
        self.x[:, :self.n] = np.random.default_rng(82).normal(size=(6, self.n))

    def p(self, name, seed=101):
        return perturb(self.x, self.n, name, seed, 17)

    def test_identity_padding_and_stable_randomness(self):
        np.testing.assert_array_equal(self.p('intact'), self.x)
        for name, seed in conditions():
            y = self.p(name, seed)
            np.testing.assert_array_equal(y, self.p(name, seed))
            np.testing.assert_array_equal(y[:, self.n:], 0)
        self.assertFalse(np.array_equal(self.p('time_shift'), self.p('time_shift', 102)))

    def test_phase_preserves_power_and_common_preserves_cross_spectrum(self):
        old = np.fft.rfft(self.x[:, :self.n], axis=-1)
        for name in ['phase_randomized', 'phase_common']:
            new = np.fft.rfft(self.p(name)[:, :self.n], axis=-1)
            np.testing.assert_allclose(abs(new), abs(old), rtol=1e-5, atol=1e-5)
        new = np.fft.rfft(self.p('phase_common')[:, :self.n], axis=-1)
        np.testing.assert_allclose(new[0] * new[1].conj(), old[0] * old[1].conj(), rtol=2e-5, atol=2e-4)

    def test_shift_preserves_covariance_and_power(self):
        y = self.p('time_shift')[:, :self.n]
        np.testing.assert_allclose(y @ y.T, self.x[:, :self.n] @ self.x[:, :self.n].T, rtol=1e-5, atol=1e-3)
        np.testing.assert_allclose(abs(np.fft.rfft(y)), abs(np.fft.rfft(self.x[:, :self.n])), rtol=1e-5, atol=1e-5)

    def test_band_removal_and_matched_broadband_control(self):
        t = np.arange(self.n) / 250
        self.x[:, :self.n] = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 40 * t)
        filtered = self.p('remove_alpha')[:, :self.n]
        control = self.p('energy_alpha')[:, :self.n]
        np.testing.assert_allclose(control.mean(-1), filtered.mean(-1), atol=1e-6)
        np.testing.assert_allclose(control.std(-1), filtered.std(-1), atol=1e-6)
        z = abs(np.fft.rfft(filtered))
        self.assertLess(z[:, 40].mean(), z[:, 160].mean() * .1)

    def test_masks_touch_only_registered_third(self):
        y = self.p('mask_middle')
        np.testing.assert_array_equal(y[:, self.n // 3:(2 * self.n) // 3], 0)
        np.testing.assert_array_equal(y[:, :self.n // 3], self.x[:, :self.n // 3])
        np.testing.assert_array_equal(y[:, (2 * self.n) // 3:], self.x[:, (2 * self.n) // 3:])

    def test_bad_padding_and_unknown_condition_rejected(self):
        self.x[0, -1] = 1
        with self.assertRaises(ValueError):self.p('intact')
        self.x[0, -1] = 0
        with self.assertRaises(ValueError):self.p('unknown')


if __name__ == '__main__':unittest.main()
