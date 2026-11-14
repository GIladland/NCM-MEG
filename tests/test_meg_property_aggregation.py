import unittest
import numpy as np
from scripts.report_meg_properties import effect_rows, paired_summary


class PropertyAggregationTests(unittest.TestCase):
    def test_common_loss_damage_is_not_alignment_evidence(self):
        base = {'matched': np.ones((55,9)), 'shuffled': np.ones((55,9))*1.5}
        harmed = {k:v+3 for k,v in base.items()}
        np.testing.assert_array_equal(effect_rows(base,harmed,'shuffled'),0)

    def test_loss_of_alignment_and_negative_effect_retained(self):
        base = {'matched': np.ones((55,9)), 'shuffled': np.ones((55,9))*1.5}
        altered = {'matched': np.ones((55,9))*1.2, 'shuffled': np.ones((55,9))*1.5}
        s=paired_summary(effect_rows(base,altered,'shuffled'))
        np.testing.assert_allclose(s['mean'],.2)
        self.assertAlmostEqual(s['position_weighted_mean'],.2)
        inverse=paired_summary(effect_rows(altered,base,'shuffled'))
        self.assertLess(inverse['position_weighted_mean'],0)

    def test_bad_population_is_rejected(self):
        with self.assertRaises(ValueError):paired_summary(np.zeros((400,9)))


if __name__=='__main__':unittest.main()
