import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from saturation_support import saturated


def plateau(start=45,end=50):
    return [{'epoch':e,'margin':-.02,'matched':.01,'code_loss':.9} for e in range(start,end+1)]


class SaturationTests(unittest.TestCase):
    def test_minimum_epoch_and_full_window(self):
        self.assertFalse(saturated(plateau(44,49)))
        self.assertFalse(saturated(plateau(46,50)))
        self.assertTrue(saturated(plateau()))

    def test_recent_content_improvement_prevents_stop(self):
        rows=plateau();rows[-1]['matched']+=.003
        self.assertFalse(saturated(rows))

    def test_recent_control_margin_improvement_prevents_stop(self):
        rows=plateau();rows[-1]['margin']+=.003
        self.assertFalse(saturated(rows))

    def test_recent_code_loss_improvement_prevents_stop(self):
        rows=plateau();rows[-2]['code_loss']=.89
        self.assertFalse(saturated(rows))

    def test_improvement_must_be_absent_for_five_completed_epochs(self):
        rows=plateau(44,50);rows[1]['matched']=.02
        for r in rows[2:]:r['matched']=.02
        self.assertTrue(saturated(rows))

    def test_missing_epoch_is_rejected(self):
        rows=plateau();rows[2]['epoch']=99
        with self.assertRaises(ValueError):saturated(rows)


if __name__=='__main__':unittest.main()
