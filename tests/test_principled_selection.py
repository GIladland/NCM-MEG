import copy
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('pnt_select',Path(__file__).resolve().parents[1]/'scripts/select_principled_epochs.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def panel():
    strict={'matched':.08,'shuffled':.02,'frequency_prior':.04}
    allword={c:{'all_word_macro_f1':v} for c,v in strict.items()}
    return {'strict_f1':strict,'secondary_metrics':allword,
            'per_group':{g:{'strict_f1':strict,'secondary_metrics':allword} for g in ['A','B']},
            'whole_sentence_concentration':{'matched':{'case_whitespace_normalized':{'top1_fraction':.1,'top10_fraction':.3}}},
            'collapse_diagnostics':{'matched':{'empty_fraction':0}}}


class SelectionTests(unittest.TestCase):
    def test_common_epoch_and_earliest_tie(self):
        rows={s:{e:copy.deepcopy(panel()) for e in range(10,61,2)} for s in [82,83]}
        result=module.select(rows)
        self.assertEqual(result['joint']['epoch'],14)
        self.assertEqual(result['formal_primary']['epoch'],14)
        self.assertFalse(result['confirmation_permission'])

    def test_no_collapse_waiver_and_no_partial_grid(self):
        rows={s:{e:copy.deepcopy(panel()) for e in range(10,61,2)} for s in [82,83]}
        for p in rows[83].values():p['whole_sentence_concentration']['matched']['case_whitespace_normalized']['top1_fraction']=.5
        self.assertEqual(module.select(rows)['status'],'NO_JOINT_CANDIDATE')
        del rows[83][60]
        self.assertEqual(module.select(rows)['status'],'INCOMPLETE_COMMON_GRID')


if __name__=='__main__':unittest.main()
