import unittest
from brainncm.principled_controls import acquisition_controls


class AcquisitionControlTests(unittest.TestCase):
    def test_corpus_tier_order_is_not_acquisition_order(self):
        rows=[{'group':'A','start_sample':s,'end_sample':s+250} for s in [40,20,10,30]]
        result=acquisition_controls(rows)
        self.assertEqual(result['canonical_acquisition_order'],[2,1,3,0])
        self.assertEqual(result['circular'],[3,2,0,1])
        for key in ['circular','shuffled','duration_matched']:
            self.assertEqual(sorted(result[key]),list(range(4)))
            self.assertTrue(all(i!=j for i,j in enumerate(result[key])))
        self.assertEqual(result,acquisition_controls(rows))


if __name__=='__main__':unittest.main()
