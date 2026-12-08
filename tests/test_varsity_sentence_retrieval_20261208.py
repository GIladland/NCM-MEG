import sys,unittest,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from varsity_sentence_retrieval_20261208 import rank_rewards
class RetrievalRewards(unittest.TestCase):
 def test_correct_at_first(self):
  x=rank_rewards([3,2,1])[0];self.assertEqual(x[0],1);self.assertEqual(x[1],1);self.assertEqual(x[5],100)
 def test_correct_at_third(self):
  x=rank_rewards([3,2,1])[2];self.assertEqual(x[0],.5);self.assertEqual(x[1],0);self.assertEqual(x[4],1/3)
 def test_ties_use_expected_discount_not_discount_of_midrank(self):
  x=rank_rewards([1]*12)[0];self.assertAlmostEqual(x[0],sum(1/math.log2(i+1) for i in range(1,11))/12);self.assertAlmostEqual(x[1],1/12);self.assertAlmostEqual(x[3],10/12);self.assertEqual(x[5],50)
 def test_constant_query_aggregate_is_chance_even_with_ties(self):
  x=rank_rewards([4,4,2,1,0]);self.assertAlmostEqual(x[:,0].mean(),sum(1/math.log2(i+1) for i in range(1,6))/5);self.assertAlmostEqual(x[:,1].mean(),.2);self.assertAlmostEqual(x[:,5].mean(),50)
 def test_reordering_candidates_cannot_change_tie_reward(self):
  self.assertAlmostEqual(rank_rewards([3,2,2,1])[1,0],rank_rewards([2,1,3,2])[0,0])
if __name__=='__main__':unittest.main()
