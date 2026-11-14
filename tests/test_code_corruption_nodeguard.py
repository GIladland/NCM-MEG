from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from monitor_epoch30_code_corruption_nodeguard import guarded_arguments


class NodeGuardTests(unittest.TestCase):
    def test_successor_explicitly_excludes_node_and_keeps_dependencies(self):
        original = ['sbatch', '--clusters=htc', '--hold', '--dependency=afterany:123',
                    '--export=ALL,CC_WINDOW=2', 'submit-jobs/epoch30_corruption_monitor.sbatch']
        guarded = guarded_arguments(original)
        self.assertIn('--exclude=htc-g010', guarded)
        self.assertIn('--dependency=afterany:123', guarded)
        self.assertIn('--export=ALL,CC_WINDOW=2', guarded)
        self.assertEqual(guarded[-1], 'submit-jobs/epoch30_corruption_nodeguard.sbatch')
        self.assertEqual(original[-1], 'submit-jobs/epoch30_corruption_monitor.sbatch')

    def test_scientific_submission_and_read_only_commands_preserved(self):
        command = ['sbatch', '--exclude=htc-g010', '--export=ALL,PNT_END=2',
                   'submit-jobs/code_corruption_model.sbatch']
        self.assertEqual(guarded_arguments(command), command)
        command = ['squeue', '--clusters=htc']
        self.assertEqual(guarded_arguments(command), command)


if __name__ == '__main__':
    unittest.main()
