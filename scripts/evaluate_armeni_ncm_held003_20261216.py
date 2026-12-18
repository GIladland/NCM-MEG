"""Score the frozen Armeni NCM model on unseen subject 003 independently."""
import inspect
from pathlib import Path
import sys

import evaluate_armeni_loso_paired_20261216 as shared
from brainncm.balanced16_40_training_source_20261203 import replace_once
from register_code_corruption import sha

ROOT = shared.ROOT
OUT = ROOT / 'campaign-status/armeni_loso_ncm_held003_evaluation_20261216'
BATCH = ROOT / 'submit-jobs/armeni_loso_ncm_held003_20261216.sbatch'


def files():
    paths = (Path(__file__).resolve(), Path(shared.__file__).resolve(),
             Path(shared.resume.__file__).resolve(), BATCH)
    return {str(path): sha(path) for path in paths}


def bind():
    scope = dict(vars(shared))
    scope.update(OUT=OUT, BATCH=BATCH, files=files,
                 FOLDS=(shared.resume.OUT,),
                 TRAINING_REG=(shared.resume.binding.RECOVERY_TRAIN,),
                 NAMES=('ncm',))
    replacements = {
        'submit': [('PNT_armeni_paired_', 'PNT_armeni_ncm_held003_')],
        'watch': [("statuses == ['COMPLETED_FIXED40'] * 2",
                   "statuses == ['COMPLETED_FIXED40'] * len(FOLDS)"),
                  ('SUBMITTED_PAIRED_EVALUATION', 'SUBMITTED_NCM_HELD_EVALUATION')],
        'evaluate': [
            ('    import train_armeni_loso_t5_ar_20261216 as baseline\n', ''),
            ('    baseline.original_runtime = original_runtime\n', ''),
            ('(original_runtime, baseline.t5_runtime)', '(original_runtime,)'),
            ('COMPLETED_ARMENI_HELD003_PAIRED', 'COMPLETED_ARMENI_NCM_HELD003'),
            ('same_rows_and_control_maps', 'fixed_held_rows_and_control_maps'),
        ],
    }
    for name in ('submit', 'activate', 'watch', 'frozen_cells', 'evaluate'):
        source = inspect.getsource(getattr(shared, name))
        for original, changed in replacements.get(name, []):
            source = replace_once(source, original, changed)
        exec(compile(source, '<armeni-ncm-held003-evaluation>', 'exec'), scope)
    return scope


if __name__ == '__main__':
    shared.os.umask(0o077)
    action = sys.argv[1]
    entry = {'activate': 'activate', 'watch': 'watch', 'eval': 'evaluate'}[action]
    bind()[entry]()
