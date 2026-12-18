"""Evaluate the already reported epoch 16 as the same-run reference for epoch 23."""
import inspect
from pathlib import Path

import evaluate_t5_ar66_e23_sherlock8_20261216 as evaluation
from brainncm.balanced16_40_training_source_20261203 import replace_once


if __name__ == '__main__':
    evaluation.OUT = evaluation.ROOT / 'campaign-status/t5_ar66_e16_sherlock8_20261216'
    evaluation.CELL = {
        **evaluation.CELL, 'epoch': 16, 'update': 133696,
        'model_state_sha256': '221fb4aafd31041145759a42a0439101021e5c04c62693dc54399249592d859e',
        'checkpoint_sha256': '1d16ce61d4c5e119db30ce045e6f61680f504d7c0af1d037982c70f348c602c3',
    }
    source = replace_once(inspect.getsource(evaluation.main),
                          'COMPLETED_T5_AR66_E23_SHERLOCK8', 'COMPLETED_T5_AR66_E16_SHERLOCK8')
    scope = {**vars(evaluation), '__file__': str(Path(__file__).resolve())}
    exec(compile(source, '<66k-ar-epoch16-reference>', 'exec'), scope)
    scope['main']()
