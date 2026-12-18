"""Run the saved 66k autoregressive T5 e23 on the frozen Sherlock 8 short spans."""
import inspect
from pathlib import Path

import evaluate_autoregressive_t5_sh8_shortspans_20261215 as shared
from brainncm.balanced16_40_training_source_20261203 import replace_once
from brainncm.t5_ar_scaling66_20261216 import FAMILY, model_class

ROOT = shared.prior.ROOT
OUT = ROOT / 'campaign-status/t5_ar66_e23_sherlock8_shortspans_20261216'
SHARED_WORKER_SHA = 'c59b7b224f37dfb8d035c8558343d1806bd6f1fdbc56b1363b9b57d6f1002621'


def main():
    shared.prior.require(shared.prior.sha(Path(shared.__file__)) == SHARED_WORKER_SHA,
                         'The frozen resegmented evaluator changed')
    source = inspect.getsource(shared.main)
    site = "    manifest, checkpoint, archived = prior.bind(lock['checkpoint'])"
    source = replace_once(source, site, site + """
    prior.require(manifest['family'] == FAMILY and manifest['training_rows'] == 66842
                  and manifest['validation_rows'] == 1026, 'Unexpected 66k T5 AR recipe')
    prior.require(archived['epoch'] == 23 and archived['update'] == 192188,
                  'Wrong epoch for resegmented comparison')
    previous = prior.read(ROOT / 'campaign-status/autoregressive_t5_sh8_shortspans_20261215/private_panel.json')
    prior.require(previous['group'] == GROUP and previous['targets'] == [refs[i] for i in ids]
                  and previous['control_maps'] == donor, 'Earlier T5 baseline pairing changed')
""".rstrip())
    source = replace_once(source, 'COMPLETED_T5_SH8_SHORTSPANS', 'COMPLETED_T5_AR66_E23_SH8_SHORTSPANS')
    namespace = {**vars(shared), 'ROOT': ROOT, 'OUT': OUT, 'FAMILY': FAMILY,
                 '__file__': str(Path(__file__).resolve()), 'Models': model_class()}
    exec(compile(source, '<66k-t5-ar-e23-shortspan-sherlock8>', 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
