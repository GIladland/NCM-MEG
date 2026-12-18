"""Select 66k AR checkpoints on the frozen 1026 panel, then replay the short-span test."""
import inspect
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'campaign-status/t5_ar66_dev_winners_sh8_20261217'
ARTIFACT = ROOT / 'artifacts/t5-ar-scaling66842-s84'
PARENT = ROOT / 'experiment-plans/t5_ar66_e23_sherlock8_shortspans_20261216.json'
MANIFEST = '4665e08d6e3dcaf2d5267fcaef938d7991a844403a4566bf2e09c14033ed47a3'


def sha(path):
    import hashlib
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write('\n')


def select():
    os.umask(0o077)
    assert sha(PARENT) == '0c1ce1eea88c0e6a188a380a7f46d491bb9dbc7b9246a5194871209b58f4fa14'
    parent = read(PARENT)
    panels = {}
    summaries = []
    for epoch in range(1, 41):
        path = ARTIFACT / f'validation1026_native_epoch_{epoch:03d}.json'
        panel = read(path)
        assert (panel['rows'], panel['epoch'], panel['update'], panel['manifest_sha256']) == (
            1026, epoch, epoch * 8356, MANIFEST)
        panels[epoch] = panel
        summary = panel['secondary_metrics']['matched']
        summaries.append({'epoch': epoch, 'panel_sha256': sha(path),
                          'content_f1': panel['strict_f1']['matched'],
                          'all_word_f1': summary['all_word_macro_f1'], 'wer': summary['wer'],
                          'strongest_control_margin': panel['margin'],
                          'duration_content_f1_uplift': panel['strict_f1']['matched'] - panel['strict_f1']['duration_matched']})
    metrics = ('duration_content_f1_uplift', 'content_f1', 'all_word_f1', 'strongest_control_margin')
    chosen = {metric: max(summaries, key=lambda s: (s[metric], -s['epoch']))['epoch'] for metric in metrics}
    assert tuple(chosen.values()) == (31, 35, 36, 23)
    OUT.mkdir(mode=0o700)
    for epoch in (31, 35, 36):
        weight = ARTIFACT / f'model_epoch_{epoch:03d}.pt'
        assert weight.is_file()
        identity = read(weight.with_suffix('.identity.json'))
        assert all(identity[key] == panels[epoch][key] for key in ('epoch', 'update', 'manifest_sha256', 'model_state_sha256'))
        cell = {**parent['checkpoint'], **{key: identity[key] for key in
                ('epoch', 'update', 'manifest_sha256', 'model_state_sha256', 'checkpoint_sha256')}}
        write(OUT / f'epoch{epoch:02d}_protocol.json',
              {**parent, 'checkpoint': cell, 'worker_sha256': sha(Path(__file__)),
               'validation_panel_sha256': summaries[epoch-1]['panel_sha256']})
    write(OUT / 'selection.json', {'selection_rows': 1026, 'selection_epoch_range': [1, 40],
          'selected_epochs': chosen, 'held_rows': 1220, 'held_metrics_used_for_selection': False,
          'development_metrics': summaries})
    print(json.dumps(chosen), flush=True)


def evaluate(epoch):
    import evaluate_autoregressive_t5_sh8_shortspans_20261215 as shared
    from brainncm.balanced16_40_training_source_20261203 import replace_once
    from brainncm.t5_ar_scaling66_20261216 import FAMILY, model_class

    assert epoch in (31, 35, 36)
    assert sha(Path(shared.__file__)) == 'c59b7b224f37dfb8d035c8558343d1806bd6f1fdbc56b1363b9b57d6f1002621'
    lock = OUT / f'epoch{epoch:02d}_protocol.json'
    source = inspect.getsource(shared.main)
    site = "    manifest, checkpoint, archived = prior.bind(lock['checkpoint'])"
    source = replace_once(source, site, site + """
    assert manifest['family'] == FAMILY and manifest['training_rows'] == 66842
    assert archived['rows'] == 1026 and archived['epoch'] == EPOCH
    assert prior.sha(DEVELOPMENT) == lock['validation_panel_sha256']
    previous = prior.read(EXISTING / 'private_panel.json')
    assert previous['group'] == GROUP and previous['targets'] == [refs[i] for i in ids]
    assert previous['control_maps'] == donor
""".rstrip())
    source = replace_once(source, 'COMPLETED_T5_SH8_SHORTSPANS', 'COMPLETED_T5_AR66_DEV_WINNER_SH8_SHORTSPANS')
    scope = {**vars(shared), 'OUT': OUT / f'epoch{epoch:02d}', 'FAMILY': FAMILY, 'EPOCH': epoch,
             'DEVELOPMENT': ARTIFACT / f'validation1026_native_epoch_{epoch:03d}.json',
             'EXISTING': ROOT / 'campaign-status/t5_ar66_e23_sherlock8_shortspans_20261216',
             '__file__': __file__, 'Models': model_class()}
    sys.argv[1:] = [str(lock), sha(lock)]
    exec(compile(source, '<frozen-shortspan-evaluator>', 'exec'), scope)
    scope['main']()


if __name__ == '__main__':
    if sys.argv[1:] == ['select']:
        select()
    else:
        evaluate(int(os.environ['SLURM_ARRAY_TASK_ID']))
