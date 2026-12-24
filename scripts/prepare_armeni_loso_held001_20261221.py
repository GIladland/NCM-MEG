"""Rehearse subject-001 LOSO inputs without opening the held subject."""
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
IB2T = ROOT.parent / 'IB2T'
SOURCES = ('002', '003')
HELD = '001'
FOLD_SHA = 'e3797284ad5aedf89642606c57c9054f9e0937a0466befde2c167371366c419f'
NORMALIZER_SHA = 'ac6c960a2d947282c55b8db4e1c05123c05a3c6a578d562381388e223534dd88'
LABEL_AUDIT_SHA = 'a1456000f03ec58d0b30e6379608b5259e76513d337f2dde9fa77257977a02c9'
OUT = ROOT / 'campaign-status/armeni_loso_held001_source_preflight_20261221'


def worker():
    sys.path.insert(0, str(IB2T / 'scripts'))
    import prepare_armeni_loso_source_cache_20261213_v3 as loader
    from brainncm.balanced16_40_training_source_20261203 import replace_once

    job = os.environ.get('SLURM_JOB_ID', '')
    receipt = json.loads((OUT / 'submission.json').read_text())
    assert job.isdecimal() and job == receipt['job_id']
    for path, digest in receipt['source_sha256'].items():
        assert loader.sha(Path(path)) == digest
    assert loader.FOLD_SHA == FOLD_SHA and loader.ADA_AUDIT_SHA == LABEL_AUDIT_SHA
    folds = loader.read(loader.FOLDS, FOLD_SHA)
    fold, = [row for row in folds['folds'] if row['held_subject'] == HELD]
    assert tuple(fold['training_subjects']) == SOURCES
    assert (fold['training_rows'], fold['selection_rows'], fold['evaluation_rows']) == (5700, 558, 312)
    assert fold['held_subject_evaluation_session'] == '009'
    assert not set(fold['evaluation_row_uids']) & set(fold['training_row_uids'] + fold['selection_row_uids'])
    moments = json.loads((loader.MOMENTS / 'completion.json').read_text())
    assert moments['normalizer_fold_files'][HELD] == NORMALIZER_SHA
    labels = loader.read(ROOT / 'campaign-status/armeni_loso_cached_labels_20261211/audit.json', LABEL_AUDIT_SHA)
    assert labels['folds_sha256'] == FOLD_SHA

    scope = dict(vars(loader))
    scope.update(SOURCE=SOURCES, HELD=HELD, NORMALIZER_SHA=NORMALIZER_SHA)
    indices = inspect.getsource(loader.indexed_rows)
    indices = replace_once(indices, '5702)', '5700)')
    indices = replace_once(indices, '946)', '558)')
    main = replace_once(inspect.getsource(loader.main), 'held_003_normalizer.json', 'held_001_normalizer.json')
    for source in (indices, inspect.getsource(loader.labels_for), main):
        exec(compile(source, '<armeni-held001-source-preflight>', 'exec'), scope)

    scratch = os.environ.get('SLURM_TMPDIR') or os.environ.get('TMPDIR') or tempfile.gettempdir()
    os.environ['TMPDIR'] = scratch
    scope['main']()


if __name__ == '__main__':
    worker()
