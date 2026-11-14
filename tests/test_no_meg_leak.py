import copy
import json
from pathlib import Path
import pytest
from scripts.validate_no_meg_leak import validate_initialization, check_recordings
from scripts.run_clean_direct import build_source

ROOT = Path(__file__).resolve().parents[1]


def manifest():
    return json.loads((ROOT / 'experiment-manifests/NCM-204.json').read_text())


def test_released_only_initialization_allowed():
    validate_initialization(manifest())


def test_renamed_fitted_parent_is_rejected():
    m = manifest()
    m['parents']['innocent_name'] = {'path': '/tmp/pretrained.pt', 'sha256': 'a' * 64}
    with pytest.raises(ValueError, match='Unapproved fitted ancestor'):
        validate_initialization(m)


def test_changed_released_bytes_rejected():
    m = manifest()
    m['parents']['released_xsum_generator.pt']['sha256'] = 'a' * 64
    with pytest.raises(ValueError): validate_initialization(m)


def test_same_meg_file_under_different_names_rejected(tmp_path):
    signal = tmp_path / 'recording.h5'
    signal.touch()
    alias = tmp_path / 'alias.h5'
    alias.symlink_to(signal)
    rows = [{'h5': str(signal)}, {'h5': str(alias)}]
    with pytest.raises(ValueError, match='alias/window'):
        check_recordings(rows, ['train_group', 'validation_group'], [0], [1])


def test_separate_meg_recordings_pass(tmp_path):
    a, b = tmp_path / 'a.h5', tmp_path / 'b.h5'
    a.touch(); b.touch()
    check_recordings([{'h5': str(a)}, {'h5': str(b)}], ['a', 'b'], [0], [1])


def test_guard_does_not_change_scientific_kernel():
    source = build_source()
    assert 'saved_parent' not in source and 'ncm034_epoch20' not in source
    assert 'if cursor >= len(order):' in source  # I/O is wrapped, not trainer edited.
