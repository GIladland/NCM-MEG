"""Prepare train-only concept IDs for the first BrainMosaic Sherlock adaptation."""
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

from brainncm.content_words_relational_v2 import content_tokens
from admit_glance_sherlock_proof_20261217 import ROOT, read, sha, write

PARENT = ROOT/'experiment-manifests/NCM-520.json'
PARENT_SHA = 'd18c90501c1115cf53a5dc9579ddb90690baa144587d81cef5d0e26a519ab8da'
OUT = ROOT/'campaign-status/brainmosaic_sherlock11k_20261218'
PLAN = ROOT/'experiment-plans/brainmosaic_sherlock11k_20261218.json'
TOKEN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?|\d+(?:[.,]\d+)*(?:[^\W\d_]+)?", re.UNICODE)
NEGATION = {'no', 'not', 'never', 'none', 'neither', 'nor', 'nothing', 'nobody', 'nowhere'}


def concepts(text):
    normalized = unicodedata.normalize('NFKC', text).replace('’', "'").lower()
    lexical = set(content_tokens(normalized))
    units = {}
    for token in TOKEN.findall(normalized):
        if token in lexical or token in NEGATION or token.endswith("n't") or token[0].isdigit():
            units.setdefault(token)
    return list(units)


def stats(values):
    ordered = sorted(values)
    return {f'p{pct}': ordered[(len(ordered)*pct+99)//100-1] for pct in (50, 90, 95, 99, 100)}


def reconstruction_prompt(predicted_units):
    """Render a prompt from model predictions alone."""
    if not all(isinstance(unit, str) and unit == unit.strip() and TOKEN.fullmatch(unit)
               for unit in predicted_units):
        raise ValueError('Expected normalized single semantic units')
    return ('Reconstruct one natural English sentence from the predicted concepts below. '
            'Keep names, numbers, and negation when present. Output only the sentence.\n'
            f'Predicted concepts: {", ".join(predicted_units)}')


def prompt_preflight():
    assert concepts("Holmes didn't see 221B. No answer.") == ['holmes', "didn't", 'see', '221b', 'no', 'answer']
    # Reference fields are outside the rendering interface.
    pair = [{'predictions': ['holmes', 'never', 'left'], 'reference': text}
            for text in ['A stranger entered.', 'They stayed outside.']]
    assert reconstruction_prompt(pair[0]['predictions']) == reconstruction_prompt(pair[1]['predictions'])
    assert 'stranger' not in reconstruction_prompt(pair[0]['predictions'])


def main():
    import numpy as np

    assert ROOT.cwd() == ROOT
    os.umask(0o077)
    assert sha(PLAN) == sys.argv[1]
    plan = read(PLAN)
    assert sha(Path(__file__)) == plan['preparation_worker_sha256']
    assert sha(PARENT) == plan['baseline_manifest_sha256'] == PARENT_SHA
    assert os.environ['SLURM_JOB_ID'].isdecimal()
    prompt_preflight()
    manifest = read(PARENT)
    assert (manifest['training_rows'], manifest['validation_rows']) == (11092, 278)
    assert manifest['confirmation_path'] is None and not manifest['final_test_opened']
    asset = Path(manifest['data_root'])
    assert sha(asset/'READY.json') == manifest['asset_ready_sha256']
    ready = read(asset/'READY.json')
    files = ['train_indices.npy', 'train/metadata.npz']
    assert all(sha(asset/name) == ready['files'][name] for name in files)
    indices = np.load(asset/files[0], allow_pickle=False)
    assert len(indices) == len(set(indices)) == 11092
    with np.load(asset/files[1], allow_pickle=False) as meta:
        sentences = meta['sentence'][indices].tolist()
        assert set(meta['domain'][indices].tolist()) == {'sherlock'}
    rows = [concepts(sentence) for sentence in sentences]
    counts = Counter(unit for row in rows for unit in row)
    dictionary = sorted(counts)
    ids = {unit: i for i, unit in enumerate(dictionary)}
    lengths = [len(row) for row in rows]
    proposed_slots = max(8, stats(lengths)['p99'])
    OUT.mkdir(exist_ok=True, mode=0o700)
    target = OUT/'training_units.unembedded.json'
    write(target, {'source_manifest_sha256': PARENT_SHA, 'selected_indices_sha256': ready['files'][files[0]],
                   'ordered_units': dictionary, 'training_row_unit_ids': [[ids[u] for u in row] for row in rows],
                   'unit_document_counts': [counts[u] for u in dictionary]})
    result = {'status': 'TRAINING_LEXICAL_INVENTORY_PREPARED', 'training_rows': len(rows),
              'validation_rows_expected': 278, 'empty_unit_rows': lengths.count(0),
              'unit_count_percentiles': stats(lengths), 'distinct_units': len(counts),
              'singleton_units': sum(count == 1 for count in counts.values()),
              'global_most_frequent_unit_fraction': max(counts.values())/len(rows),
              'proposed_slot_count': proposed_slots,
              'fraction_train_rows_covered_by_proposed_cap': sum(x <= proposed_slots for x in lengths)/len(rows),
              'inventory_sha256': sha(target), 'plan_sha256': sys.argv[1],
              'preflight_reference_invariance': True, 'validated_end_to_end_generation': False,
              'validation_opened': False, 'fit_started': False, 'external_api_calls': 0,
              'job_id': os.environ['SLURM_JOB_ID']}
    write(OUT/'preparation.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
