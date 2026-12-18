"""Bound production proof or resident same-lineage dual-semantic36 worker."""
import datetime
import gc
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import ada8_t5seq12_temp16_campaign_20261205 as campaign
from register_code_corruption import read, sha, provenance_verify
from brainncm.equal12_resident_execution_20261129 import ResidentObjects, enough_time


def proof():
    campaign.verify_registration(check_targets=True)
    for reference in ['NCM-384', 'NCM-408']:
        provenance_verify(ROOT / 'experiment-manifests' / f'{reference}.json')
    import proof_ada8_t5seq12_temp16_20261205 as actual
    actual.main()


def train():
    campaign.verify_registration(check_targets=True)
    import train_ada8_t5seq12_temp16_20261205 as trainer
    manifest_path = ROOT / os.environ['PNT_MANIFEST']
    manifest = trainer.verify(manifest_path)
    Path(manifest['artifact_root']).mkdir(parents=True, exist_ok=True)
    job_id = int(os.environ['SLURM_JOB_ID'])
    end = int(os.environ['PNT_FIRST_END'])
    attempt = int(os.environ['PNT_ATTEMPT'])
    if end not in manifest['segment_ends'] or attempt not in [1, 2]:
        raise ValueError('Unregistered boundary or retry')
    if manifest['phase'] == 'full':
        # Original whole-row byte pack; no fitting and no cached predictions.
        import pickle
        import random
        import numpy as np
        import torch
        from brainncm.load_ahead_20261130 import PackedSignals
        cache = ROOT / 'artifacts/clean11k_training_input_pack_20261130'
        ready = read(cache / 'READY.json')
        producer = campaign.run(['sacct', '-M', 'htc', '-X', '-n', '-P', '-j', '9543161', '--format=JobIDRaw,State,ExitCode'])
        accounting = [line.split('|') for line in producer.splitlines() if line.split('|')[0] == '9543161']
        if len(accounting) != 1 or accounting[0][1:3] != ['COMPLETED', '0:0']:
            raise ValueError('Original training input-pack producer not COMPLETED0:0')
        if ready['status'] != 'PASSED_EXACT_TRAINING_INPUT_PACK' or sha(cache / ready['file']) != ready['file_sha256']:
            raise ValueError('Training pack bytes changed')
        parent = read(ROOT / 'campaign-status/load_ahead_20261130/registration.json')
        if (str(ready['job_id']) != '9543161' or
                ready['registration_sha256'] != sha(ROOT / 'campaign-status/load_ahead_20261130/registration.json') or
                ready['source_manifest_sha256'] != parent['scientific_manifests']['NCM-435'] or
                ready['training_signals_sha256'] != parent['training_signals_sha256'] or
                sha(Path(manifest['data_root']) / 'train/signals.json') != parent['training_signals_sha256'] or
                sha(Path(manifest['data_root']) / 'train_indices.npy') != parent['training_indices_sha256'] or
                ready['ordered_original_row_sha256'] != parent['expected_original_ordered_signal_sha256']):
            raise ValueError('Pack source/order/normalization changed')
        packed = np.load(cache / ready['file'], mmap_mode='r')
        original_rows = trainer.original.Rows

        def rng():
            return pickle.dumps((random.getstate(), np.random.get_state(), torch.get_rng_state().numpy().tobytes(),
                                 [v.cpu().numpy().tobytes() for v in torch.cuda.get_rng_state_all()]))

        def rows(folder, indices=None):
            data = original_rows(folder, indices)
            if Path(folder).name == 'train':
                before = rng()
                cold = [data[i] for i in range(min(32, len(data)))]
                data.reader.cache.clear()
                data.reader.cache_bytes = 0
                data.reader = PackedSignals(data.reader, packed)
                for index, native in enumerate(cold):
                    if not all(torch.equal(a, b) if torch.is_tensor(a) else a == b
                               for a, b in zip(native, data[index])):
                        raise ValueError('Packed/cold tensor/label/length/order mismatch')
                if rng() != before:
                    raise ValueError('Pack consumed training RNG')
                campaign.save(Path(manifest['artifact_root']) / 'pack_parity.json', {
                    'manifest_sha256': sha(manifest_path), 'registration_sha256': sha(campaign.OUT / 'registration.json'),
                    'parity_rows': len(cold), 'tensor_label_length_order_exact': True,
                    'RNG_unchanged': True, 'pack_sha256': ready['file_sha256'],
                    'producer_job': 9543161, 'producer_accounting': accounting[0]})
            return data

        trainer.original.Rows = rows
    objects = ResidentObjects(trainer.original.Rows, trainer.Models)
    trainer.original.Rows = objects.rows
    trainer.Models = objects.model
    detail = campaign.run(['scontrol', '-M', 'htc', 'show', 'job', str(job_id), '-o'])
    stamp = next(value.split('=', 1)[1] for value in detail.split() if value.startswith('EndTime='))
    deadline = datetime.datetime.fromisoformat(stamp).replace(tzinfo=datetime.timezone.utc).timestamp()
    allocations = campaign.OUT / 'allocations'
    allocations.mkdir(exist_ok=True)
    receipt_path = allocations / f'{job_id}.json'
    if receipt_path.exists():
        raise FileExistsError('Duplicate allocation writer')
    receipt = {'job_id': job_id, 'manifest_sha256': sha(manifest_path),
               'registration_sha256': sha(campaign.OUT / 'registration.json'),
               'status': 'STARTING', 'current_end': end, 'attempt': attempt,
               'last_completed_end': None, 'completed_boundaries': []}
    while True:
        receipt.update(status='TRAINING_OR_LOADING', current_end=end)
        campaign.save(receipt_path, receipt)
        sys.argv = ['registered-NCM-dual-semantic36', '--manifest', str(manifest_path), '--end-update', str(end)]
        trainer.main()
        gc.collect()
        marker = Path(manifest['artifact_root']) / (
            'result.json' if manifest['phase'] != 'full' or end == manifest['updates'] else f'SEGMENT_{end:06d}.json')
        record = read(marker)
        actual_end = record['update']
        if (record['manifest_sha256'] != sha(manifest_path) or actual_end != end or record['status'] not in
                ['PASSED', 'COMPLETED_FAILED_GATE', 'SEGMENT_COMPLETE', 'COMPLETED_FIXED40']):
            raise ValueError('Uncommitted scientific boundary')
        receipt['completed_boundaries'].append({'end': actual_end, 'marker_sha256': sha(marker)})
        receipt.update(last_completed_end=actual_end, model_constructs=objects.model_constructs,
                       dataset_constructs=objects.row_constructs)
        if manifest['phase'] != 'full' or actual_end == manifest['updates']:
            receipt.update(status='COMPLETED_STAGE', current_end=None)
            campaign.save(receipt_path, receipt)
            break
        next_end = manifest['segment_ends'][manifest['segment_ends'].index(end) + 1]
        predicted_seconds = record['runtime_seconds'] * (next_end - end) / max(1, record['updates_this_allocation'])
        if not enough_time(deadline - time.time(), predicted_seconds):
            receipt.update(status='COMPLETED_ALLOCATION_BOUNDARY', current_end=None)
            campaign.save(receipt_path, receipt)
            break
        end = next_end


if __name__ == '__main__':
    {'proof': proof, 'train': train}[os.environ['DUAL_SEMANTIC36_ACTION']]()
