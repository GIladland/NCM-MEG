#!/usr/bin/env python3
"""Read-only dependency plan for the prepared loss pair; never submits jobs."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from validate_soft_prefix_loss_pair import validate, sha


def plan(lane_after_job=None):
    for number in range(128,136):
        validate(ROOT / f'experiment-manifests/NCM-{number:03d}.json',
                 pending=True, local_sources_only=True)
    sequence = [(n,None) for n in [128,132,129,133,130,134]]
    for end in range(5000,60001,5000):
        sequence.extend([(131,end),(135,end)])
    previous_in_arm = {}
    previous_in_lane = None
    rows = []
    for number, end in sequence:
        combined = number >= 132
        arm = 'margin_content' if combined else 'margin'
        phase = (number - 128) % 4
        key = f'NCM-{number:03d}' + (f'-u{end:06d}' if end else '')
        dependency = []
        own = previous_in_arm.get(arm)
        if own:
            dependency.append({'kind':'afterok', 'step':own})
        if previous_in_lane and previous_in_lane != own:
            dependency.append({'kind':'afterany','step':previous_in_lane})
        if previous_in_lane is None and lane_after_job:
            dependency.append({'kind':'afterany','existing_job_id':lane_after_job})
        wall_time = ['00:30:00','12:00:00','12:00:00','06:00:00'][phase]
        rows.append({'key':key, 'experiment_id':f'NCM-{number:03d}',
                     'phase':['smoke','capacity4','capacity32','full'][phase],
                     'target_update':end or [2,5000,10000,60000][phase],
                     'wall_time':wall_time, 'dependencies':dependency,
                     'manifest_sha256':sha(ROOT/f'experiment-manifests/NCM-{number:03d}.json'),
                     'launcher':'submit-jobs/soft_prefix_loss_pair.sbatch',
                     'environment':{'NCM_LOSS_ID':f'NCM-{number:03d}',
                                    'NCM_LOSS_END_UPDATE':str(end) if end else ''}})
        previous_in_arm[arm] = key
        previous_in_lane = key
    return {'status':'PREPARED_NOT_SUBMITTED','jobs':rows,
            'optimizer_updates_per_arm':75002, 'total_optimizer_updates':150004,
            'additional_gpu_lanes':1, 'campaign_cap':4, 'qos':'standard',
            'submission_ready':False,
            'remaining_before_submission':[
                'Choose and verify an existing current-campaign terminal job as the released lane.',
                'Sync only the new isolated sources and manifests; run full remote pending data/source preflights.',
                'Record actual held job IDs and dependencies before releasing the one-lane chain.'
            ],
            'protected_test_opened':False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lane-after-job', type=int)
    args = parser.parse_args()
    print(json.dumps(plan(args.lane_after_job), indent=2, sort_keys=True))
