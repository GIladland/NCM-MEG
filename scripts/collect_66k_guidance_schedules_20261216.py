"""Collect the aggregate from the exact ARC guidance sweep after completion."""
import json
from pathlib import Path
import subprocess
import time

OUT = Path(__file__).resolve().parents[1] / 'campaign-status/66k_guidance_schedules_20261216'
ARC_OUT = '/data/engs-pnpl/glandau/BrainNCM/campaign-status/66k_guidance_schedules_20261216'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'arc']


def save(name, result):
    destination = OUT / name
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(destination)


def main():
    submission = json.loads((OUT / 'submission.json').read_text())
    job = submission['job_id']
    assert job.isdecimal()
    expires = time.monotonic() + 48 * 3600
    while time.monotonic() < expires:
        try:
            accounting = subprocess.check_output(
                [*SSH, f'sacct -M htc -X -j {job} -n -P -o JobIDRaw,State,ExitCode'],
                text=True, timeout=30,
            )
            for row in accounting.splitlines():
                job_id, state, exit_code = row.strip().split('|')
                if job_id == job:
                    break
            else:
                time.sleep(120)
                continue
            save('latest.json', {'job_id': job, 'state': state, 'exit_code': exit_code})
            if (state, exit_code) == ('COMPLETED', '0:0'):
                raw = subprocess.check_output([*SSH, f'cat {ARC_OUT}/aggregate.json'], timeout=30)
                result = json.loads(raw)
                assert result['job_id'] == job and result['script_sha256'] == submission['script_sha256']
                assert result['status'] == 'COMPLETED_FIXED_DEVELOPMENT_GUIDANCE_SWEEP'
                assert result['rows'] == result['native_archived_replay_rows'] == 1026
                assert result['optimizer_updates'] == 0
                assert len(result['schedules']) == 4
                assert all(len(item['levels']) == 9 for item in result['schedules'].values())
                save('aggregate.json', result)
                return
            if state.split()[0].rstrip('+') in {
                'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED',
            }:
                return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            print(error, flush=True)
        time.sleep(120)


if __name__ == '__main__':
    main()
