#!/usr/bin/env python3
"""Resource-only fallback: append all new work to the existing205 lane."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from submit_joint_lexical import live, save
from validate_clean_direct import sha
from validate_collapse_day import OUT, registration
from supervise_registered_overnight import job_states


def predecessor():
    try:
        d = live(9288737)
        if d['JobState'] in {'PENDING', 'RUNNING'}:
            return d
    except subprocess.CalledProcessError:
        pass
    accounting = job_states([9288737]).get(9288737, {})
    if accounting.get('state') != 'COMPLETED' or accounting.get('exit_code') != '0:0':
        raise ValueError('Resource predecessor205 not live or confirmed completed; inspect accounting')
    return {'JobState': 'COMPLETED', 'resource_predecessor_fulfilled': True, 'accounting': accounting}


def build_source():
    s = (ROOT / 'scripts/submit_collapse_day.py').read_text()
    begin = s.index('    old200 = live(9291418)')
    end = s.index('    before = graph()', begin)
    s = s[:begin] + "    extension = resource_predecessor()\n    old200 = {'status': 'UNMODIFIED_BY_SERIAL_RESOURCE_AMENDMENT'}\n" + s[end:]
    s = s.replace("        run(['scontrol', '--clusters=htc', 'hold', '9291418'])\n", '')
    old = '            tail = pair(number, endpoint, wall, [tail] if tail else [])'
    new = "            tail = pair(number, endpoint, wall, [tail] if tail else ([9288737] if extension['JobState'] != 'COMPLETED' else []))"
    if s.count(old) != 1:
        raise ValueError('Serial initial-lane integration changed')
    s = s.replace(old, new)
    begin = s.index('        # Add a resource wait;')
    end = s.index('        for number, endpoint, wall in remaining:', begin)
    s = s[:begin] + '        deps = [tail]\n' + s[end:]
    s = s.replace("        run(['scontrol', '--clusters=htc', 'release', '9291418'])\n", '')
    if 'JobId=9291418' in s or "'hold', '9291418'" in s or "'release', '9291418'" in s:
        raise ValueError('Existing model mutation remains')
    compile(s, 'collapse_day_serial_resource_amendment', 'exec')
    return s


def main():
    r = registration()
    check = json.loads((OUT / 'arc_cpu_check.json').read_text())
    if check['status'] != 'PASSED':
        raise ValueError('ARC CPU numerical checks not passed')
    path = OUT / 'serial_resource_amendment.json'
    d = {'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorization': 'Current user-authorized experiments; resource-only fallback while ARC login access is intermittent.',
        'original_operator_sha256': sha(ROOT / 'scripts/submit_collapse_day.py'),
        'new_operator_sha256': sha(__file__), 'scientific_manifest_sha256': r['manifest_sha256'],
        'change': 'Append all new stages serially after205 tail9288737; if purged require accountingCOMPLETED0:0 and treat resource wait as fulfilled. No200 hold, rewire or release.',
        'scientific_changes': 0, 'existing_model_job_mutations': 0, 'max_gpu_graph_width': 4,
        'budgets_gates_and_independent_initialization_unchanged': True, 'final_test_opened': False}
    if path.exists():
        prior = json.loads(path.read_text())
        if prior['new_operator_sha256'] != d['new_operator_sha256']:
            raise ValueError('Resource amendment source changed')
    else:
        save(path, d)
    ns = {'__name__': 'collapse_day_serial_operator', '__file__': str(__file__), 'resource_predecessor': predecessor}
    exec(compile(build_source(), 'collapse_day_serial_resource_amendment', 'exec'), ns)
    ns['main']()


if __name__ == '__main__':
    if '--build-only' in sys.argv:
        build_source(); print('VALID source-preserving serial resource fallback')
    else:
        main()
