import json
import datetime
import pytest
from scripts import manage_clean_direct_gpus as routing


def prepare(tmp_path, monkeypatch, state='PENDING', reason='(Priority)', eligible=True):
    monkeypatch.setattr(routing, 'OUT', tmp_path)
    monkeypatch.setattr(routing, 'sha', lambda _: 'pinned')
    (tmp_path / 'gpu_routing_registration.json').write_text(json.dumps({
        'source_sha256': 'pinned', 'fast_pool_wait_seconds': 900,
        'unacceptable_start_seconds': 14400}))
    (tmp_path / 'execution.json').write_text(json.dumps({'new_jobs': [{'job_id': 10}]}))
    before = {'JobState': state, 'Partition': 'short', 'Dependency': '(null)',
        'TimeLimit': '12:00:00', 'NumCPUs': '4', 'MinMemoryNode': '32G',
        'Command': '/registered/launcher', 'StartTime': 'Unknown',
        'EligibleTime': (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1)).replace(tzinfo=None).isoformat()}
    calls = []
    def run(args):
        calls.append(args)
        return f'10|{state}|{reason}' if args[0] == 'squeue' else ''
    monkeypatch.setattr(routing, 'run', run)
    states = iter([before, {**before, 'Partition': 'interactive,short'}])
    monkeypatch.setattr(routing, 'live', lambda _: next(states))
    return calls


@pytest.mark.parametrize('state,reason', [('RUNNING', '(host)'), ('PENDING', '(Dependency)'), ('PENDING', '(JobHeldUser)')])
def test_router_cannot_touch_running_gated_or_held_jobs(tmp_path, monkeypatch, state, reason):
    calls = prepare(tmp_path, monkeypatch, state, reason)
    routing.route_once()
    assert not any(c[0] == 'scontrol' for c in calls)


def test_fallback_changes_only_pending_hardware_eligibility(tmp_path, monkeypatch):
    calls = prepare(tmp_path, monkeypatch)
    routing.route_once()
    mutations = [c for c in calls if c[0] == 'scontrol']
    assert len(mutations) == 1
    assert mutations[0][4:] == ['Partition=interactive,short', 'Features=' + routing.BROAD]
    receipt = json.loads((tmp_path / 'gpu_routing_execution.json').read_text())
    assert receipt['changes'][0]['scientific_change'] is False


def test_router_refuses_changed_source(tmp_path, monkeypatch):
    calls = prepare(tmp_path, monkeypatch)
    monkeypatch.setattr(routing, 'sha', lambda _: 'changed')
    with pytest.raises(ValueError, match='source drift'): routing.route_once()
    assert not calls
