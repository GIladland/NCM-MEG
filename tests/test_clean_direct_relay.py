import json
from scripts.run_clean_direct_relay import run_stages, capacity_passed
from scripts.validate_clean_direct import sha


def test_full_training_cannot_start_without_completed_capacity():
    calls = []
    status = run_stages(lambda *args: calls.append(args), lambda: False)
    assert calls == [('NCM-203', 10000)]
    assert status == 'STOPPED_UNPASSED_CAPACITY32'


def test_independent_stages_run_in_order_with_original_budgets():
    calls = []
    run_stages(lambda *args: calls.append(args), lambda: True)
    assert calls == [('NCM-203', 10000), ('NCM-204', 5000)]


def test_marker_requires_full_budget_reload_and_same_manifest(tmp_path):
    manifest = tmp_path / 'experiment-manifests/NCM-203.json'
    manifest.parent.mkdir(); manifest.write_text('{}')
    marker = tmp_path / 'artifacts/NCM-203/PASSED_FITTED.json'
    marker.parent.mkdir(parents=True)
    record = {'status': 'PASSED_FITTED', 'updates_completed': 10000,
        'checkpoint_reload_identical': True, 'manifest_sha256': sha(manifest)}
    for mutation in ({'updates_completed': 1000}, {'checkpoint_reload_identical': False},
                     {'manifest_sha256': 'wrong'}, {'status': 'COMPLETED_FAILED_GATE'}):
        marker.write_text(json.dumps({**record, **mutation}))
        assert not capacity_passed(tmp_path)
    marker.write_text(json.dumps(record)); assert capacity_passed(tmp_path)
