"""Explicit decode-profile overlay; the scientific training sources stay fixed."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'campaign-status/native_only_20261115'
POLICY = 'experiment-plans/native_only_decoding_v1.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_registration(root=ROOT):
    path = root / 'campaign-status/native_only_20261115/registration.json'
    registration = json.loads(path.read_text())
    for rel, expected in registration['sources'].items():
        if digest(root / rel) != expected:
            raise ValueError('Native-only execution source drift: ' + rel)
    for eid, expected in registration['preserved_scientific_manifest_sha256'].items():
        if digest(root / f'experiment-manifests/{eid}.json') != expected:
            raise ValueError('Original scientific manifest drift: ' + eid)
    registration['_registration_sha256'] = digest(path)
    return registration


def amendment(registration):
    return {'schema': 'native_only_execution_v1', 'policy': POLICY,
        'policy_sha256': registration['sources'][POLICY],
        'execution_registration_sha256': registration['_registration_sha256'],
        'effective_profiles': ['native'],
        'fitted_profile_gate': 'USER_AMENDED_NATIVE_ONLY_SAME_NUMERIC_THRESHOLDS',
        'scientific_training_unchanged': True}


def effective_manifest(manifest, registration):
    policy = json.loads((ROOT / POLICY).read_text())
    if manifest['family'] not in policy['active_families']:
        raise ValueError('Native-only transition does not authorize another family')
    if manifest['seed'] != 82 or 'native' not in manifest['profiles']:
        raise ValueError('Wrong seed or missing native profile')
    result = copy.deepcopy(manifest)
    result['profiles'] = ['native']
    result['native_only_execution_amendment'] = amendment(registration)
    return result


def annotate(payload, path, artifact_root, registration):
    path, artifact_root = Path(path).resolve(), Path(artifact_root).resolve()
    if artifact_root in path.parents and isinstance(payload, dict):
        return {**payload, 'native_only_execution_amendment': amendment(registration)}
    return payload
