"""Re-admit the first Armeni fold with its verified source-only normalizer digest."""
from pathlib import Path
import sys

import prove_armeni_loso_ncm_20261216 as proof
import train_armeni_loso_first_fold_20261216 as full
from monitor_epoch30_code_corruption import TERMINAL, account
from register_code_corruption import read, sha

ROOT = proof.ROOT
ORIGINAL_PROOF = proof.OUT
ORIGINAL_TRAIN = full.OUT
NORMALIZER = ROOT / 'campaign-status/armeni_loso_source_moments_20261211/held_003_normalizer.json'
VERIFIED_SHA = '6c711e499f448d14146dbfd0fe2074888c2fd1ad0b40ddc21ec35f1804b70d23'
PROOF_BATCH = ROOT / 'submit-jobs/armeni_loso_hash_recovery_proof_20261216.sbatch'
TRAIN_BATCH = ROOT / 'submit-jobs/armeni_loso_hash_recovery_train_20261216.sbatch'
RECOVERY_PROOF = ROOT / 'campaign-status/armeni_loso_ncm_proof_hash_recovery_20261216'
RECOVERY_TRAIN = ROOT / 'campaign-status/armeni_loso_ncm_train003_hash_recovery_20261216'
FAILED_PROOF = 9693193


def verify_normalizer():
    receipt = read(NORMALIZER.parent / 'completion.json')
    assert receipt['normalizer_fold_files']['003'] == VERIFIED_SHA == sha(NORMALIZER)
    value = read(NORMALIZER)
    assert value['held_subject'] == '003' and tuple(value['source_subjects']) == proof.SOURCE
    assert value['folds_sha256'] == proof.FOLD_SHA and value['fitting_role'] == 'training'


def bind():
    verify_normalizer()
    assert proof.NORM_SHA != VERIFIED_SHA and len(proof.NORM_SHA) == len(VERIFIED_SHA)
    assert sum(a != b for a, b in zip(proof.NORM_SHA, VERIFIED_SHA)) == 1
    proof.NORM_SHA = VERIFIED_SHA
    proof.OUT, proof.BATCH = RECOVERY_PROOF, PROOF_BATCH
    full.OUT, full.BATCH, full.PROOF_DIR = RECOVERY_TRAIN, TRAIN_BATCH, RECOVERY_PROOF
    full.REG, full.STATE, full.MAN = (RECOVERY_TRAIN / f'{key}.json'
                                      for key in ('registration', 'state', 'manifest'))
    base_binding, base_files = proof.bindings, full.files
    extras = {str(path): sha(path) for path in (Path(__file__).resolve(), PROOF_BATCH, TRAIN_BATCH, NORMALIZER)}
    proof.bindings = lambda: {**base_binding(), **extras}
    full.files = lambda: {**base_files(), **extras}
    original_receipt = full.proof_receipt

    def require_proof():
        path = original_receipt()
        assert read(path.parent / 'registration.json')['normalizer_sha256'] == VERIFIED_SHA
        return path

    full.proof_receipt = require_proof


def activate():
    failed = read(ORIGINAL_PROOF / 'admission.json')
    assert failed['job_id'] == FAILED_PROOF and account(FAILED_PROOF) == ('FAILED', '1:0')
    assert not (ORIGINAL_PROOF / str(FAILED_PROOF) / 'proof.json').exists()
    state = read(ORIGINAL_TRAIN / 'state.json')
    assert state['status'] == 'STOPPED_EXECUTION_FAILURE' and not state['jobs'] and state['update'] == 0
    assert all(account(job)[0] in TERMINAL for job in state['controllers'])
    assert not full.DEST.exists()
    message = (ROOT / 'submit-jobs' / f'PNT_armeni_loso_ncm_proof-{FAILED_PROOF}.err').read_text()
    assert 'Changed receipt: held_003_normalizer.json' in message
    proof.submit()
    full.arm()


if __name__ == '__main__':
    action = sys.argv[1]
    bind()
    if action == 'activate':
        activate()
    elif action == 'proof':
        proof.main()
    elif action == 'watch':
        full.watch()
    elif action == 'train':
        full.train(int(sys.argv[2]))
    else:
        raise ValueError('Unregistered recovery action')
