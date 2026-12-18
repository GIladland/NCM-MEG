"""One-factor coarse-refinement weighting run on the original 11k split."""
import fcntl
import os
from pathlib import Path
import shlex
import shutil
import sys
import time

from admit_glance_sherlock_proof_20261217 import ROOT, STATUS, read, run, sha, write
from admit_ncm520_objectives_full40_20261218 import PYTHON, WORKER, comparison, metric_row
from brainncm.balanced16_40_training_source_20261203 import replace_once
from brainncm.slurm_inventory_20261201 import gpu_inventory

SCRIPT = Path(__file__).resolve()
PLAN = ROOT/'experiment-plans/ncm520_refinement_full40_20261218.json'
OUT = STATUS/'ncm520_refinement_full40_20261218'
ARM = 'refinement_coarse'
NAME = 'PNT_NCM520_refinement40'


def load_plan():
    plan = read(PLAN)
    assert sha(SCRIPT) == plan['worker_sha256'] and sha(WORKER) == plan['base_worker_sha256']
    assert list(plan['arms']) == [ARM]
    multipliers = plan['code_position_multipliers']
    assert multipliers == [1.5]*3 + [1.]*3 + [.75]*3
    return plan


def build_source():
    source = WORKER.read_text()
    changes = [
        ("OUT = ROOT / 'campaign-status/ncm520_objectives_full40_20261218'",
         "OUT = ROOT / 'campaign-status/ncm520_refinement_full40_20261218'"),
        ("assert arm in objectives.ARMS and list(plan['arms']) == list(objectives.ARMS)",
         f"assert arm == {ARM!r} and list(plan['arms']) == [{ARM!r}]"),
        ("""    text_ids = objectives.identities(train)
    donor, donor_receipt = objectives.duration_donors(train, text_ids)""",
         """    widths = torch.tensor(prior.LEVELS, device=model.device, dtype=torch.float32)
    level_weights = widths * widths.new_tensor(plan['code_position_multipliers'])
    level_weights /= level_weights.sum()"""),
        ("'calibration': modified, 'donors': donor_receipt,",
         "'calibration': modified, 'normalized_level_weights': level_weights.tolist(),"),
        ("                ce = model.aggregate_nll(nll, counts)",
         "                ce = (nll * level_weights).sum(dim=1).mean()"),
        ("""                if arm == 'duration_negatives':
                    context, lexical = objectives.hard_negative_losses(
                        model, prediction, ada, targets, prior.targets_for_rows(model, train, donor[pos]),
                        [text_ids[i] for i in pos.tolist()])
                else:
                    context, lexical = model.semantic_losses(prediction, ada, targets)""",
         """                context, lexical = model.semantic_losses(prediction, ada, targets)"""),
        ("""                if arm == 'late_code_margin' and (update - 1) % 4 == 0:
                    auxiliary = objectives.late_margin(model, train, pos, donor, signals, lengths, teacher, drop)
                    if auxiliary is not None:
                        penalty, gap = auxiliary
                        total[5] += gap
                loss = ce + coefficients['primary'] * context + coefficients['secondary'] * lexical + .15 * penalty""",
         """                loss = ce + coefficients['primary'] * context + coefficients['secondary'] * lexical"""),
        ("(ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('rb')",
         "(ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('r+b')"),
    ]
    for old, new in changes:
        source = replace_once(source, old, new)
    return compile(source, str(WORKER), 'exec')


def train(identity):
    assert sha(PLAN) == identity
    load_plan()
    sys.argv = [str(SCRIPT), str(PLAN), identity, ARM]
    exec(build_source(), {'__name__': '__main__', '__file__': str(SCRIPT)})


def admit():
    plan = load_plan()
    build_source()
    OUT.mkdir(mode=0o700, exist_ok=True)
    receipt = OUT/'admission.json'
    deadline = time.monotonic() + (3.75*3600 if 'SLURM_JOB_ID' in os.environ else 0)
    while True:
        with (STATUS/'no_ada_20261111/dispatcher.lock').open('r+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if receipt.exists():
                print(read(receipt), flush=True)
                return
            inventory = gpu_inventory(ROOT, runner=run)
            assert all(name != NAME for _, name in inventory)
            if len(inventory) < 4 and shutil.disk_usage(ROOT).free >= plan['minimum_free_bytes']+32*2**20:
                print(submit(receipt, inventory), flush=True)
                return
        if time.monotonic() >= deadline:
            raise RuntimeError('No eligible GPU slot or metrics storage')
        time.sleep(60)


def submit(receipt, inventory):
    identity = sha(PLAN)
    wrapper = ('export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 '
               'CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=.:scripts:vendor/ncm '
               'HF_HOME=artifacts/huggingface-cache XDG_CACHE_HOME=artifacts/runtime-cache '
               'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; exec ' +
               shlex.join([PYTHON, str(SCRIPT), 'train', identity]))
    job = run(['sbatch', '-M','htc','--hold','--parsable','--partition=short','--account=engs-pnpl','--qos=standard',
               '--gres=gpu:l40s:1','--constraint=gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
               '--cpus-per-task=4','--mem=48G','--time=09:00:00','--no-requeue',
               f'--job-name={NAME}','--output=submit-jobs/%x-%j.out','--error=submit-jobs/%x-%j.err',
               '--wrap='+wrapper]).split(';')[0]
    assert job.isdecimal()
    try:
        detail = run(['scontrol','-M','htc','show','job',job,'-o'])
        assert all(val in detail for val in ('Reason=JobHeldUser', f'WorkDir={ROOT}', 'QOS=standard', 'TresPerNode=gpu:l40s:1'))
        assert len(gpu_inventory(ROOT, runner=run)) <= 4
        command = 'export PYTHONPATH=.:scripts; exec ' + shlex.join(['python3', str(SCRIPT), 'compare', job])
        callback = run(['sbatch','-M','htc','--parsable','--partition=short','--account=engs-pnpl','--qos=standard',
                        '--mem=1G','--time=00:15:00',f'--dependency=afterany:{job}',
                        '--job-name=PNT_NCM520_refinement_report','--output=submit-jobs/%x-%j.out',
                        '--error=submit-jobs/%x-%j.err','--wrap='+command]).split(';')[0]
        assert callback.isdecimal()
        result = {'job_id': job, 'report_job_id': callback, 'plan_sha256': identity,
                  'seed': 84, 'epochs': 40, 'project_GPU_requests_before': inventory}
        run(['scontrol','-M','htc','release',job])
        write(receipt, result)
        return result
    except Exception:
        current = run(['squeue','-M','htc','-h','-j',job,'-o','%i|%j|%T|%R'])
        if current == f'{job}|{NAME}|PENDING|(JobHeldUser)':
            run(['scancel','-M','htc','-t','PENDING','-n',NAME,job])
        raise


def report(job):
    plan = load_plan()
    identity = sha(PLAN)
    assert read(OUT/'admission.json')['job_id'] == job
    folder = OUT/ARM
    completion = folder/'completion.json'
    acct = run(['sacct','-M','htc','-X','-j',job,'-nP','-o','JobIDRaw,State,ExitCode'])
    data = {'job_id': job, 'accounting': acct, 'completed_epochs': len(list(folder.glob('epoch_*.json')))}
    if completion.is_file():
        terminal = read(completion)
        assert (terminal['plan_sha256'], terminal['epochs'], terminal['updates']) == (identity, 40, 55480)
        data.update(terminal)
        rows, baseline = [], []
        for e in range(1,41):
            row = read(folder/f'epoch_{e:03d}.json')
            assert (row['epoch'], row['plan_sha256'], row['panel']['rows']) == (e, identity, 278)
            for table, scores, margin in ((rows, row['panel'], row['content_margin']),
                                          (baseline, row['baseline_same_epoch'], row['baseline_content_margin'])):
                table.append(metric_row(e, scores['content_f1'], scores['all_word_f1']['matched'],
                                        scores['wer']['matched'], margin))
        data.update(refinement=comparison(rows), original=comparison(baseline), baseline=plan['baseline'])
    write(OUT/'comparison.json', data)
    print(data, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    assert ROOT.cwd() == ROOT
    action = sys.argv[1]
    if action == 'train':
        train(sys.argv[2])
    elif action == 'compare':
        report(sys.argv[2])
    else:
        assert action == 'admit'
        admit()
