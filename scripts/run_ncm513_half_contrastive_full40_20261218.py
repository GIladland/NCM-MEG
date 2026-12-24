"""Fresh seed-82 NCM-513 ablation with both contrastive coefficients halved."""

from contextlib import contextmanager
import fcntl
import inspect
import os
from pathlib import Path
import random
import shlex
import sys

import run_ncm520_refinement_full40_20261218 as driver
from brainncm.balanced16_40_training_source_20261203 import replace_once

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[1]
STEM = 'ncm513_half_contrastive_full40_20261218'
PLAN = REPO/'experiment-plans'/f'{STEM}.json'
WORKER = SCRIPT.with_name('train_ncm520_objectives_full40_20261218.py')
ARM = 'half_contrastive'
NAME = 'PNT_NCM513_half_contrastive40'
RUN_ID = 'ncm513-full40-half-contrastive-s82-v1'


def load_plan():
    plan = driver.read(PLAN)
    assert driver.sha(SCRIPT) == plan['worker_sha256']
    for name, digest in plan['source_sha256'].items():
        assert driver.sha(REPO/name) == digest, name
    baseline = driver.read(REPO/'experiment-manifests/NCM-513.json')
    assert plan['baseline_sha256'] == driver.sha(REPO/'experiment-manifests/NCM-513.json')
    assert baseline['semantic_calibration']['sha256'] == plan['calibration_sha256']
    assert baseline['seed'] == plan['seed'] == 82
    assert baseline['conditioning_code_corruption']['probability'] == .05
    assert plan['epochs'] == 40 and plan['joint_contrastive_multiplier'] == .5
    assert list(plan['arms']) == [ARM]
    return plan


@contextmanager
def preserve_rng(torch, np):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    cpu_state, cuda_state = torch.random.get_rng_state(), torch.cuda.get_rng_state_all()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_state)


@contextmanager
def live_wandb(wandb, settings, torch, np, scratch, plan, digest, dest):
    run = None
    try:
        with preserve_rng(torch, np):
            run = wandb.init(entity='giladland-university-of-oxford', project='Principled_BrainNCM',
                             id=RUN_ID, name='11k NCM | half contrastive | fresh seed82',
                             group='11k NCM full 40 from scratch | seed82', dir=scratch,
                             resume='never', settings=settings(wandb),
                             config={'plan_sha256': digest, 'seed': 82, 'epochs': 40,
                                     'training_rows': 11092, 'validation_rows': 278, 'baseline': 'NCM-513',
                                     'joint_contrastive_multiplier': plan['joint_contrastive_multiplier']})
            run.define_metric('epoch')
            run.define_metric('validation278/*', step_metric='epoch')
            run.define_metric('train_epoch/*', step_metric='epoch')
    except Exception as error:
        print(f'W&B startup failed; committed metrics stay on ARC: {type(error).__name__}', flush=True)
        if run is not None:
            try:
                with preserve_rng(torch, np):
                    run.finish(exit_code=1)
            except Exception as finish_error:
                print(f'W&B partial run cleanup failed: {type(finish_error).__name__}', flush=True)
        run = None
    driver.write(dest/'wandb.json', {'run_id': RUN_ID, 'live_initialized': run is not None})
    try:
        yield run
    finally:
        if run is not None:
            try:
                with preserve_rng(torch, np):
                    run.finish()
            except Exception as error:
                print(f'W&B finish failed: {type(error).__name__}', flush=True)


def log_epoch(run, torch, np, metrics):
    if run is not None:
        try:
            with preserve_rng(torch, np):
                run.log(metrics)
        except Exception as error:
            print(f'W&B epoch log failed: {type(error).__name__}', flush=True)


def build_source():
    source = WORKER.read_text()
    old_archive = "ROOT / 'artifacts/NCM-520'"
    old_end = source.index('        # Upload only committed scalar rows.')
    source = source[:old_end] + "\n\nif __name__ == '__main__':\n    main()\n"
    changes = [
        ("OUT = ROOT / 'campaign-status/ncm520_objectives_full40_20261218'",
         f"OUT = ROOT / 'campaign-status/{STEM}'"),
        ("ROOT / 'experiment-manifests/NCM-520.json'", "ROOT / 'experiment-manifests/NCM-513.json'"),
        ("PARENT_SHA = 'd18c90501c1115cf53a5dc9579ddb90690baa144587d81cef5d0e26a519ab8da'",
         f"PARENT_SHA = {driver.sha(REPO/'experiment-manifests/NCM-513.json')!r}"),
        ("assert arm in objectives.ARMS and list(plan['arms']) == list(objectives.ARMS)",
         f"assert arm == {ARM!r} and list(plan['arms']) == [{ARM!r}]"),
        ('== (84, prior.ROWS, 278, 55480, 8)', '== (82, prior.ROWS, 278, 55480, 8)'),
        (old_archive, "Path(manifest['artifact_root'])"),
        ("    calibration = frozen.read(calibration_path, prior.CALIBRATION_SHA)\n"
         "    assert (calibration['manifest_sha256'], calibration['seed']) == (PARENT_SHA, 84)\n"
         "    manifest['semantic_calibration'] = {'path': str(calibration_path), 'sha256': prior.CALIBRATION_SHA}\n"
         "    manifest['semantic_coefficients'] = calibration['coefficients']",
         "    calibration = frozen.read(calibration_path, plan['calibration_sha256'])['arms']['ada_t5']\n"
         "    assert calibration['coefficients'] == manifest['semantic_coefficients']"),
        ('original.set_seed(84)', 'original.set_seed(82)'),
        ("prior.Models(manifest['family'], 84, ROOT", "prior.Models(manifest['family'], 82, ROOT"),
        ("    proof_file = calibration_path.with_name('proof.json')\n"
         "    proof = frozen.read(proof_file)\n"
         "    assert initial == proof['initial_core']",
         "    assert initial == calibration['initial_core']"),
        ('    text_ids = objectives.identities(train)\n'
         '    donor, donor_receipt = objectives.duration_donors(train, text_ids)\n'
         '    coefficients = model.semantic_coefficients\n'
         '    modified = None\n'
         "    if arm == 'lower_lexical':\n"
         '        modified = objectives.calibrate_lower_ratio(model, train, .75, asset)\n'
         "        assert initial == {key: prior.tensor_hash(getattr(model, key)) for key in initial}\n"
         "        coefficients = modified['coefficients']",
         "    coefficients = {name: value * plan['joint_contrastive_multiplier']\n"
         "                    for name, value in model.semantic_coefficients.items()}"),
        ('original.set_seed(20084)', 'original.set_seed(20082)'),
        ("'coefficients': coefficients, 'calibration': modified, 'donors': donor_receipt,",
         "'coefficients': coefficients, 'baseline_coefficients': model.semantic_coefficients,"),
        ("with tempfile.TemporaryDirectory(prefix='ncm520-full40-', dir='/tmp') as scratch:",
         "with tempfile.TemporaryDirectory(prefix='ncm513-full40-', dir='/tmp') as scratch, \\\n"
         "            live_wandb(wandb, settings, torch, prior.np, scratch, plan, digest, dest) as run:"),
        ('manual_seed(84 + epoch)', 'manual_seed(82 + epoch)'),
        ("                if arm == 'duration_negatives':\n"
         '                    context, lexical = objectives.hard_negative_losses(\n'
         '                        model, prediction, ada, targets, prior.targets_for_rows(model, train, donor[pos]),\n'
         '                        [text_ids[i] for i in pos.tolist()])\n'
         '                else:\n'
         '                    context, lexical = model.semantic_losses(prediction, ada, targets)',
         '                context, lexical = model.semantic_losses(prediction, ada, targets)'),
        ("                if arm == 'late_code_margin' and (update - 1) % 4 == 0:\n"
         '                    auxiliary = objectives.late_margin(model, train, pos, donor, signals, lengths, teacher, drop)\n'
         '                    if auxiliary is not None:\n'
         '                        penalty, gap = auxiliary\n'
         '                        total[5] += gap\n'
         "                loss = ce + coefficients['primary'] * context + coefficients['secondary'] * lexical + .15 * penalty",
         "                loss = ce + coefficients['primary'] * context + coefficients['secondary'] * lexical"),
        ("            row = {'epoch': epoch, 'update': update, 'plan_sha256': digest, 'panel': summary,",
         "            metrics['validation278/wer_matched'] = summary['wer']['matched']\n"
         "            row = {'epoch': epoch, 'update': update, 'plan_sha256': digest, 'panel': summary,"),
        ("            frozen.write(dest/f'epoch_{epoch:03d}.json', row)",
         "            frozen.write(dest/f'epoch_{epoch:03d}.json', row)\n"
         '            log_epoch(run, torch, prior.np, metrics)'),
        ("(ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('rb')",
         "(ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('r+b')"),
    ]
    for old, new in changes:
        source = replace_once(source, old, new)
    return compile(source, str(WORKER), 'exec')


def queue_after(predecessor):
    """Wait for an existing GPU job to release a slot before normal admission."""
    if not predecessor.isdecimal():
        raise ValueError('Expected a Slurm job number')
    driver.OUT.mkdir(mode=0o700, exist_ok=True)
    receipt = driver.OUT/'controller.json'
    with (driver.STATUS/'no_ada_20261111/dispatcher.lock').open('r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists() or (driver.OUT/'admission.json').exists():
            raise ValueError('A controller or GPU admission already exists for this run')
        inventory = driver.gpu_inventory(driver.ROOT, runner=driver.run)
        if predecessor not in {job for job, _ in inventory}:
            raise ValueError('The predecessor no longer occupies a project GPU slot')
        action = 'export PYTHONPATH=.:scripts; exec ' + shlex.join(['python3', str(SCRIPT), 'admit'])
        job = driver.run(['sbatch', '-M', 'htc', '--parsable', '--partition=short',
                          '--account=engs-pnpl', '--qos=standard', '--time=04:00:00', '--mem=1G',
                          f'--dependency=afterany:{predecessor}', f'--job-name={NAME}_ctl',
                          '--output=submit-jobs/%x-%j.out', '--error=submit-jobs/%x-%j.err',
                          '--wrap='+action]).split(';')[0]
        assert job.isdecimal()
        data = {'controller_job_id': job, 'afterany_gpu_job_id': predecessor, 'seed': 82,
                'plan_sha256': driver.sha(PLAN), 'wandb_run_id': RUN_ID}
        driver.write(receipt, data)
        print(data, flush=True)


def main():
    action = sys.argv[1]
    plan = load_plan()
    build_source()
    if action == 'check':
        print('Half-contrastive plan and source verified')
        return
    os.umask(0o077)
    assert Path.cwd() == driver.ROOT
    driver.SCRIPT, driver.PLAN, driver.WORKER = SCRIPT, PLAN, WORKER
    driver.OUT, driver.ARM, driver.NAME = driver.STATUS/STEM, ARM, NAME
    driver.load_plan, driver.build_source = load_plan, build_source
    submit_source = replace_once(inspect.getsource(driver.submit), "'seed': 84, 'epochs': 40",
                                 "'seed': 82, 'epochs': 40")
    exec(compile(submit_source, driver.__file__, 'exec'), vars(driver))
    if action == 'train':
        assert driver.sha(PLAN) == sys.argv[2] and plan['epochs'] == 40
        sys.argv = [str(SCRIPT), str(PLAN), sys.argv[2], ARM]
        exec(build_source(), {'__name__': '__main__', '__file__': str(SCRIPT),
                              'live_wandb': live_wandb, 'log_epoch': log_epoch})
    elif action == 'compare':
        driver.report(sys.argv[2])
    elif action == 'admit':
        driver.admit()
    elif action == 'queue-after':
        queue_after(sys.argv[2])
    else:
        raise ValueError(f'Unknown action {action!r}')


if __name__ == '__main__':
    main()
