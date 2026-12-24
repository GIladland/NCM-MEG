"""Run the seed-84 NCM corruption ablation under the existing ARC admission rules."""

import os
from pathlib import Path
import sys

import run_ncm520_refinement_full40_20261218 as driver
from brainncm.balanced16_40_training_source_20261203 import replace_once


SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[1]
STEM = 'ncm520_zero_corruption_full40_20261218'
PLAN = REPO / 'experiment-plans' / f'{STEM}.json'
WORKER = SCRIPT.with_name('train_ncm520_objectives_full40_20261218.py')
ARM = 'zero_code_corruption'


def load_plan():
    plan = driver.read(PLAN)
    for name, digest in plan['source_sha256'].items():
        assert driver.sha(REPO / name) == digest, name
    assert driver.sha(SCRIPT) == plan['worker_sha256']
    baseline = driver.read(REPO / 'experiment-manifests/NCM-520.json')
    assert baseline['conditioning_code_corruption']['probability'] == plan['baseline_probability'] == .05
    assert plan['probability'] == 0 and list(plan['arms']) == [ARM]
    return plan


def clean_conditioning(labels, codebook_sizes, probability):
    from brainncm.conditioning_code_corruption import corrupt_conditioning_codes

    assert probability == .05
    # Advance the same device RNG calls as p05, then pass the clean IDs to the decoder.
    _, telemetry = corrupt_conditioning_codes(labels, codebook_sizes, probability)
    return labels, dict.fromkeys(telemetry, 0.)


def training_model(base_model):
    from brainncm.conditioning_code_corruption import corrupt_conditioning_codes
    from brainncm.future_o768_combined_runtime_20261124 import batched_corruption_models

    return batched_corruption_models(base_model, corrupt_conditioning_codes, clean_conditioning)


def build_source():
    source = WORKER.read_text()
    changes = [
        ("OUT = ROOT / 'campaign-status/ncm520_objectives_full40_20261218'",
         f"OUT = ROOT / 'campaign-status/{STEM}'"),
        ("assert arm in objectives.ARMS and list(plan['arms']) == list(objectives.ARMS)",
         f"assert arm == {ARM!r} and list(plan['arms']) == [{ARM!r}]"),
        ('model = prior.Models(manifest[', 'model = training_model(prior.Models)(manifest['),
        ('    text_ids = objectives.identities(train)\n'
         '    donor, donor_receipt = objectives.duration_donors(train, text_ids)\n'
         '    coefficients = model.semantic_coefficients\n'
         '    modified = None\n'
         "    if arm == 'lower_lexical':\n"
         '        modified = objectives.calibrate_lower_ratio(model, train, .75, asset)\n'
         "        assert initial == {key: prior.tensor_hash(getattr(model, key)) for key in initial}\n"
         "        coefficients = modified['coefficients']",
         '    coefficients = model.semantic_coefficients'),
        ("'coefficients': coefficients, 'calibration': modified, 'donors': donor_receipt,",
         "'coefficients': coefficients, 'conditioning_code_corruption_probability': 0.,"),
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
        ('                nll, counts = model.nll(logits, teacher)',
         '                assert model.corruption_telemetry and not any(model.corruption_telemetry.values())\n'
         '                nll, counts = model.nll(logits, teacher)'),
        ("            row = {'epoch': epoch, 'update': update, 'plan_sha256': digest, 'panel': summary,",
         "            metrics['train_epoch/conditioning_code_corruption_fraction'] = 0.\n"
         "            row = {'epoch': epoch, 'update': update, 'plan_sha256': digest, 'panel': summary,\n"
         "                   'collapse': panel['collapse_diagnostics']['matched'],\n"
         "                   'baseline_collapse': baseline_panels[epoch - 1]['collapse_diagnostics']['matched'],"),
        ("(ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('rb')",
         "(ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('r+b')"),
        ("'validation_rows': 278, 'baseline': 'NCM-520'}) as run:",
         "'validation_rows': 278, 'baseline': 'NCM-520', 'conditioning_code_corruption_probability': 0.}) as run:"),
    ]
    for old, new in changes:
        source = replace_once(source, old, new)
    return compile(source, str(WORKER), 'exec')


def main():
    action = sys.argv[1]
    plan = load_plan()
    if action == 'check':
        build_source()
        print('Zero-corruption plan and training source verified')
        return
    os.umask(0o077)
    assert Path.cwd() == driver.ROOT
    driver.SCRIPT, driver.PLAN, driver.WORKER = SCRIPT, PLAN, WORKER
    driver.OUT, driver.ARM = driver.STATUS / STEM, ARM
    driver.NAME = 'PNT_NCM520_zero_corruption40'
    driver.load_plan, driver.build_source = load_plan, build_source
    if action == 'train':
        assert driver.sha(PLAN) == sys.argv[2] and plan['epochs'] == 40
        sys.argv = [str(SCRIPT), str(PLAN), sys.argv[2], ARM]
        exec(build_source(), {'__name__': '__main__', '__file__': str(SCRIPT),
                              'training_model': training_model})
    elif action == 'compare':
        driver.report(sys.argv[2])
    elif action == 'admit':
        driver.admit()
    else:
        raise ValueError(f'Unknown action {action!r}')


if __name__ == '__main__':
    main()
