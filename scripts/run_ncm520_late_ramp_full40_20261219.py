"""Train one fresh 11k NCM cell on late-ramp logits and score both decode modes."""

import os
from pathlib import Path
import sys

from brainncm.balanced16_40_training_source_20261203 import replace_once


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
STEM = 'ncm520_late_ramp_full40_20261219'
ARM = 'late_ramp_training'
PLAN = ROOT / 'experiment-plans' / f'{STEM}.json'
WORKER = SCRIPT.with_name('train_ncm520_objectives_full40_20261218.py')


def load_plan():
    import hashlib
    import json

    plan = json.loads(PLAN.read_bytes())
    for name, expected in {**plan['source_sha256'], str(SCRIPT.relative_to(ROOT)): plan['worker_sha256']}.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    assert list(plan['arms']) == [ARM] and plan['ramp'] == [index / 8 for index in range(9)]
    assert plan['seed'] == 84 and plan['epochs'] == 40
    return plan


def build_source():
    source = WORKER.read_text()
    changes = [
        ("OUT = ROOT / 'campaign-status/ncm520_objectives_full40_20261218'",
         f"OUT = ROOT / 'campaign-status/{STEM}'"),
        ('assert arm in objectives.ARMS and list(plan[\'arms\']) == list(objectives.ARMS)',
         f"assert arm == {ARM!r} and list(plan['arms']) == [{ARM!r}]"),
        ("    text_ids = objectives.identities(train)\n"
         "    donor, donor_receipt = objectives.duration_donors(train, text_ids)", ''),
        ("'calibration': modified, 'donors': donor_receipt,", "'calibration': modified, 'late_ramp': plan['ramp'],"),
        ('                logits, _ = model.logits(prediction, teacher, dropout_mask=drop)',
         '                logits = late_ramp_logits(model, prediction, teacher, drop)'),
        ("                if arm == 'duration_negatives':\n"
         "                    context, lexical = objectives.hard_negative_losses(\n"
         "                        model, prediction, ada, targets, prior.targets_for_rows(model, train, donor[pos]),\n"
         "                        [text_ids[i] for i in pos.tolist()])\n"
         "                else:\n"
         "                    context, lexical = model.semantic_losses(prediction, ada, targets)",
         '                context, lexical = model.semantic_losses(prediction, ada, targets)'),
        ("                if arm == 'late_code_margin' and (update - 1) % 4 == 0:\n"
         "                    auxiliary = objectives.late_margin(model, train, pos, donor, signals, lengths, teacher, drop)\n"
         "                    if auxiliary is not None:\n"
         "                        penalty, gap = auxiliary\n"
         "                        total[5] += gap\n"
         "                loss = ce + coefficients['primary'] * context + coefficients['secondary'] * lexical + .15 * penalty",
         "                loss = ce + coefficients['primary'] * context + coefficients['secondary'] * lexical"),
        ('            panel = score(model, train, dev, maps, frequency)',
         '            panel, guided = score_both(model, train, dev, maps, frequency)'),
        ('            metrics = telemetry_row(panel, epoch, update)',
         "            metrics = telemetry_row(panel, epoch, update)\n"
         "            guided_summary = frozen.summarize(guided)\n"
         "            metrics.update({key.replace('validation278/', 'validation278_late_ramp/', 1): value\n"
         "                            for key, value in telemetry_row(guided, epoch, update).items()\n"
         "                            if key.startswith('validation278/')})\n"
         "            metrics['validation278_late_ramp/f1_content_uplift_vs_duration_matched'] = (\n"
         "                guided_summary['content_f1']['matched'] - guided_summary['content_f1']['duration_matched'])"),
        ("'baseline_same_epoch': baseline, 'content_margin': panel['margin'],",
         "'baseline_same_epoch': baseline, 'content_margin': panel['margin'],\n"
         "                   'late_ramp_panel': guided_summary,\n"
         "                   'late_ramp_content_margin': guided['margin'],\n"
         "                   'collapse': panel['collapse_diagnostics']['matched'],\n"
         "                   'late_ramp_collapse': guided['collapse_diagnostics']['matched'],"),
        ("(ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('rb')",
         "(ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('r+b')"),
        ("            run.define_metric('validation278/*', step_metric='epoch')",
         "            run.define_metric('validation278/*', step_metric='epoch')\n"
         "            run.define_metric('validation278_late_ramp/*', step_metric='epoch')"),
    ]
    for old, new in changes:
        source = replace_once(source, old, new)
    return compile(source, str(WORKER), 'exec')


def score_both(model, train, dev, maps, frequency):
    import torch
    from torch.utils.data import DataLoader
    from brainncm.late_ramp_training_20261219 import decode_late_ramp
    from train_ncm520_meg_objective_pilot_20261217 import frozen, prior

    def predict(data):
        loader = DataLoader(data, batch_size=prior.BATCH, collate_fn=prior.collate)
        return torch.cat([model.predict(signals, lengths).cpu() for signals, _, _, lengths in loader])

    with prior.evaluation(model.modules):
        predictions, mean_prediction = predict(dev), predict(train).mean(0, keepdim=True)
        absent = model.generate(predictions[:1], force_null=True)[0]
        panels = []
        for generate in (model.generate, lambda values: decode_late_ramp(model, values)):
            matched = [text for chunk in predictions.split(prior.BATCH) for text in generate(chunk)]
            outputs = {'matched': matched, 'absent': [absent] * len(dev),
                       'mean_prediction': generate(mean_prediction) * len(dev), 'frequency_prior': [frequency] * len(dev)}
            outputs.update({name: [matched[i] for i in maps[name]]
                            for name in ('circular', 'shuffled', 'duration_matched')})
            panels.append(frozen.score_outputs(outputs, dev.sentences, dev.groups))
    return panels


def main():
    plan = load_plan()
    source = build_source()
    action = sys.argv[1]
    if action == 'check':
        print('Verified late-ramp registration and composed training worker')
        return
    import run_ncm520_refinement_full40_20261218 as driver

    os.umask(0o077)
    assert Path.cwd() == driver.ROOT
    driver.SCRIPT, driver.PLAN, driver.WORKER = SCRIPT, PLAN, WORKER
    driver.OUT, driver.ARM, driver.NAME = driver.STATUS / STEM, ARM, 'PNT_NCM520_late_ramp40'
    driver.build_source = build_source
    if action == 'train':
        from brainncm.late_ramp_training_20261219 import late_ramp_logits

        assert driver.sha(PLAN) == sys.argv[2]
        sys.argv = [str(SCRIPT), str(PLAN), sys.argv[2], ARM]
        exec(source, {'__name__': '__main__', '__file__': str(SCRIPT),
                      'late_ramp_logits': late_ramp_logits, 'score_both': score_both})
    elif action == 'compare':
        driver.load_plan = load_plan
        driver.report(sys.argv[2])
    else:
        assert action == 'admit'
        driver.load_plan = lambda: {**plan, 'minimum_free_bytes': plan['minimum_free_bytes'] + plan['selected_checkpoint_budget_bytes']}
        driver.admit()


if __name__ == '__main__':
    main()
