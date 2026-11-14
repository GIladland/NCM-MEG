#!/usr/bin/env python3
"""Emit an apply_patch payload for the isolated trainer and eight registrations."""

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path('/data/engs-pnpl/glandau/BrainNCM')


def sha_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def build_trainer():
    source = (ROOT / 'scripts/train_content_word_auxiliary.py').read_text()

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'template drift: {old[:90]}')
        source = source.replace(old, new)

    replace('from validate_content_word_auxiliary import validate',
            'from validate_soft_prefix_loss_pair import validate\n'
            'from brainncm.conditioning_margin import soft_prefix_margin')
    replace('    content_head = ContentWordHead(len(vocabulary)).to(device)',
            '    content_head = ContentWordHead(len(vocabulary)).to(device)\n'
            '    content_enabled = m["objective"]["content_weight"] > 0\n'
            '    content_head.requires_grad_(content_enabled)')
    replace('    counts = {k: sum(q.numel() for q in v if q.requires_grad) for k,v in groups.items()}',
            '    if not content_enabled: groups.pop("content_head")\n'
            '    counts = {k: sum(q.numel() for q in v if q.requires_grad) for k,v in groups.items()}')
    replace('        {"params": groups["content_head"], "lr": float(m["optimizer"]["bridge_learning_rate"])},',
            '        *([{ "params": groups["content_head"], "lr": float(m["optimizer"]["bridge_learning_rate"]) }] if content_enabled else []),')
    replace('"content_word_auxiliary_weight":.20, "schema":m["wandb"]["schema"]',
            '"objective":m["objective"], "schema":m["wandb"]["schema"]')
    replace('            lexical = balanced_presence_loss(content_head(prefix), content_targets[positions].to(device), ~drop)',
            '            lexical = (balanced_presence_loss(content_head(prefix), content_targets[positions].to(device), ~drop)\n'
            '                       if content_enabled else prefix.sum() * 0)\n'
            '            margin_loss = soft_prefix_margin(net, ncm_inputs, prefix, mask, labels, drop, forward_with_soft_prefix)')
    replace('loss=code+float(m["optimizer"]["semantic_cosine_weight"])*cosine+float(m["optimizer"]["semantic_contrastive_weight"])*cont+.20*lexical',
            'loss=code+float(m["optimizer"]["semantic_cosine_weight"])*cosine+float(m["optimizer"]["semantic_contrastive_weight"])*cont+float(m["objective"]["content_weight"])*lexical+float(m["objective"]["margin_weight"])*margin_loss')
    replace('lexical_grad_seen = lexical_grad_seen or norms["content_head"] > 0',
            'lexical_grad_seen = lexical_grad_seen or norms.get("content_head", 0) > 0')
    replace('if not lexical_grad_seen: raise AssertionError("no observed lexical-head gradient")',
            'if content_enabled and not lexical_grad_seen: raise AssertionError("no observed lexical-head gradient")')
    replace('"train/content_word_presence":float(lexical),"train/epoch":epoch',
            '"train/content_word_presence":float(lexical),"train/conditioning_margin_loss":float(margin_loss),"train/epoch":epoch')
    replace('"content_word_presence":float(lexical)}',
            '"content_word_presence":float(lexical),"conditioning_margin_loss":float(margin_loss)}')
    return source.replace('Registered Sherlock-only content-word auxiliary arm;',
                          'Registered direct soft-prefix loss pair;').replace(
                              '-content-word-', '-soft-prefix-loss-')


def build_files():
    trainer = build_trainer()
    sources = [
        'scripts/train_soft_prefix_loss_pair.py', 'scripts/validate_soft_prefix_loss_pair.py',
        'scripts/prepare_soft_prefix_loss_pair.py', 'submit-jobs/soft_prefix_loss_pair.sbatch',
        'brainncm/conditioning_margin.py', 'experiment-manifests/soft_prefix_loss_pair_v1.contract.md',
    ]
    files = {'scripts/train_soft_prefix_loss_pair.py': trainer}
    for number in range(128,136):
        phase = (number - 128) % 4
        combined = number >= 132
        m = copy.deepcopy(json.loads((ROOT / f'experiment-manifests/NCM-{121+phase:03d}.json').read_text()))
        eid = f'NCM-{number:03d}'
        m.update(experiment_id=eid, campaign='soft_prefix_loss_pair_v1',
                 registration_date='2026-11-01', status='REGISTERED_PREPARED_NOT_SUBMITTED',
                 stage=m['stage'].replace('-content-word-', '-soft-prefix-loss-'),
                 artifact_root=str(REMOTE / 'artifacts' / eid),
                 question='Does matched-versus-shifted soft-prefix NLL margin improve literal content, and does adding strict-word supervision help?',
                 principal_change=('Add .20 strict-word auxiliary loss to the new identical soft-prefix margin recipe.' if combined else
                                   'Add weight.20 / gap.20 matched-versus-shifted code-NLL loss to direct soft-prefix training.'),
                 baseline=('NCM-131 same architecture, initialization, batches, optimizer and margin; NCM-124 content-only and direct epoch44 secondary.' if combined else
                           'Direct soft-prefix recipe and fixed NCM-069 epoch44 development reference.'),
                 user_authorization='2026-11-01 user requests preparation of next runs; no submission performed.',
                 comparison_manifests=['NCM-124', 'NCM-131'] if combined else ['NCM-055','NCM-069'],
                 formal_stage3_pass=False,
                 objective={'kind':'soft_prefix_likelihood_margin_with_optional_content',
                            'margin_weight':.20,'nll_gap':.20,'content_weight':.20 if combined else 0.,
                            'negative_assignment':'one_position_roll_of_non_dropped_batch_rows',
                            'margin_dropout':'NCM_eval_mode_autograd_enabled_both_branches',
                            'minimum_document_frequency':2,'head_seed':10082,'dropped_rows':'excluded'})
        m['trainable_parameters'] = ['fresh conformer','NCM-034 ADASoftPrefix bridge',
                                     'NCM-034 next-concept transformer']
        if combined: m['trainable_parameters'] += ['training-only384-to-vocabulary strict-word auxiliary head']
        # Retain all immutable data and dependency hashes, replacing only the new
        # trainer/validator binding. Historical sources stay visible as parents.
        for name in sources:
            content = files[name] if name in files else (ROOT / name).read_text()
            m['parents']['next_' + name.replace('/','_')] = {
                'path':str(REMOTE / name), 'sha256':sha_text(content), 'required_now':True}
        m['runtime_sources'] = {'trainer':'scripts/train_soft_prefix_loss_pair.py',
                                'validator':'scripts/validate_soft_prefix_loss_pair.py'}
        previous = 'NCM-046' if phase == 0 else f'NCM-{number-1:03d}'
        marker = ['READY.json','SMOKE_PASSED.json','PASSED_FITTED.json','PASSED_FITTED.json'][phase]
        required = ['PASSED','SMOKE_PASSED','PASSED_FITTED','PASSED_FITTED'][phase]
        m['runtime_prerequisite'] = {'experiment_id':previous,
                                    'marker':str(REMOTE / 'artifacts' / previous / marker),
                                    'allowed_status':[required]}
        m['prerequisites'] = {'previous_stage':copy.deepcopy(m['runtime_prerequisite'])}
        m['scheduler_segments']['max_campaign_gpus'] = 4
        m['scheduling'] = {'submitted':False, 'qos':'standard',
                           'policy':'one replacement lane after an existing current-campaign terminal endpoint; preserve cap4',
                           'requested_wall_times':{'smoke':'00:30:00','capacity4':'12:00:00','capacity32':'12:00:00','full_segment':'06:00:00'}}
        run_id = 'ncm135-soft-prefix-margin-content-s82' if combined else 'ncm131-soft-prefix-margin-s82'
        m['wandb'].update(run_id=run_id, experiment_key=run_id,
                          run_name='Sherlock | soft-prefix margin + content | seed82' if combined else
                                   'Sherlock | soft-prefix likelihood margin | seed82')
        files[f'experiment-manifests/{eid}.json'] = json.dumps(m,indent=2,sort_keys=True)+'\n'
    return files


if __name__ == '__main__':
    files = build_files()
    for name in files:
        if (ROOT / name).exists():
            raise FileExistsError(f'prepared registrations already exist: {name}')
    print('*** Begin Patch')
    for name, content in files.items():
        print('*** Add File: ' + str(ROOT / name))
        print('\n'.join('+' + line for line in content.splitlines()))
    print('*** End Patch')
