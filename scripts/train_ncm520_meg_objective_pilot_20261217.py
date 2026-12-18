"""Three one-factor follow-ups using the original NCM-520 warm-start protocol."""
from collections import defaultdict
import hashlib
import inspect
import math
import os
import unicodedata

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import train_ncm520_loss_weight_pilot_20261217 as prior
from brainncm.balanced16_40_training_source_20261203 import replace_once
from train_dataset_indicator import contrastive

ROOT, frozen = prior.ROOT, prior.frozen
OUT = ROOT / 'campaign-status/ncm520_meg_objective_pilot_20261217'
PREVIOUS = ROOT / 'campaign-status/ncm520_loss_weight_pilot_20261217/aggregate.json'
PREVIOUS_SHA = '02440122829ae6cad86e4ae3f44603e69f3c70f87d4c53bd9d658e5e551606f0'
OLD_WORKER_SHA = '67e66d24015addef2a6dc6c964ea0972db23a0c00a80b16763d0e4f6cc3c5cd3'
ROWS, BATCH, STEPS = prior.ROWS, prior.BATCH, prior.STEPS
ARMS = ('lower_lexical', 'duration_negatives', 'late_code_margin')


def identities(train):
    return [' '.join(unicodedata.normalize('NFKC', text).casefold().split())
            for text in train.sentences]


def duration_donors(train, text_ids):
    groups = defaultdict(list)
    for position, group in enumerate(train.groups):
        groups[group].append(position)
    mapping = [None] * len(train)
    for members in groups.values():
        for i in members:
            mapping[i] = min((j for j in members if text_ids[i] != text_ids[j]),
                             key=lambda j: (abs(train.durations[i] - train.durations[j]), j))
    gaps = sorted(abs(train.durations[i] - train.durations[j]) for i, j in enumerate(mapping))
    assert all(i != j and train.groups[i] == train.groups[j] and text_ids[i] != text_ids[j]
               for i, j in enumerate(mapping))
    return torch.tensor(mapping, dtype=torch.long), {
        'source_rows': len(mapping), 'same_recording': True, 'exact_normalized_text_duplicates_excluded': True,
        'median_duration_gap_seconds': gaps[len(gaps)//2], 'p95_duration_gap_seconds': gaps[int(.95*len(gaps))],
    }


def calibrate_lower_ratio(model, train, ratio, asset):
    indices = prior.np.load(asset / 'capacity32_indices.npy', allow_pickle=False)
    position = {int(base): k for k,base in enumerate(train.indices)}
    chosen = [position[int(i)] for i in indices]
    assert len(chosen) == len(set(chosen)) == 32
    params = model.encoder.shared_trunk_parameters()
    assert params
    coefficients = model.semantic_coefficients
    squared = [0., 0.]
    modes = [module.training for module in model.modules]
    try:
        for module in model.modules:
            module.eval()
        for offset in range(0, 32, BATCH):
            batch = chosen[offset:offset+BATCH]
            signals, ada, positions, lengths = prior.collate([train[i] for i in batch])
            preds = model.predict(signals, lengths)
            primary, lexical = model.semantic_losses(preds, ada, prior.targets_for_rows(model, train, positions))
            for j, multiplier in enumerate((1., ratio)):
                objective = coefficients['primary'] * primary + coefficients['secondary'] * multiplier * lexical
                grads = torch.autograd.grad(objective, params, retain_graph=(j==0), allow_unused=True)
                squared[j] += sum(float(g.detach().square().sum()) for g in grads if g is not None)
    finally:
        for module, training in zip(model.modules, modes, strict=True):
            module.train(training)
    assert all(math.isfinite(x) and x > 0 for x in squared)
    scale = math.sqrt(squared[0] / squared[1])
    return {'ratio_multiplier': ratio, 'joint_scale': scale, 'training_only_rows': 32,
            'baseline_rms_trunk_norm': math.sqrt(squared[0]/4),
            'uncalibrated_rms_trunk_norm': math.sqrt(squared[1]/4),
            'coefficients': {'primary': coefficients['primary'] * scale,
                             'secondary': coefficients['secondary'] * ratio * scale}}


def hard_negative_losses(model, prediction, ada, targets, negatives, batch_text):
    primary, lexical = model.semantic_predictions(prediction)
    primary_loss = contrastive(primary, ada.to(primary.device), .07)
    query = F.normalize(lexical.float(), dim=-1).transpose(0,1)
    teacher = F.normalize(targets.float(), dim=-1).transpose(0,1)
    distractor = F.normalize(negatives.float(), dim=-1).transpose(0,1)
    logits = (query @ teacher.transpose(1,2))/.07
    size = len(batch_text)
    labels = torch.arange(size,device=logits.device).expand(len(logits),-1).reshape(-1)
    duplicate = torch.tensor([[i != j and x == y for j,y in enumerate(batch_text)]
                              for i,x in enumerate(batch_text)],device=logits.device)
    logits = logits.masked_fill(duplicate,-torch.inf)
    hard = (query*distractor).sum(-1,keepdim=True)/.07
    extended = torch.cat((logits,hard),dim=-1)
    forward = F.cross_entropy(extended.reshape(-1,size+1),labels)
    reverse = F.cross_entropy(logits.transpose(1,2).reshape(-1,size),labels)
    return primary_loss, .5*(forward+reverse)


def late_margin(model, train, positions, donor, signals, lengths, teacher, dropped):
    active = (~dropped).nonzero(as_tuple=True)[0]
    if len(active) == 0:
        return None
    selected = active.cpu().tolist()
    rows = donor[positions[active.cpu()]].tolist()
    donor_signals, _, _, donor_lengths = prior.collate([train[i] for i in rows])
    reference = teacher[active.cpu()]
    modes = [module.training for module in model.modules]
    try:
        for module in model.modules:
            module.eval()
        with torch.no_grad():
            negative = model.predict(donor_signals, donor_lengths)
            negatives, _ = model.logits(negative, reference)
            negative_nll, _ = model.nll(negatives, reference)
        positive = model.predict(signals[active.cpu()], [lengths[i] for i in selected])
        positives, _ = model.logits(positive, reference)
        positive_nll, _ = model.nll(positives, reference)
        level_w = positive_nll.new_tensor(prior.LEVELS[-3:])
        level_w /= level_w.sum()
        gap = ((negative_nll[:, -3:] - positive_nll[:, -3:]) * level_w).sum(1)
        penalty = .1 * F.softplus((.1-gap)/.1).mean()
        return penalty, gap.detach().mean()
    finally:
        for module, training in zip(model.modules, modes, strict=True):
            module.train(training)


def fit_arm(arm, model, train, val, plan, manifest, cell, weights, labels, maps, frequency,
            calibration, donor, text_ids):
    frozen.load_model_state_exact(model, weights)
    frozen.set_seed(plan['training_rng_seed'])
    optimizer, scheduler = prior.make_optimizer(model, manifest, cell['update'])
    coefficients = calibration['coefficients'] if arm=='lower_lexical' else model.semantic_coefficients
    vq_digest = prior.tensor_hash(model.vq)
    reports = []
    for epoch in range(1, plan['epochs_per_arm']+1):
        for module in model.modules:
            module.train()
        model.vq.eval()
        order = torch.randperm(ROWS,generator=torch.Generator().manual_seed(cell['seed']+31+epoch))
        loader = DataLoader(train,batch_size=BATCH,sampler=order.tolist(),collate_fn=prior.collate)
        totals = torch.zeros(5,device=model.device)
        gap_total = torch.zeros((),device=model.device)
        exposed = aux_steps = 0
        for update,(signals,ada,positions,lengths) in enumerate(loader,1):
            optimizer.zero_grad(set_to_none=True)
            prediction = model.predict(signals,lengths)
            teacher = labels[positions]
            dropout = torch.rand(len(positions),device=model.device)<.1
            logits,_ = model.logits(prediction,teacher,dropout_mask=dropout)
            nll,counts = model.nll(logits,teacher)
            code = model.aggregate_nll(nll,counts)
            targets = prior.targets_for_rows(model,train,positions)
            if arm=='duration_negatives':
                negatives = prior.targets_for_rows(model,train,donor[positions])
                contextual,lexical = hard_negative_losses(model,prediction,ada,targets,negatives,
                                                          [text_ids[i] for i in positions.tolist()])
            else:
                contextual,lexical = model.semantic_losses(prediction,ada,targets)
            penalty = code.detach().new_zeros(())
            if arm=='late_code_margin' and (update-1)%4==0:
                scored = late_margin(model,train,positions,donor,signals,lengths,teacher,dropout)
                if scored is not None:
                    penalty,gap = scored
                    gap_total += gap
                    aux_steps += 1
            loss = code + coefficients['primary']*contextual + coefficients['secondary']*lexical + .15*penalty
            loss.backward()
            if update==1:
                assert all(any(p.grad is not None and torch.any(p.grad!=0).item() for p in group)
                           for group in model.groups.values())
            torch.nn.utils.clip_grad_norm_([p for group in model.groups.values() for p in group],
                                           1.,error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            exposed += len(positions)
            totals += len(positions)*torch.stack(tuple(v.detach() for v in (code,contextual,lexical,penalty,loss)))
            if update%250==0:
                frozen.write(OUT/'progress.json',{'arm':arm,'epoch':epoch,'epoch_updates':update,
                             'updates_per_epoch':STEPS,'job_id':os.environ['SLURM_JOB_ID']})
        assert exposed==ROWS and update==STEPS and prior.tensor_hash(model.vq)==vq_digest
        report=prior.development(model,train,val,maps,frequency)
        report.update(epoch=epoch,updates=epoch*STEPS,training_rows=exposed,semantic_coefficients=coefficients,
                      loss_components=dict(zip(('code_ce','contextual_raw','lexical_raw','late_margin','objective'),
                                               (totals/exposed).tolist())),
                      late_margin_updates=aux_steps,late_clean_nll_gap=float(gap_total)/aux_steps if aux_steps else None)
        frozen.write(OUT/f'{arm}_epoch{epoch}.json',report)
        reports.append(report)
        print(arm,epoch,report['content_f1']['matched'],report['content_margin'],flush=True)
    return {'arm':{'name':arm},'epochs':reports}


def study(model, train, val, plan, manifest, cell, weights, labels, maps, frequency):
    previous=frozen.read(PREVIOUS, PREVIOUS_SHA)
    assert previous['status']=='COMPLETED_MATCHED_11K_NCM_WEIGHT_PILOT' and previous['checkpoint']==cell
    assert (previous['training_rows'],previous['validation_rows'])==(len(train),len(val))
    control=next(arm for arm in previous['results'] if arm['arm']['name']=='control')
    assert [row['updates'] for row in control['epochs']]==[1387,2774]
    for row in control['epochs']:
        frozen.write(OUT/f'control_epoch{row["epoch"]}.json',row)
    assert [arm['name'] for arm in plan['arms']]==list(ARMS)
    text_ids=identities(train)
    donor, receipt=duration_donors(train,text_ids)
    weights_before=':'.join(prior.tensor_hash(part) for part in model.modules)
    calibration=calibrate_lower_ratio(model,train,.75,prior.Path(manifest['data_root']))
    assert ':'.join(prior.tensor_hash(part) for part in model.modules)==weights_before
    frozen.write(OUT/'training_only_preflight.json',{'donors':receipt,'lower_lexical':calibration,
                 'control_parent_job':previous['job_id'],'control_aggregate_sha256':PREVIOUS_SHA})
    return [control,*[fit_arm(arm,model,train,val,plan,manifest,cell,weights,labels,maps,frequency,
                             calibration,donor,text_ids) for arm in ARMS]]


if __name__=='__main__':
    assert frozen.sha(prior.__file__)==OLD_WORKER_SHA
    source=inspect.getsource(prior.main)
    source=replace_once(source,
        "    results = [run_arm(arm, model, (train, val), plan, manifest, cell, weights, labels, maps, frequency)\n"
        "               for arm in plan['arms']]",
        "    results = study(model, train, val, plan, manifest, cell, weights, labels, maps, frequency)")
    source=replace_once(source,'COMPLETED_MATCHED_11K_NCM_WEIGHT_PILOT','COMPLETED_11K_NCM_MEG_OBJECTIVE_PILOT')
    scope={**vars(prior),'OUT':OUT,'__file__':__file__,'study':study}
    exec(compile(source,'<proven-NCM520-cohort-setup>','exec'),scope)
    scope['main']()
