"""Additive, exact-site NCM16+16 p05 training and telemetry composition.

Only this new entrypoint uses these changes. Original registered sources remain
unchanged. All200 clean VQ-code labels supervise all9levels; p05 corrupts only training conditioning IDs.
"""
from .contrastive_only_source import transformed_main as contrastive_main
from .loss_dynamics_source import instrument_main


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError('Frozen balanced16 NCM source site changed: ' + before)
    return source.replace(before, after)


def training_main():
    source = instrument_main(contrastive_main())
    changes = [
        ('val_labels=models.labels(val.sentences) if full else None',
         'val_labels=models.labels(val.sentences) if full else None\n    prepare_training(models,train,m,out,identity)'),
        ("horizon=60000 if full else total", "horizon=int(m['optimizer']['cosine_horizon']) if full else total"),
        ("if state['epoch']>=10 and state['epoch']%2==0 or state['epoch']==60:", 'if True:'),
        ('COMPLETED_FIXED60', 'COMPLETED_FIXED40'),
        ('held_loss=losses(val,prediction,val_labels,mean,mapping)',
         'held_loss=losses(val,prediction,val_labels,mean,mapping)\n            dev_objective=calculate_dev_objective(prediction,val,held_loss,device)'),
        ("save(out/f'loss_epoch_{state[\"epoch\"]:03d}.json',loss_record)",
         "loss_record.update(validation_objective=dev_objective,loss_mask='all200_code_positions',label_space='Clean VQ IDs at all9levels; p05 conditioning corruption only')\n            save(out/f'loss_epoch_{state[\"epoch\"]:03d}.json',loss_record)"),
        ("metrics={'epoch':state['epoch'],'optimizer_update':state['update']}",
         "metrics={'epoch':state['epoch'],'optimizer_update':state['update']}\n            metrics.update({'validation_objective/'+k:v for k,v in dev_objective.items() if isinstance(v,(int,float))})"),
        ("run.define_metric('epoch');run.define_metric('validation278/*',step_metric='epoch')",
         "run.define_metric('epoch');run.define_metric('validation278/*',step_metric='epoch');run.define_metric('validation_objective/*',step_metric='epoch')"),
        ("'GPU':torch.cuda.get_device_name(),'job_id':os.environ.get('SLURM_JOB_ID'),'start_update':state['update'],",
         "'GPU':torch.cuda.get_device_name(),'job_id':os.environ.get('SLURM_JOB_ID'),'start_update':state['update'],\n         'optimizer_group_lrs':dict(zip(models.groups,[g['lr'] for g in optimizer.param_groups])),'scheduler_base_lrs':scheduler.base_lrs,'scheduler_last_epoch':scheduler.last_epoch,"),
        ("'models':{name:module.state_dict() for name,module in [('encoder',models.encoder),('bridge',models.bridge),('decoder',models.decoder),('head',models.head)] if module is not None}},out/f'model_epoch_{state[\"epoch\"]:03d}.pt')",
         "'model_state_sha256':current_model_identity,'models':{name:module.state_dict() for name,module in [('encoder',models.encoder),('bridge',models.bridge),('decoder',models.decoder),('head',models.head)] if module is not None}},out/f'model_epoch_{state[\"epoch\"]:03d}.pt')"),
        ("atomic_checkpoint({'manifest_sha256':identity,'epoch':state['epoch'],'update':state['update'],",
         "retain_model_checkpoint({'manifest_sha256':identity,'epoch':state['epoch'],'update':state['update'],"),
        ("required=[out/f'validation278_native_epoch_{epoch:03d}.json',out/f'loss_epoch_{epoch:03d}.json']",
         "required=[out/f'validation278_native_epoch_{epoch:03d}.json',out/f'loss_epoch_{epoch:03d}.json',out/f'model_epoch_{epoch:03d}.pt']"),
        ("record=json.loads(path.read_text())\n                if record['manifest_sha256']!=identity:raise ValueError('Incomplete/foreign epoch trajectory')",
         "record=read_checkpoint_metadata(path)[0] if path.suffix=='.pt' else json.loads(path.read_text())\n                if record['manifest_sha256']!=identity:raise ValueError('Incomplete/foreign epoch trajectory')"),
        ("passed=gradients and (phase=='smoke' or all(",
         "passed=gradients and legacy_gate_pass(after,m) and (phase=='smoke' or all("),
        ('    def score_epoch():',
         """    def fitted_losses():
        with evaluation(models.modules):
            prediction=predict(train)
            return losses(train,prediction,labels,prediction.mean(0,keepdim=True),maps_for(train))
    def score_epoch():"""),
        ('before=fitted();checkpoint()', 'before=fitted();loss_before=fitted_losses();checkpoint()'),
        ('        after=fitted()\n', '        after=fitted();loss_after=fitted_losses()\n'),
        ("        for profile,r in after.items():save(out/f'fitted_{profile}.json',r)",
         """        if loss_before!=loss_after:raise ValueError('Training-only all-control nine-level code-loss reload differs')
        save(out/'fitted_losses.json',{'manifest_sha256':identity,'epoch':state['epoch'],'update':state['update'],
             'model_state_sha256':current_model_identity,'mode':'eval','loss_mask':'all200_code_positions',
             'NCM_level_positions':LEVELS,'reduction':'all200_code_position_mean','all_control_code_CE':loss_after,'reload_identical':True})
        for profile,r in after.items():save(out/f'fitted_{profile}.json',r)"""),
    ]
    changes.extend([
        ("for level,value in enumerate(nll.mean(0).tolist()):components[f'level{level}_CE']+=weight*value",
         "for level,value in enumerate(nll.mean(0).tolist()):components[f'level{level}_CE']+=weight*value\n                    for key,value in models.corruption_telemetry.items():components[key]+=weight*value"),
        ("loss_record.update(validation_objective=dev_objective,",
         "loss_record['conditioning_code_corruption']=m['conditioning_code_corruption']\n            loss_record.update(validation_objective=dev_objective,"),
    ])
    for before, after in changes:
        source = replace_once(source, before, after)
    # Retain exact completed-epoch weights before generation or loss reporting
    # can fail. The immutable writer refuses any silent replay/overwrite.
    snapshot = """        if True:
            retain_model_checkpoint({'manifest_sha256':identity,'epoch':state['epoch'],'update':state['update'],
                'model_state_sha256':current_model_identity,'models':{name:module.state_dict() for name,module in [('encoder',models.encoder),('bridge',models.bridge),('decoder',models.decoder),('head',models.head)] if module is not None}},out/f'model_epoch_{state["epoch"]:03d}.pt')
"""
    source = replace_once(source, snapshot, '')
    prefix = """    def score_epoch():
        nonlocal current_model_identity
        current_model_identity=model_identity()
"""
    immediate = '\n'.join(line[4:] for line in snapshot.splitlines()[1:]) + '\n'
    source = replace_once(source, prefix, prefix + immediate)
    compile(source, '<registered-NCM-balanced16-fixed40>', 'exec')
    return source


def retain_model_checkpoint(record, path):
    """Create once; retain a full file digest and matching epoch identity."""
    import hashlib
    import json
    from pathlib import Path
    from .checkpoint_io import atomic_checkpoint

    path = Path(path)
    receipt = path.with_suffix('.identity.json')
    if path.exists() or receipt.exists():
        raise FileExistsError('Completed epoch snapshots are immutable: ' + str(path))
    atomic_checkpoint(record, path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            digest.update(block)
    value = {key: record[key] for key in ['manifest_sha256', 'epoch', 'update', 'model_state_sha256']}
    value.update(checkpoint=str(path), checkpoint_sha256=digest.hexdigest(), bytes=path.stat().st_size)
    with receipt.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def calculate_dev_objective(predictions, rows, held_loss, device):
    """Fixed ordered ADA minibatches plus matched all200-position NCM code CE."""
    import math
    import numpy as np
    import torch
    from train_dataset_indicator import contrastive

    if len(rows) != 278 or len(predictions) != 278:
        raise ValueError('Expected complete 278-row development cohort')
    total = 0.
    count = 0
    with torch.inference_mode():
        for start in range(0, 278, 8):
            end = min(start + 8, 278)
            targets = torch.from_numpy(np.asarray(rows.ada[rows.indices[start:end]]).copy()).to(device)
            value = contrastive(predictions[start:end, :1536].to(device), targets, .07)
            if not torch.isfinite(value):
                raise FloatingPointError('Nonfinite validation contrastive')
            total += float(value) * (end - start)
            count += end - start
    raw = total / count
    code_ce = float(held_loss['pooled']['absolute_NLL']['matched']['aggregate'])
    if count != 278 or not math.isfinite(code_ce):
        raise ValueError('Incomplete/nonfinite NCM validation objective')
    return {'code_CE_raw': code_ce, 'code_CE_weighted': code_ce,
            'contrastive_raw': raw, 'contrastive_weighted': 2 * raw,
            'cosine_raw': 0., 'cosine_weighted': 0.,
            'strict_presence_raw': 0., 'strict_presence_weighted': 0.,
            'total': code_ce + 2 * raw, 'rows': count, 'batch_size': 8,
            'temperature': .07, 'mode': 'eval', 'loss_mask': 'all200_code_positions',
            'contrastive_reduction': 'fixed ordered batches; row-count-weighted mean',
            'code_reduction': 'all200 code position mean; all9levels', 'auxiliary': 'disabled'}
