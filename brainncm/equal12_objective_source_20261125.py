"""Isolated source adaptation for full 12/12 no-aux validation telemetry."""
from .contrastive_code_corruption_source import transformed_main as base_main

def transformed_main():
    source=base_main()
    before="held_loss=losses(val,prediction,val_labels,mean,mapping)"
    after=before+"\n            dev_objective=calculate_dev_objective(prediction,val,held_loss,device)"
    if source.count(before)!=1:raise ValueError('Validation loss site changed')
    source=source.replace(before,after)
    before="save(out/f'loss_epoch_{state[\"epoch\"]:03d}.json',loss_record)"
    after="loss_record['validation_objective']=dev_objective\n            "+before
    if source.count(before)!=1:raise ValueError('Loss save site changed')
    source=source.replace(before,after)
    before="run.define_metric('epoch');run.define_metric('validation278/*',step_metric='epoch')"
    after=before+";run.define_metric('validation_objective/*',step_metric='epoch')"
    if source.count(before)!=1:raise ValueError('W&B metric definition site changed')
    source=source.replace(before,after)
    before="metrics={'epoch':state['epoch'],'optimizer_update':state['update']}"
    after=before+"\n            metrics.update({'validation_objective/'+k:v for k,v in dev_objective.items() if isinstance(v,(int,float))})"
    if source.count(before)!=1:raise ValueError('W&B loss row site changed')
    source=source.replace(before,after)
    compile(source,'<equal12-validation-objective>','exec');return source
