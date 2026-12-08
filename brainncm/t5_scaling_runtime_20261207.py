"""Population-correct frozen T5 recipe, new data and global-label comparison.

Source compositions change population/group/telemetry names only. The loss,
optimizer, prediction, decoder, controls and checkpoint kernels are inherited.
"""
import ast,copy,hashlib,inspect,linecache
from pathlib import Path

def composed_function(function, changes, label):
    source=inspect.getsource(inspect.unwrap(function))
    for a,b in changes:
        if a not in source:raise ValueError('Helper composition site missing: '+a)
        source=source.replace(a,b)
    return compile_function(source,dict(inspect.unwrap(function).__globals__),label)

def compile_function(source,namespace,label):
    filename='<'+label+'-'+hashlib.sha256(source.encode()).hexdigest()+'>'
    linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
    exec(compile(source,filename,'exec'),namespace)
    node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef))
    return namespace[node.name]

def production_source(rows):
    from varsity_campaign_20261205 import source_for
    source=source_for('ada8_t5seq12_temp16')
    if rows not in (278,1027):raise ValueError('Unregistered development population')
    source=source.replace("m['varsity_recipe']","m['experiment_group']")
    if rows==1027:
        if '278' not in source:raise ValueError('Development contract absent')
        source=source.replace('278','1027')
    compile(source,'<t5-scaling-full>','exec')
    return source

def score_outputs(outputs,targets,groups):
    from .qwen8b_11k_metrics_20261130 import score_outputs as original,CONTROLS
    result=original(outputs,targets,groups)
    if len(targets)!=1027:return result
    for panel in [result,*result['per_group'].values()]:
        for p in [panel,panel['legacy_core_lexical_v1']]:
            fs=p['strict_f1'];worst=max(CONTROLS,key=fs.get)
            p.update(worst_control=worst,worst_control_f1=fs[worst],margin=fs['matched']-fs[worst])
        panel['primary_control_policy']='capability_matched_epoch_selection_v2'
    return result

def prepare_training(model,train,m,out,identity):
    import numpy as np
    from .ada8_t5seq12_temp16_20261205 import prepare_training as original,load_target_cache
    from .qwen8b_11k_runtime_20261130 import prepare_training as cache
    if m['teacher_comparison']!='global_T5_replaces_ADA':
        return original(model,train,m,out,identity)
    # Frozen paired84 coefficients, not a new equal-gradient calibration claim.
    from t5_scaling_campaign_20261207 import read,sha
    receipt=read(m['semantic_calibration']['path'])
    if sha(m['semantic_calibration']['path'])!=m['semantic_calibration']['sha256'] or receipt['policy']!='HOLD_PAIRED_NATIVE84_COEFFICIENTS_FIXED' or receipt['coefficients']!=m['semantic_coefficients']:
        raise ValueError('Global T5 paired objective binding drift')
    if any(not np.isfinite(v) or v<=0 for v in receipt['coefficients'].values()):raise ValueError('Invalid objective coefficient')
    model.semantic_coefficients=dict(receipt['coefficients']);model.dual_training_phase=m['phase']
    model.secondary_target_caches={'training':load_target_cache(m['semantic_targets']['training'])}
    if m['phase']=='full':model.secondary_target_caches['development']=load_target_cache(m['semantic_targets']['development'])
    return cache(model,train,m,out,identity)

def namespace(rows):
    import varsity_worker_20261205 as w
    from . import ada8_t5seq12_temp16_worker_source_20261205 as helpers
    from . import qwen8b_11k_metrics_20261130 as metrics
    from .principled_runtime import telemetry_row as legacy
    n=w.namespace('ada8_t5seq12_temp16');n.update(score_outputs=score_outputs,prepare_training=prepare_training)
    n['calculate_dev_objective']=composed_function(helpers.calculate_dev_objective,[('278',str(rows))],'scaling-dev-objective')
    source=inspect.getsource(helpers.calculate_secondary_route_diagnostic)
    site='    from .qwen8b_11k_metrics_20261130 import score_outputs\n'
    if source.count(site)!=1:raise ValueError('Route scorer binding site changed')
    source=source.replace(site,'');n['calculate_secondary_route_diagnostic']=compile_function(source,{**helpers.__dict__,'score_outputs':score_outputs},'scaling-route')
    if rows==278:n['telemetry_row']=metrics.telemetry_row
    else:
        legacy_new=composed_function(legacy,[('278','1027')],'scaling-legacy-telemetry')
        src=inspect.getsource(metrics.telemetry_row).replace('278','1027')
        n['telemetry_row']=compile_function(src,{**metrics.__dict__,'legacy_telemetry':legacy_new},'scaling-telemetry')
    return n

def technical_source(source):
    from proof_ada8_t5seq12_temp16_20261205 import technical_source as original
    # Apply unchanged technical32 guard substitutions before population names.
    return original(source.replace('1027','278')).replace('validation278','validation1027') if 'validation1027' in source else original(source)

def verify_pack(data,asset,np,torch):
    from proof_ada8_t5seq12_temp16_20261205 import rng_bytes
    from .equal12_ctc_fast_20261128 import warm_rows
    before=rng_bytes(np,torch);data.reader.limit=0;cold=[data[i] for i in range(32)]
    data.reader.cache.clear();data.reader.cache_bytes=0
    receipt=warm_rows(data,budget_bytes=2*1024**3)
    for i,row in enumerate(cold):
        if not all(torch.equal(a,b) if torch.is_tensor(a) else a==b for a,b in zip(row,data[i])):raise ValueError('Cold/warm signal-label-length-order differs')
    if rng_bytes(np,torch)!=before:raise ValueError('Input read consumed RNG')
    return cold,{**receipt,'parity_rows':32,'tensor_label_length_order_exact':True,'RNG_unchanged':True,'no_fitted_cache':True}
