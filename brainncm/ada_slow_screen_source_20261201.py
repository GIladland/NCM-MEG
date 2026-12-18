"""Same ADA12+12 training body; explicit38 endpoint, LR telemetry and gates."""
from pathlib import Path


def training_main():
    from .qwen8b_11k_source_20261130 import transformed_main
    from .capacity_early_pass_20261130 import compose
    s=transformed_main().replace('COMPLETED_FIXED40','COMPLETED_FIXED38')
    needle="'GPU':torch.cuda.get_device_name(),'job_id':os.environ.get('SLURM_JOB_ID'),'start_update':state['update'],"
    if s.count(needle)!=1:raise ValueError('Optimizer telemetry source drift')
    s=s.replace(needle,needle+"\n         'optimizer_group_lrs':dict(zip(models.groups,[g['lr'] for g in optimizer.param_groups])),'scheduler_base_lrs':scheduler.base_lrs,'scheduler_last_epoch':scheduler.last_epoch,")
    return compose(s)


def proof_main(root):
    """Pin and adapt the existing actual-production train32 proof, no gold-input generation."""
    s=(Path(root)/'scripts/proof_qwen8b_11k_20261130.py').read_text()
    changes=[
      ('from qwen8b_11k_campaign_20261130 import OUT,FAMILY,verify_registration,now','from ada_slow_screen_20261201 import OUT,FAMILY,verify_registration,now'),
      ('from brainncm.qwen8b_11k_runtime_20261130 import Models,prepare_training','from brainncm.ada_slow_screen_runtime_20261201 import Models,prepare_training'),
      ('from brainncm.qwen8b_11k_source_20261130 import transformed_main','from brainncm.ada_slow_screen_source_20261201 import training_main as transformed_main'),
      ("parent=read(ROOT/'experiment-manifests/NCM-408.json');from prepare_qwen8b_targets_20261130 import ASSET", "parent=read(ROOT/'experiment-manifests/NCM-408.json');parent['optimizer']['decoder_lr']=1e-6;ASSET=Path(parent['data_root'])"),
      ("[{'params':ps,'lr':1e-5} for ps in model.groups.values()]", "[{'params':ps,'lr':parent['optimizer']['decoder_lr' if name=='decoder' else 'encoder_lr' if name=='conformer' else 'bridge_lr']} for name,ps in model.groups.items()]"),
      ('COMPLETED_FIXED40','COMPLETED_FIXED38'),
      ("source=transformed_main()","source=transformed_main()"),
      ("'transformed_main_sha256':reg['transformed_main_sha256']", "'transformed_main_sha256':reg['transformed_main_sha256']"),
    ]
    for old,new in changes:
        if s.count(old)!=1:raise ValueError('Production proof site drift '+old)
        s=s.replace(old,new)
    # The template's technical replacement must follow the newly named endpoint.
    s=s.replace('("COMPLETED_FIXED38","COMPLETED_TECHNICAL4")','("COMPLETED_FIXED38","COMPLETED_TECHNICAL4")')
    marker=" if not (dest/'model_epoch_001.pt').exists():"
    if s.count(marker)!=1:raise ValueError('Proof optimizer clock site drift')
    extra=""" expected_lrs=[fixture['optimizer'][name] for name in ['encoder_lr','bridge_lr','decoder_lr']]
 if checkpoint['scheduler']['base_lrs']!=expected_lrs:raise ValueError('Production base optimizer LRs changed')
 runtime=read(dest/'runtime.json')
 if runtime['scheduler_base_lrs']!=expected_lrs or runtime['start_update']!=2:raise ValueError('Actual resumed optimizer LR proof missing')
"""
    s=s.replace(marker,extra+marker)
    compile(s,'<registered-ADA-slow-decoder-proof>','exec');return s
