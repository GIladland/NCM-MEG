"""Bind the original equal12 train body to a full 38-epoch pooled control."""

from .qwen8b_11k_source_20261130 import transformed_main
from .ada_slow_screen_source_20261201 import proof_main as existing_proof


def _replace(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError("Bound DIRECT source site changed: " + original)
    return source.replace(original, replacement)


def training_main():
    source = _replace(transformed_main(), "COMPLETED_FIXED40", "COMPLETED_FIXED38")
    marker = "'GPU':torch.cuda.get_device_name(),'job_id':os.environ.get('SLURM_JOB_ID'),'start_update':state['update'],"
    return _replace(source, marker, marker + """
         'optimizer_group_lrs':dict(zip(models.groups,[g['lr'] for g in optimizer.param_groups])),'scheduler_base_lrs':scheduler.base_lrs,'scheduler_last_epoch':scheduler.last_epoch,""")


def proof_main(root):
    source = existing_proof(root)
    changes = [
        ("from ada_slow_screen_20261201 import", "from direct_equal12_campaign_20261201 import"),
        ("from brainncm.ada_slow_screen_runtime_20261201 import Models,prepare_training",
         "from brainncm.direct_equal12_20261201 import Models,prepare_training,verify_pooled_route,verify_initial_capacity"),
        ("from brainncm.ada_slow_screen_source_20261201 import", "from brainncm.direct_equal12_source_20261201 import"),
        (";parent['optimizer']['decoder_lr']=1e-6;ASSET=", ";ASSET="),
        (" del pred,prefix,mask", """ pooled_route=verify_pooled_route(model,ss,ll)
 del pred,prefix,mask"""),
        (" del reference;gc.collect();torch.cuda.empty_cache()", """ capacity_identity=verify_initial_capacity(initial_hash,reference,parameter_counts=pooled_route['trainable_parameter_counts'])
 del reference;gc.collect();torch.cuda.empty_cache()"""),
        ("'initial_core':initial_hash,", "'initial_core':initial_hash,'pooled_route':pooled_route,'capacity_identity':capacity_identity,"),
        ("QWEN11K_EQUAL12_PROOF_PASSED", "DIRECT_EQUAL12_POOLED_PROOF_PASSED"),
    ]
    for old, new in changes:
        source = _replace(source, old, new)
    compile(source, "<registered-pooled-only-equal12-proof>", "exec")
    return source
