"""Additive execution budget only; original manifest, math and LR clock remain."""
INITIAL=166400
END=208000
BOUNDARIES=[INITIAL,*range(INITIAL+5000,END,5000),END]


def transformed_source(*, proof=False):
    from brainncm.t5_scaling_runtime_20261207 import production_source
    source=production_source(1027)
    changes=[
        ("total=m['updates'];end=args.end_update","total=208000;end=args.end_update",1),
        ("out/'result.json'","out/'continuation50_result.json'",3),
        ("expected_previous=m['segment_ends'].index(end)",
         "execution_boundaries="+repr([INITIAL,INITIAL+2,INITIAL+4] if proof else BOUNDARIES)+"\n    expected_previous=execution_boundaries.index(end)",1),
        ("previous=m['segment_ends'][expected_previous-1];marker=out/f'SEGMENT_{previous:06d}.json'",
         "previous=execution_boundaries[expected_previous-1];marker=out/'result.json' if previous==166400 else out/f'SEGMENT_{previous:06d}.json'",1),
        ('COMPLETED_FIXED40','COMPLETED_FIXED50',1),
    ]
    for before,after,count in changes:
        if source.count(before)!=count:raise ValueError('Extension source site drift: '+before)
        source=source.replace(before,after)
    if not proof:
        old="group=m['experiment_group'],resume='allow',config=m)"
        if source.count(old)!=1:raise ValueError('Extension W&B provenance site drift')
        source=source.replace(old,old+"\n        run.config.update({'epoch50_extension':{'parent_epochs':40,'target_epochs':50,'start_update':166400,'end_update':208000,'same_optimizer_scheduler_RNG':True}},allow_val_change=True)")
    if proof:
        old="import wandb"
        if source.count(old)!=1:raise ValueError('Proof logging site drift')
        source=source.replace(old,"wandb=types.SimpleNamespace(init=lambda **kwargs:NullRun())")
    compile(source,'<33k-exact-state-to50>','exec')
    return source
