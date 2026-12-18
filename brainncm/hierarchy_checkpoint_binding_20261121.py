"""Exact model-state loading; absent optional heads must be absent in both."""
def load_model_state_exact(models,states):
    modules={name:getattr(models,name) for name in ['encoder','bridge','decoder','head'] if getattr(models,name) is not None}
    if set(states)!=set(modules):raise ValueError('Checkpoint generation module set differs from registered model')
    for name,module in modules.items():module.load_state_dict(states[name],strict=True)
