"""Source instrumentation for future trainers without mutating active sources."""


def instrument_main(source: str) -> str:
    """Add loss-dynamics v2 logging to a frozen trainer ``main`` source.

    Apply scientific objective transformations first, then this observability-
    only transformation.  Exact-site checks fail closed if the trainer changes.
    """

    replacements = [
        (
            "run.define_metric('train_epoch/*',step_metric='epoch')",
            "run.define_metric('train_epoch/*',step_metric='epoch');define_loss_dynamics_metrics(run)",
        ),
        (
            "if run:run.log({'optimizer_update':state['update'],**{'train/'+k:v for k,v in components.items()}})",
            "if run:\n"
            "                    sampled=sampled_loss_dynamics_row(epoch=state['epoch'],optimizer_update=state['update'],sample_rows=size,sample_tokens_or_positions=token_den,components=components,component_weights=m['loss_telemetry']['component_weights'])\n"
            "                    run.log({'optimizer_update':state['update'],**{'train/'+k:v for k,v in components.items()},**sampled})",
        ),
        (
            "means['total']=sum(means[k] for k in ['weighted_code_CE','weighted_cosine','weighted_contrastive','weighted_strict_presence'])",
            "means['total']=sum(means[k] for k in ['weighted_code_CE','weighted_cosine','weighted_contrastive','weighted_strict_presence'])\n"
            "                state['last_complete_epoch_means']=dict(means)",
        ),
        (
            "run.log(metrics)",
            "metrics.update(epoch_loss_dynamics_row(epoch=state['epoch'],optimizer_update=state['update'],epoch_means=state['last_complete_epoch_means'],validation_loss=held_loss,training_probe_loss=probe_loss,component_weights=m['loss_telemetry']['component_weights'],model_kind='t5' if models.t5 else 'ncm',registered_model_kind=m['loss_telemetry']['model_kind']))\n"
            "            run.log(metrics)",
        ),
    ]
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError("Frozen telemetry site changed: " + before)
        source = source.replace(before, after)
    compile(source, "<loss-dynamics-v2>", "exec")
    return source

