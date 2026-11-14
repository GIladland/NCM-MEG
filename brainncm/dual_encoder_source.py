"""Hash-bound adaptations of the existing contrastive-only training loop."""
from .contrastive_only_source import transformed_main as contrastive_main
from .loss_dynamics_source import instrument_main


def transformed_main():
    source = contrastive_main()
    changes = [
        ("'encoder_lr' if group=='conformer' else 'bridge_lr'",
         "'encoder_lr' if group.startswith('conformer') else 'bridge_lr'"),
        ('labels=models.labels(train.sentences);targets=word_targets(train.sentences,vocab) if models.head is not None else None',
         'labels=models.labels(train.sentences);targets=word_targets(train.sentences,vocab) if models.head is not None else None\n'
         '    audit_training_routes(models,train,labels,out,identity)'),
        ("'fresh_encoder_sha256':models.initial_encoder_sha256,",
         "'fresh_encoder_sha256':models.initial_encoder_sha256,'fresh_temporal_encoder_sha256':models.initial_temporal_encoder_sha256,"),
    ]
    for before, after in changes:
        if source.count(before) != 1:
            raise ValueError('Frozen dual-encoder adaptation site changed: ' + before)
        source = source.replace(before, after)
    return instrument_main(source)
