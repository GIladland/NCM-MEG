"""Extend the exact contrastive-only objective without editing active sources."""
from .contrastive_only_source import transformed_main as contrastive_main
from .loss_dynamics_source import instrument_main


def transformed_main():
    source = contrastive_main()
    before = "for level,value in enumerate(nll.mean(0).tolist()):components[f'level{level}_CE']+=weight*value"
    after = before + "\n                    for key,value in models.corruption_telemetry.items():components[key]+=weight*value"
    if source.count(before) != 1:
        raise ValueError('Frozen training corruption-telemetry site changed')
    source = source.replace(before, after)
    before = "save(out/f'loss_epoch_{state[\"epoch\"]:03d}.json',loss_record)"
    after = "loss_record['conditioning_code_corruption']=m['conditioning_code_corruption']\n            " + before
    if source.count(before) != 1:
        raise ValueError('Frozen loss-record site changed')
    return instrument_main(source.replace(before, after))
