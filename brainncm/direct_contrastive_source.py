"""Reuse the exact ADA contrastive objective and separately bind telemetry."""
from .contrastive_only_source import transformed_main as plain
from .contrastive_code_corruption_source import transformed_main as corrupt
from .loss_dynamics_source import instrument_main

def transformed_main(corruption=False):
    return corrupt() if corruption else instrument_main(plain())
