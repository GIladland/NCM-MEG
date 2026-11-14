#!/usr/bin/env python3
"""Forward trainer entry point with epoch-aligned objective loss dynamics."""

import ast
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import train_principled as original
from brainncm.loss_dynamics_source import instrument_main
from brainncm.loss_dynamics_v2 import (
    define_run_metrics as define_loss_dynamics_metrics,
    epoch_loss_dynamics_row,
    sampled_loss_dynamics_row,
    validate_future_manifest,
)


def _original_main_source() -> str:
    raw = (ROOT / "scripts" / "train_principled.py").read_text()
    nodes = [node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef) and node.name == "main"]
    if len(nodes) != 1:
        raise ValueError("Expected one frozen PrincipledNCM main function")
    return ast.get_source_segment(raw, nodes[0]) + "\n"


def verify(path):
    manifest = original.verify(path)
    validate_future_manifest(manifest, ROOT)
    return manifest


def main():
    namespace = dict(vars(original))
    namespace.update(
        verify=verify,
        define_loss_dynamics_metrics=define_loss_dynamics_metrics,
        epoch_loss_dynamics_row=epoch_loss_dynamics_row,
        sampled_loss_dynamics_row=sampled_loss_dynamics_row,
    )
    exec(compile(instrument_main(_original_main_source()), __file__, "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()

