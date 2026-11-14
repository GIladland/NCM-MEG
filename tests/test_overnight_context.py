from __future__ import annotations

import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "scripts/overnight_ncm_support.py"
SPEC = importlib.util.spec_from_file_location("overnight_ncm_support", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_context_never_intersects_original_sentence_crop():
    for start, end in [(4000, 6000), (400, 900), (9000, 9900)]:
        for arm in ("prefix10_only", "suffix10_only"):
            requested, actual = MODULE.context_bounds(start, end, 10000, arm)
            assert requested[1] - requested[0] == 2500
            assert 0 <= actual[0] < actual[1] <= 10000
            assert actual[1] <= start or actual[0] >= end


def test_boundary_clipping_is_explicit_and_retains_available_signal():
    assert MODULE.context_bounds(1000, 1500, 10000, "prefix10_only") == ((-1500, 1000), (0, 1000))
    assert MODULE.context_bounds(8000, 9000, 10000, "suffix10_only") == ((9000, 11500), (9000, 10000))
