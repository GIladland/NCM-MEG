from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "sync_ncm_unified_validation_wandb",
    ROOT / "scripts/sync_ncm_unified_validation_wandb.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_lexical_counts_distinguish_rows_tokens_and_types():
    metric = MODULE.strict_content_overlap_metrics(
        ["Holmes Holmes letter", "Watson letter", "nothing"],
        ["Holmes Holmes arrived", "Watson letter", "detective"],
    )
    counts = MODULE.lexical_counts(metric)
    assert counts["hit_rows"] == 2
    assert counts["overlap_tokens"] == 4
    assert counts["overlap_unique_words"] == 3
    assert counts["target_content_tokens"] == 6
    assert counts["generated_content_tokens"] == 5


def test_all_series_share_one_metric_schema():
    outputs = {
        name: ["Holmes letter", "Watson"]
        for name in MODULE.CONTROLS
    }
    panel = {
        "outputs": outputs,
        "targets": ["Holmes arrived", "Watson spoke"],
    }
    row = MODULE.panel_metrics(panel, "validation400")
    required = {
        "validation400/content_match_f1",
        "validation400/content_hit_rows",
        "validation400/content_overlap_tokens",
        "validation400/content_overlap_unique_words",
        "validation400/content_token_recall_micro",
        "validation400/unique_output_fraction",
        "validation400/effective_modes",
        "validation400/adjacent_token_repetition_fraction",
    }
    assert required <= set(row)
    assert row["validation400/content_hit_rows"] == 2
    assert row["validation400/content_overlap_tokens"] == 2


def test_temporal_and_pooled_continuations_have_nonoverlapping_epoch_ranges():
    for series in MODULE.SERIES.values():
        covered = set()
        for segment in series["segments"]:
            epochs = set(range(segment["epochs"][0], segment["epochs"][1] + 1))
            assert not (covered & epochs)
            covered |= epochs
