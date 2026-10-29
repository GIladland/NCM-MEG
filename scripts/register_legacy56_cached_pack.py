#!/usr/bin/env python3
"""Register the cached 56xy56zr epoch-152 predicted-ADA pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from prepare_legacy56_cached_pack import analyze, audit_payload
from register_capacity import parent, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = project / "experiment-manifests" / "NCM-017.json"
    source_audit_path = project / "artifacts" / "NCM-017-source-audit.json"
    if output.exists() or source_audit_path.exists():
        raise FileExistsError("refusing to alter an existing NCM-017 registration")

    tokenizer_dir = project / "artifacts" / "xsum" / "gpt2"
    values = analyze(args.source_dir, tokenizer_dir, 0.20, 82)
    audit = audit_payload(values, 0.20, 82)
    source_audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    parents = {
        "source_audit": parent(source_audit_path),
        "pack_builder": parent(project / "scripts" / "prepare_legacy56_cached_pack.py"),
        "gpt2_tokenizer": parent(tokenizer_dir / "tokenizer.json"),
        "legacy_validation_summary": parent(args.source_dir / "validation_summary.csv"),
        "legacy_run_report": parent(args.source_dir / "wandb_run_eval_report.txt"),
    }
    for part in range(10):
        parents[f"semantic_vectors_{part}"] = parent(args.source_dir / f"semantic_vectors_{part}.csv")
    manifest = {
        "schema": "brainncm_experiment_v1",
        "experiment_id": "NCM-017",
        "stage": "0-legacy-cached-pack",
        "status": "PLANNED",
        "question": "Can the complete cached 56xy56zr epoch-152 session11 table be converted into an NCM-ready predicted-ADA corpus without sentence leakage or forbidden generation inputs?",
        "baseline": "The preserved 425-row epoch-152 semantic-vector tables.",
        "principal_change": "Group all repeated rows by exact sentence, assign 80% of unique sentences to training and 20% to development with seed 82, and exclude only targets exceeding NCM's 48-token schedule.",
        "representation_source": "Cached MEG-predicted ADA from frozen 56xy56zr epoch 152.",
        "evidence_label": "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
        "no_exact_generation": True,
        "text_exposure_policy": "Target-derived ADA is isolated in a geometry-only artifact. The NCM pack contains only MEG-predicted ADA and target text labels.",
        "parents": parents,
        "trainable_parameters": [],
        "frozen_parameters": ["cached 56xy56zr predictions", "GPT-2 tokenizer"],
        "data": {
            "train_rows": int(audit["train_rows"]),
            "validation_rows": int(audit["validation_rows"]),
            "test_path": None,
            "split_audit_path": str(source_audit_path),
            "prediction_provenance": "legacy_56xy56zr_session11_exposure_affected",
            "grouping": "exact target sentence",
            "source_recording": "0:11:Sherlock1:2",
            "exact_train_validation_text_overlap": 0,
            "length_policy": "GPT-2 tokens plus EOS at most 48; every excluded source row is counted.",
        },
        "controls": ["geometry-only paired target ADA audit, unavailable to generation"],
        "primary_metric": {"name": "pack integrity and paired predicted-ADA cosine audit", "generation_metric": None},
        "selection_rule": "No model selection; deterministic sentence-grouped split fixed before generation.",
        "success_gate": {"all_425_rows_audited": True, "zero_sentence_overlap": True, "finite_normalized_predictions": True},
        "completion_gate": {"source_rows": 425, "train_rows": int(audit["train_rows"]), "validation_rows": int(audit["validation_rows"])},
        "seeds": {"split_seed": 82, "decoding": None},
        "optimizer": {"name": None, "reason": "deterministic asset preparation"},
        "wandb": {"project": "Principled_BrainNCM", "group": "NCM-017_legacy56_cached_pack", "run_name": "NCM-017 cached 56xy56zr pack", "run_id": "ncm017-cached-pack"},
        "artifact_root": str(project / "artifacts" / "NCM-017"),
        "test_lock_state": "LOCKED_UNAVAILABLE",
        "prerequisites": {},
    }
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"registered {output} sha256={sha256(output)}")
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
