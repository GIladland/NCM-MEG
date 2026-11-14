#!/usr/bin/env python3
"""NCM245: duration/statistic-matched Gaussian-noise control for NCM206."""

from __future__ import annotations

from collections import Counter
import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "scripts"),
    str(ROOT / "vendor/ncm"),
    "/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM",
    "/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts",
]

MP = ROOT / "experiment-manifests/NCM-245.json"
OUT = ROOT / "artifacts/NCM-245"


def compact_candidate(record: dict) -> dict:
    return {
        "control_index": int(record["control_index"]),
        "control_text": record["control_text"],
        "candidates": [
            {key: value for key, value in candidate.items() if key != "generated_codes"}
            for candidate in record["candidates"]
        ],
    }


def compare_replay(observed: dict, expected: dict, tolerance: float = 2e-6) -> dict:
    for key in ["control_index", "control_text"]:
        if observed[key] != expected[key]:
            return {"identical_discrete_outputs": False, "mismatch": key,
                "observed": observed[key], "expected": expected[key]}
    if len(observed["candidates"]) != len(expected["candidates"]):
        return {"identical_discrete_outputs": False, "mismatch": "candidate_count",
            "observed": len(observed["candidates"]), "expected": len(expected["candidates"])}
    numeric = [
        "code_mean_logp", "adjacent_repeat_fraction", "lexical_mean_delta",
        "control_score", "lexical_score",
    ]
    maximum = 0.0
    for index, (left, right) in enumerate(zip(observed["candidates"], expected["candidates"])):
        for key in ["text", "proposal", "generated_codes"]:
            if left[key] != right[key]:
                return {"identical_discrete_outputs": False,
                    "mismatch": f"candidate{index}.{key}",
                    "observed": left[key], "expected": right[key]}
        maximum = max(maximum, *(abs(float(left[key]) - float(right[key])) for key in numeric))
    return {
        "identical_discrete_outputs": True,
        "max_score_abs_difference": maximum,
        "score_tolerance": tolerance,
        "passed": maximum <= tolerance,
    }


def condition_report(outputs: list[str], targets: list[str]) -> dict:
    from brainncm.collapse_diagnostics import collapse_diagnostics
    from brainncm.frozen_text_metrics import aggregate, row_metrics, words
    from brainncm.strict_content_words import (
        strict_content_overlap_metrics,
        strict_content_tokens,
    )

    rows = [row_metrics(generation, reference) for generation, reference in zip(outputs, targets)]
    aggregate_metrics = aggregate(rows, range(len(rows)))
    strict = strict_content_overlap_metrics(outputs, targets)
    overlap = Counter()
    for row in strict["per_sample"]:
        overlap.update(row["overlap_counts"])
    generated_words = {word for output in outputs for word in words(output)}
    generated_content = {
        word for output in outputs for word in strict_content_tokens(output)
    }
    return {
        "metrics": aggregate_metrics,
        "collapse": collapse_diagnostics({"condition": outputs})["condition"],
        "generated_vocabulary": {
            "distinct_all_words": len(generated_words),
            "distinct_content_words": len(generated_content),
        },
        "correct_content": {
            "token_count": int(sum(overlap.values())),
            "distinct_types": len(overlap),
            "rows_with_hit": int(sum(float(row["f1"]) > 0 for row in strict["per_sample"])),
            "overlap_counts": dict(sorted(overlap.items(), key=lambda item: (-item[1], item[0]))),
        },
    }


def main() -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset

    from brainncm.coarse_code_branching import BRANCHES, generate_coarse_branch, rank_pool
    from brainncm.duration_stat_noise import (
        CONTROL_NAME,
        RNG_ALGORITHM,
        duration_stat_matched_noise,
    )
    from brainncm.soft_prefix import forward_with_soft_prefix, generate_with_soft_prefix
    from brainncm.soft_prefix_cfg import generate_with_soft_prefix_cfg
    from clean_contender_support import validate_decoder
    from submit_joint_lexical import save
    from train_capacity import decode_codes, load_models, set_seed
    from train_raw_meg_ncm_saturation_evalmode import predict_dataset
    from train_validation_pilot import inputs_from_codes
    from validate_clean_direct import sha
    from brainmagick.brain_model import ConformerBrainModel

    manifest = json.loads(MP.read_text())
    for relative, digest in {**manifest["sources"], **manifest["fixed_inputs"]}.items():
        path = ROOT / relative
        if not path.is_file() or sha(path) != digest:
            raise ValueError("Registered source/input drift: " + relative)
    for absolute, digest in manifest["external_inputs"].items():
        path = Path(absolute)
        if not path.is_file() or sha(path) != digest:
            raise ValueError("Registered external input drift: " + absolute)
    decoder, lineage = validate_decoder(ROOT / "experiment-manifests/NCM-206.json")
    if lineage != manifest["generation_lineage_audit"]:
        raise ValueError("Complete-lineage audit changed")
    if OUT.exists():
        result_path = OUT / "result.json"
        if result_path.exists() and json.loads(result_path.read_text())["manifest_sha256"] == sha(MP):
            print("ALREADY_COMPLETED", flush=True)
            return
        raise FileExistsError("Partial NCM245 artifact root requires explicit audit")
    OUT.mkdir(parents=True)

    panel = json.loads((ROOT / "artifacts/NCM-206/validation400.json").read_text())
    if (len(panel["targets"]) != 400 or panel["update"] != 60000
            or panel["manifest_sha256"] != sha(ROOT / "experiment-manifests/NCM-206.json")):
        raise ValueError("NCM206 fixed400 panel changed")
    sealed = json.loads((ROOT / "artifacts/clean_coarse_direct_v1/candidate_pools.json").read_text())
    seal = json.loads((ROOT / "artifacts/clean_coarse_direct_v1/seal.json").read_text())
    checkpoint = Path(seal["checkpoint_path"])
    if sha(checkpoint) != seal["checkpoint_sha256"]:
        raise ValueError("NCM204 parent checkpoint changed")

    class NoiseRows(Dataset):
        def __init__(self, assets: Path, indices: np.ndarray):
            from brainmosaic_sherlock_chunks import LazySignals
            self.reader = LazySignals(assets / "signals.json", max_cache_gb=2.0)
            self.indices = np.asarray(indices, dtype=np.int64)
            self.diagnostics: dict[int, dict] = {}

        def __len__(self):
            return len(self.indices)

        def source(self, item: int):
            raw_index = int(self.indices[item])
            row = self.reader.rows[raw_index]
            valid = int(row["end_sample"] - row["start_sample"])
            return raw_index, valid, np.asarray(self.reader[raw_index])

        def __getitem__(self, item: int):
            raw_index, valid, signal = self.source(item)
            noise, diagnostics = duration_stat_matched_noise(
                signal,
                valid,
                base_seed=manifest["control"]["seed"],
                raw_row_index=raw_index,
                std_floor=manifest["control"]["std_floor"],
            )
            self.diagnostics[item] = diagnostics
            return torch.from_numpy(noise), torch.zeros(1), item, valid

    set_seed(manifest["model_execution_seed"])
    torch.set_num_threads(4)
    device = torch.device("cuda")
    _, tokenizer, net, bridge = load_models(ROOT / "artifacts/xsum", device)
    conformer = ConformerBrainModel(
        in_channels=306, out_channels=1536, n_subjects=1, dropout=0.3,
        aggregation="attention", attention_heads=4, use_project_head=True,
        norm_type="batch", conformer_dim=192, conformer_layers=3,
        conformer_downsample=8, conformer_ff_mult=4, conformer_conv_kernel=31,
    ).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (state["manifest_sha256"] != seal["parent_manifest_sha256"]
            or state["update"] != 60000):
        raise ValueError("Parent checkpoint cursor/lineage changed")
    for module, key in [(conformer, "conformer"), (bridge, "bridge"), (net, "ncm")]:
        module.load_state_dict(state[key], strict=True)
    for module in [conformer, bridge, net, tokenizer.vqvae]:
        module.eval()
        module.requires_grad_(False)

    @torch.no_grad()
    def pool(prediction: torch.Tensor) -> list[dict]:
        records = []
        for start in range(0, len(prediction), 16):
            values = prediction[start:start + 16].to(device)
            prefix, mask = bridge(values)
            null, null_mask = bridge(values, force_null=True)
            texts: list[list[str]] = []
            logps: list[list[float]] = []
            all_codes: list[list[list[int]]] = []
            proposals: list[dict] = []

            def append(codes: torch.Tensor, proposal: dict) -> None:
                inputs, labels = inputs_from_codes(tokenizer.vqvae, codes, net)
                logits = forward_with_soft_prefix(net, inputs, prefix, mask)
                nll = F.cross_entropy(
                    logits.flatten(0, 1), labels.flatten(), reduction="none"
                )
                texts.append(decode_codes(tokenizer, codes))
                logps.append((-nll.view(len(values), -1).mean(1)).cpu().tolist())
                all_codes.append(codes.cpu().tolist())
                proposals.append(proposal)

            for scale in [0.0, 0.5, 1.0, 2.0]:
                codes = generate_with_soft_prefix_cfg(
                    net, prefix, mask, null, null_mask, guidance_scale=scale
                )
                if scale == 0.0 and not torch.equal(
                    codes, generate_with_soft_prefix(net, prefix, mask)
                ):
                    raise ValueError("CFG0 changed native greedy")
                if scale == 1.0 and not torch.equal(
                    codes,
                    generate_coarse_branch(
                        net, prefix, mask, null, null_mask, position=0, rank=0
                    ),
                ):
                    raise ValueError("Rank0 changed CFG1")
                append(codes, {"anchor_cfg": scale})
            for position, rank in BRANCHES:
                append(
                    generate_coarse_branch(
                        net, prefix, mask, null, null_mask,
                        position=position, rank=rank,
                    ),
                    {"coarse_position": position, "alternative_rank": rank, "later_cfg": 1.0},
                )
            for index in range(len(values)):
                first = all_codes[0][index][:4]
                if any(codes[index][:4] != first for codes in all_codes[:4]):
                    raise ValueError("Anchor coarse codes differ")
                for codes, proposal in zip(all_codes[4:], proposals[4:]):
                    changed = [
                        j for j, (x, y) in enumerate(zip(codes[index][:4], first))
                        if x != y
                    ]
                    if changed != [proposal["coarse_position"]]:
                        raise ValueError("Unregistered coarse mutation")
                ranked = rank_pool(
                    [value[index] for value in texts],
                    [value[index] for value in logps],
                    [], [], proposals,
                )
                for candidate, codes in zip(ranked["candidates"], all_codes):
                    candidate["generated_codes"] = codes[index]
                records.append(ranked)
            print(json.dumps({"pool_completed": min(start + 16, len(prediction))}), flush=True)
        return records

    assets = Path(decoder["data"]["assets"])
    validation_indices = np.load(assets / "validation_indices.npy")
    rows = NoiseRows(assets, validation_indices)
    if len(rows) != 400 or validation_indices.tolist() != manifest["validation_raw_indices"]:
        raise ValueError("Validation membership/order changed")

    replay_positions = manifest["matched_replay_positions"]
    # Reproduce every selected row inside its original 16-row inference batch.
    # GPU kernels can follow a different floating-point path at batch size four,
    # so a replay gate must not manufacture a batch-shape difference.
    replay_context_positions = []
    for block in sorted({position // 16 for position in replay_positions}):
        replay_context_positions.extend(range(block * 16, min((block + 1) * 16, 400)))
    class RealSubset(Dataset):
        def __len__(self):
            return len(replay_context_positions)
        def __getitem__(self, item: int):
            position = replay_context_positions[item]
            _, valid, signal = rows.source(position)
            return torch.as_tensor(signal, dtype=torch.float32), torch.zeros(1), item, valid

    real_prediction = predict_dataset(conformer, RealSubset(), device, 16, 0)
    replay = pool(real_prediction)
    replay_checks = []
    for position in replay_positions:
        current = replay[replay_context_positions.index(position)]
        check = compare_replay(current, sealed["routes"]["matched"][position])
        replay_checks.append({"position": position, **check})
        print(json.dumps({"matched_replay_position": position, **check}), flush=True)
        if not check.get("passed", False):
            raise ValueError(f"Matched candidate replay failed at position {position}")
    save(OUT / "worker_preflight.json", {
        "status": "PASSED", "manifest_sha256": sha(MP),
        "lineage_audit": lineage, "matched_candidate_replay": replay_checks,
        "replay_context_positions": replay_context_positions,
        "checkpoint_sha256": sha(checkpoint), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "final_test_opened": False,
    })

    # Keep loading in the parent process so the per-row diagnostics below are
    # the exact tensors fed to the conformer, not copies held by worker forks.
    prediction = predict_dataset(conformer, rows, device, 16, 0)
    candidates = pool(prediction)
    compact = [compact_candidate(record) for record in candidates]
    noise_outputs = [record["control_text"] for record in candidates]
    if len(noise_outputs) != 400 or any(not isinstance(value, str) for value in noise_outputs):
        raise ValueError("Incomplete noise generations")
    diagnostics = [rows.diagnostics[index] for index in range(400)]
    if any(row["padded_tail_nonzero"] != 0 for row in diagnostics):
        raise ValueError("Noise entered the padded tail")
    save(OUT / "candidate_pools_compact.json", {
        "manifest_sha256": sha(MP), "control": CONTROL_NAME,
        "candidates": compact,
    })
    save(OUT / "noise_diagnostics.json", {
        "manifest_sha256": sha(MP), "rng": RNG_ALGORITHM,
        "rows": diagnostics,
    })
    outputs = {
        "matched": panel["outputs"]["matched"],
        CONTROL_NAME: noise_outputs,
    }
    save(OUT / "generations.json", {
        "manifest_sha256": sha(MP), "targets": panel["targets"],
        "groups": panel["groups"], "outputs": outputs,
    })
    reports = {
        name: condition_report(values, panel["targets"])
        for name, values in outputs.items()
    }
    matched_metrics = reports["matched"]["metrics"]
    noise_metrics = reports[CONTROL_NAME]["metrics"]
    uplift = {
        "content_f1_matched_minus_noise": matched_metrics["f1_content"] - noise_metrics["f1_content"],
        "all_word_f1_matched_minus_noise": matched_metrics["f1_words"] - noise_metrics["f1_words"],
        "bleu1_corpus_matched_minus_noise": matched_metrics["bleu1_corpus"] - noise_metrics["bleu1_corpus"],
        "rouge1_f1_matched_minus_noise": matched_metrics["rouge1_f1"] - noise_metrics["rouge1_f1"],
        "wer_beneficial_noise_minus_matched": noise_metrics["wer"] - matched_metrics["wer"],
    }
    result = {
        "experiment_id": "NCM-245",
        "status": "COMPLETED_REGISTERED_NEGATIVE_CONTROL",
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "manifest_sha256": sha(MP),
        "candidate": manifest["candidate"],
        "checkpoint_update": 60000,
        "epoch": "42 completed, partway through 43",
        "rows": 400,
        "control": manifest["control"],
        "conditions": reports,
        "uplift": uplift,
        "compact_candidate_pool_sha256": sha(OUT / "candidate_pools_compact.json"),
        "generations_sha256": sha(OUT / "generations.json"),
        "noise_diagnostics_sha256": sha(OUT / "noise_diagnostics.json"),
        "new_generations": 400,
        "optimizer_updates": 0,
        "formal_scientific_promotion": False,
        "final_test_opened": False,
    }
    save(OUT / "result.json", result)
    if sha(checkpoint) != seal["checkpoint_sha256"]:
        raise ValueError("Parent checkpoint changed during execution")
    print(json.dumps({"status": result["status"], "uplift": uplift}), flush=True)


if __name__ == "__main__":
    main()
