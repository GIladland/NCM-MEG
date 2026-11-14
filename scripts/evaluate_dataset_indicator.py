"""Same frozen evaluator with domain preserved while only MEG is reassigned."""
import math
import numpy as np
import torch
from brainncm.dataset_indicator import fixed_domain_routes
from brainncm.strict_content_words import strict_content_overlap_metrics, strict_content_tokens
from train_validation_pilot import generate_batched, teacher_forced_loss, subset_metrics, output_diagnostics
from train_capacity import derangements

@torch.no_grad()
def evaluate(
    *,
    net,
    tk,
    bridge,
    val_ada_cpu: torch.Tensor,
    val_codes_cpu: torch.Tensor,
    targets: list[str],
    groups: np.ndarray,
    mean_ada_cpu: torch.Tensor,
    frequency_text: str,
    train_ada_np: np.ndarray,
    val_ada_np: np.ndarray,
    seed: int,
    device: torch.device,
    batch_size: int,
) -> dict[str, object]:
    circular, shuffled, permutation_mode = derangements(groups, seed)
    val_ada = val_ada_cpu.to(device)
    mean_ada = mean_ada_cpu.to(device)
    routes = fixed_domain_routes(val_ada, mean_ada, circular, shuffled)
    outputs = {
        name: generate_batched(net, tk, bridge, condition, batch_size, force_null=force_null)
        for name, (condition, force_null) in routes.items()
    }
    outputs["frequency_prior"] = [frequency_text] * len(targets)
    metrics = {name: strict_content_overlap_metrics(rows, targets) for name, rows in outputs.items()}
    controls = ["circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
    worst = max(controls, key=lambda name: float(metrics[name]["f1"]))

    per_group = {}
    for group in sorted(set(groups.tolist())):
        indices = np.flatnonzero(groups == group)
        per_group[group] = subset_metrics(outputs, targets, indices)

    content_lengths = np.asarray([len(strict_content_tokens(text)) for text in targets])
    length_buckets = {}
    for name, mask in {
        "short_0_7": content_lengths <= 7,
        "medium_8_11": (content_lengths >= 8) & (content_lengths <= 11),
        "long_12_plus": content_lengths >= 12,
    }.items():
        if mask.any():
            length_buckets[name] = subset_metrics(outputs, targets, np.flatnonzero(mask))

    train_unit = train_ada_np / np.maximum(np.linalg.norm(train_ada_np, axis=1, keepdims=True), 1e-12)
    val_unit = val_ada_np / np.maximum(np.linalg.norm(val_ada_np, axis=1, keepdims=True), 1e-12)
    nearest_similarity = np.max(val_unit @ train_unit.T, axis=1)
    per_row_f1 = np.asarray([float(row["f1"]) for row in metrics["matched"]["per_sample"]])
    similarity_f1_correlation = float(np.corrcoef(nearest_similarity, per_row_f1)[0, 1])
    if not math.isfinite(similarity_f1_correlation):
        similarity_f1_correlation = 0.0

    return {
        "strict_f1": {name: float(value["f1"]) for name, value in metrics.items()},
        "strict_precision": {name: float(value["precision"]) for name, value in metrics.items()},
        "strict_recall": {name: float(value["recall"]) for name, value in metrics.items()},
        "worst_control": worst,
        "worst_control_f1": float(metrics[worst]["f1"]),
        "margin": float(metrics["matched"]["f1"]) - float(metrics[worst]["f1"]),
        "positive_margin_groups": sum(float(row["margin"]) > 0 for row in per_group.values()),
        "group_count": len(per_group),
        "per_group": per_group,
        "length_buckets": length_buckets,
        "output_diagnostics": {
            name: output_diagnostics(rows, targets) for name, rows in outputs.items()
        },
        "nearest_train_cosine": {
            "min": float(nearest_similarity.min()),
            "median": float(np.median(nearest_similarity)),
            "max": float(nearest_similarity.max()),
            "matched_f1_correlation": similarity_f1_correlation,
        },
        "outputs": outputs,
        "targets": targets,
        "groups": groups.tolist(),
        "permutation_mode": permutation_mode,
        "circular_index": circular.tolist(),
        "shuffled_index": shuffled.tolist(),
        "validation_teacher_forced_loss": teacher_forced_loss(
            net, tk, bridge, val_ada_cpu, val_codes_cpu, device, batch_size
        ),
    }


