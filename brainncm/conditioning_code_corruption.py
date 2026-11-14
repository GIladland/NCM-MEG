"""Training input corruption only; clean labels and free generation are unchanged."""
import torch

LEVELS = (4, 6, 10, 14, 20, 26, 32, 40, 48)
PROBABILITY = 0.1


def corrupt_conditioning_codes(labels, codebook_sizes, probability=PROBABILITY):
    if labels.ndim != 2 or labels.shape[1] != sum(LEVELS):
        raise ValueError('Expected all200 original code labels')
    if labels.dtype != torch.long or len(codebook_sizes) != len(LEVELS):
        raise ValueError('Code dtype/codebook schedule changed')
    if not 0 <= probability <= 1:
        raise ValueError('Invalid conditioning-code corruption probability')
    changed = labels.clone()
    telemetry = {}
    offset = 0
    changed_count = 0
    eligible_count = len(labels) * sum(LEVELS[:-1])
    for level, (length, vocabulary) in enumerate(zip(LEVELS, codebook_sizes)):
        clean = labels[:, offset:offset + length]
        if vocabulary < 2 or bool(((clean < 0) | (clean >= vocabulary)).any()):
            raise ValueError('Target ID outside its own frozen codebook')
        count = 0
        if level < len(LEVELS) - 1 and probability > 0:
            mask = torch.rand(clean.shape, device=clean.device) < probability
            # Uniform over V-1 alternatives: selected codes always differ.
            alternative = (clean + torch.randint(1, vocabulary, clean.shape,
                                                  device=clean.device)) % vocabulary
            changed[:, offset:offset + length] = torch.where(mask, alternative, clean)
            count = int(mask.sum())
        telemetry[f'conditioning_code_corruption_level{level}_fraction'] = count / max(1, clean.numel())
        changed_count += count
        offset += length
    telemetry['conditioning_code_corruption_fraction'] = changed_count / max(1, eligible_count)
    return changed, telemetry
