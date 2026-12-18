"""Isolated training-only subword CTC head; not wired into a registered run."""
import torch
from torch import nn
from torch.nn import functional as F

from .subword_ctc_preflight import VOCABULARY_SIZE


class TemporalSubwordCTC(nn.Module):
    """GPT-2 token IDs are shifted by one; zero is the dedicated CTC blank."""

    def __init__(self, width=192, seed=17082):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.projection = nn.Linear(width, VOCABULARY_SIZE + 1)

    def loss(self, sequence, padding_mask, token_rows):
        if sequence.ndim != 3 or sequence.shape[-1] != self.projection.in_features:
            raise ValueError('Expected [batch, frames, temporal width]')
        if padding_mask.dtype != torch.bool or padding_mask.shape != sequence.shape[:2]:
            raise ValueError('Expected a boolean frame-padding mask')
        batch, frames = sequence.shape[:2]
        if len(token_rows) != batch:
            raise ValueError('Each signal requires one training-only token row')
        lengths = (~padding_mask).sum(dim=1)
        expected = torch.arange(frames, device=padding_mask.device)[None, :] >= lengths[:, None]
        if not torch.equal(padding_mask, expected) or bool((lengths <= 0).any()):
            raise ValueError('Empty or noncontiguous true-length mask')
        flat = []
        sizes = []
        for row, length in zip(token_rows, lengths.tolist()):
            ids = list(row)
            if not ids or any(not isinstance(t, int) or not 0 <= t < VOCABULARY_SIZE for t in ids):
                raise ValueError('Empty or invalid GPT-2 target')
            needed = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
            if needed > length:
                raise ValueError('CTC target requires more valid frames than supplied')
            sizes.append(len(ids))
            flat.extend(t + 1 for t in ids)
        logits = self.projection(sequence).float()
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError('Nonfinite CTC logits')
        token_lengths = torch.tensor(sizes, dtype=torch.long)
        losses = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1),
                            torch.tensor(flat, device=logits.device, dtype=torch.long),
                            lengths.detach().cpu(), token_lengths,
                            blank=0, reduction='none', zero_infinity=False)
        if not bool(torch.isfinite(losses).all()):
            raise FloatingPointError('Nonfinite CTC loss')
        # Fix reduction explicitly; neither long sentences nor impossible rows vanish.
        return (losses / token_lengths.to(losses.device)).mean()
