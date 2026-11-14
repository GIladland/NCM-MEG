"""MEG-only ordered bypass alongside the ordinary predicted-semantic prefix."""
import functools
import torch
from torch import nn
from torch.nn import functional as F
from .temporal_memory import ConformerCapture


def ordered_bins(sequence, mask, bins=8):
    """Mean consecutive valid frames; short windows use overlapping intervals.

    Only within-window frame order and the encoder's true-length mask enter.
    Padding values and acquisition timestamps are never features.
    """
    if sequence.ndim != 3 or mask.shape != sequence.shape[:2] or mask.dtype != torch.bool:
        raise ValueError('Invalid temporal sequence/mask')
    lengths = (~mask).sum(1)
    if (lengths == 0).any():
        raise ValueError('Empty MEG window')
    expected = torch.arange(mask.shape[1], device=mask.device)[None] >= lengths[:, None]
    if not torch.equal(mask, expected):
        raise ValueError('Expected contiguous true-length mask')
    rows = []
    for row, length in zip(sequence, lengths.tolist()):
        rows.append(torch.stack([row[(i * length) // bins:
            max((i * length) // bins + 1, ((i + 1) * length + bins - 1) // bins)].mean(0)
            for i in range(bins)]))
    return torch.stack(rows)


class PackedMEG(nn.Module):
    """One fresh encoder; serialize both routes in each shuffled control row."""
    def __init__(self, encoder, mode):
        super().__init__()
        if mode not in {'pooled', 'ordered'}:
            raise ValueError(mode)
        self.encoder = encoder
        self.mode = mode
        self.capture = ConformerCapture(encoder)

    def forward(self, signals, **kwargs):
        semantic = F.normalize(self.encoder(signals, **kwargs).float(), dim=-1)
        sequence, pooled, mask = self.capture.take()
        side = ordered_bins(sequence, mask) if self.mode == 'ordered' else pooled.expand(-1, 8, -1)
        return torch.cat([semantic, side.flatten(1).float()], dim=-1)


class HybridPrefix(nn.Module):
    def __init__(self, semantic_bridge, width):
        super().__init__()
        self.semantic = semantic_bridge
        self.width = int(width)
        if width not in {768, 3072} or semantic_bridge.prefix_tokens != 16:
            raise ValueError('Unregistered hybrid dimensions')
        # Same shared modules and training RNG in every arm; fresh side branch.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11082)
            self.side = nn.Sequential(nn.LayerNorm(8 * 192), nn.Linear(8 * 192, width),
                                      nn.GELU(), nn.Linear(width, 8 * 384))
            self.null_side = nn.Parameter(torch.randn(1, 8, 384) * .02)

    def forward(self, predicted, *, force_null=False, dropout_mask=None):
        if predicted.ndim != 2 or predicted.shape[1] != 3072:
            raise ValueError('Expected packed MEG semantic1536 + temporal8x192')
        semantic, _ = self.semantic(predicted[:, :1536], force_null=force_null,
                                    dropout_mask=dropout_mask)
        extra = self.side(predicted[:, 1536:]).reshape(-1, 8, 384)
        null = self.null_side.expand(len(predicted), -1, -1).to(extra.dtype)
        if force_null:
            extra = null
        elif dropout_mask is not None:
            if dropout_mask.shape != (len(predicted),):
                raise ValueError('Invalid row dropout mask')
            extra = torch.where(dropout_mask[:, None, None], null, extra)
        active = torch.cat([semantic[:, :16], extra], dim=1)
        prefix = F.pad(active, (0, 0, 0, self.semantic.prefix_len - 24))
        mask = torch.arange(self.semantic.prefix_len, device=predicted.device)[None] >= 24
        return prefix, mask.expand(len(predicted), -1)


@torch.no_grad()
def predict_dataset(conformer, dataset, device, batch_size, workers):
    from torch.utils.data import DataLoader
    from train_dataset_indicator import collate
    conformer.eval()
    values = []
    for signals, _labels, _positions, lengths in DataLoader(dataset, batch_size=batch_size,
            shuffle=False, num_workers=workers, pin_memory=True, collate_fn=collate):
        subjects = torch.zeros(len(signals), dtype=torch.long, device=device)
        values.append(conformer(signals.to(device), subjects=subjects, functional=False,
                                segments_length=lengths).float().cpu())
    return torch.cat(values)


def training_step(**kwargs):
    # The unchanged objective acts on the first1536 predicted semantic features;
    # generation gets both MEG branches. Never concatenate a target ADA vector.
    return _training_kernel()(**kwargs)


@functools.lru_cache(maxsize=1)
def _training_kernel():
    import inspect
    from .joint_lexical_objective import training_step as original
    from . import joint_lexical_objective as namespace
    source = inspect.getsource(original)
    old = 'predicted=F.normalize(conformer(signal,subjects=subjects,functional=False,segments_length=lengths[start:stop]).float(),dim=-1)'
    if source.count(old) != 1:
        raise ValueError('Objective encoder site changed')
    source = source.replace(old, 'predicted=conformer(signal,subjects=subjects,functional=False,segments_length=lengths[start:stop]).float()')
    source = source.replace('F.cosine_similarity(predicted,', 'F.cosine_similarity(predicted[:, :1536],')
    source = source.replace('contrastive(predicted,ada,', 'contrastive(predicted[:, :1536],ada,')
    ns = dict(vars(namespace))
    exec(compile(source, 'ordered_prefix_training', 'exec'), ns)
    return ns['training_step']
