"""Fresh NCM arms with no ADA target, fitted ADA ancestor, or ADA objective."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ordered_prefix import ordered_bins
from .principled_runtime import Models as OriginalModels, Prefix


class TemporalPrefix(nn.Module):
    """The existing ordered768 side bridge alone: eight temporal tokens."""
    def __init__(self, seed):
        super().__init__()
        original = Prefix('O768', seed)
        self.side = original.side
        self.null_side = original.null_side
        self.width, self.prefix_len = 384, 512

    def forward(self, prediction, *, force_null=False, dropout_mask=None):
        if prediction.ndim != 2 or prediction.shape[1] != 1536:
            raise ValueError('Temporal input must be eight192-D MEG bins')
        active = self.side(prediction).view(-1, 8, 384)
        null = self.null_side.expand(len(prediction), -1, -1)
        if force_null:
            active = null
        elif dropout_mask is not None:
            active = torch.where(dropout_mask[:, None, None], null, active)
        mask = torch.arange(512, device=active.device)[None] >= 8
        return F.pad(active, (0, 0, 0, 504)), mask.expand(len(active), -1)


class Models(OriginalModels):
    def __init__(self, family, seed, root, vocabulary, device):
        mapping = {'NAD_COMBINED': 'O768', 'NAD_POOLED': 'DIRECT',
                   'NAD_TEMPORAL': 'O768'}
        if family not in mapping:
            raise ValueError('Unknown no-ADA architecture')
        super().__init__(mapping[family], seed, root, vocabulary, device)
        self.no_ada_family = family
        if family == 'NAD_TEMPORAL':
            packed = self.encoder
            packed.capture.pre.remove()
            packed.capture.post.remove()
            self.encoder = packed.encoder
            # This arm ends at the Conformer sequence. Unused pooling/output
            # modules are present only to preserve fresh initialization identity.
            for name in ('pool_attn', 'output_norm', 'output', 'projection_head'):
                getattr(self.encoder, name).requires_grad_(False)
            self.encoder.query.requires_grad_(False)
            self.bridge = TemporalPrefix(seed).to(device)
            self.head = None
        self.groups = {'conformer': [p for p in self.encoder.parameters() if p.requires_grad],
                       'bridge': list(self.bridge.parameters()),
                       'decoder': list(self.decoder.parameters())}
        if self.head is not None:
            self.groups['head'] = list(self.head.parameters())
        self.modules = [self.encoder, self.bridge, self.decoder] + (
            [self.head] if self.head is not None else [])

    def predict(self, signals, lengths):
        if self.no_ada_family != 'NAD_TEMPORAL':
            return super().predict(signals, lengths)
        encoder = self.encoder
        signals = signals.to(self.device)
        subjects = torch.zeros(len(signals), dtype=torch.long, device=self.device)
        x = encoder.project(signals.transpose(1, 2)).transpose(1, 2)
        x = encoder.subject_layer(x, subjects)
        x = encoder.frontend(x).transpose(1, 2)
        mask = encoder._downsample_mask(lengths, input_len=signals.shape[-1],
            output_len=x.shape[1], stride=encoder.frontend[0].stride[0], device=x.device)
        for layer in encoder.layers:
            x = layer(x, key_padding_mask=mask)
        return ordered_bins(x, mask).flatten(1).float()


class Rows:
    """Read raw MEG and text labels; never open embeddings_ada.npy."""
    def __init__(self, folder, indices=None):
        from brainmosaic_sherlock_chunks import LazySignals
        self.reader = LazySignals(folder / 'signals.json', max_cache_gb=2)
        self.indices = np.arange(len(self.reader)) if indices is None else np.asarray(indices)
        with np.load(folder / 'metadata.npz', allow_pickle=False) as z:
            self.sentences = z['sentence'][self.indices].astype(str).tolist()
            self.groups = z['group'][self.indices].astype(str).tolist()
        self.durations = [(self.reader.rows[int(i)]['end_sample'] -
                           self.reader.rows[int(i)]['start_sample']) / 250 for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = int(self.indices[i])
        row = self.reader.rows[j]
        # Compatibility slot only; the no-ADA trainer never consumes it.
        return (torch.as_tensor(self.reader[j], dtype=torch.float32), torch.tensor(0.),
                i, row['end_sample'] - row['start_sample'])
