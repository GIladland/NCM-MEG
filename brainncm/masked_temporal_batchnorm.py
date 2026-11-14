"""BatchNorm using valid MEG time positions; no conditioning or decoder changes."""
import torch
from torch import nn


class MaskedTemporalBatchNorm(nn.BatchNorm1d):
    valid_time = None

    def forward(self, x):
        mask = self.valid_time
        if mask is None or x.ndim != 3 or mask.shape != (x.shape[0], x.shape[2]):
            raise ValueError('explicit valid-time mask required')
        if mask.dtype != torch.bool or mask.device != x.device:
            raise ValueError('mask dtype/device mismatch')
        # Preserve the original numerical path whenever no masking is needed,
        # and in eval mode where fitted running statistics already apply.
        if bool(mask.all()) or (not self.training and self.track_running_stats):
            return super().forward(x)
        count = int(mask.sum())
        if count <= 1:
            raise ValueError('at least two valid temporal positions required')
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        z = x.to(dtype)
        keep = mask[:, None, :]
        mean = torch.where(keep, z, torch.zeros_like(z)).sum((0, 2)) / count
        centered = torch.where(keep, z - mean[None, :, None], torch.zeros_like(z))
        variance = centered.square().sum((0, 2)) / count
        if self.training and self.track_running_stats:
            with torch.no_grad():
                self.num_batches_tracked.add_(1)
                momentum = 1.0 / int(self.num_batches_tracked) if self.momentum is None else self.momentum
                self.running_mean.lerp_(mean.detach().to(self.running_mean.dtype), momentum)
                unbiased = variance.detach() * (count / (count - 1))
                self.running_var.lerp_(unbiased.to(self.running_var.dtype), momentum)
        y = (z - mean[None, :, None]) * torch.rsqrt(variance[None, :, None] + self.eps)
        if self.affine:
            y = y * self.weight.to(dtype)[None, :, None] + self.bias.to(dtype)[None, :, None]
        return y.to(x.dtype)


def replace_temporal_bn(model):
    """Keep original state keys, affine parameters, buffers and initialization RNG."""
    names = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.BatchNorm1d) or not name.startswith(('frontend.', 'layers.')):
            continue
        parent = model
        parts = name.split('.')
        for part in parts[:-1]:
            parent = getattr(parent, part)
        new = MaskedTemporalBatchNorm(module.num_features, eps=module.eps, momentum=module.momentum,
            affine=module.affine, track_running_stats=module.track_running_stats,
            device=next(module.parameters(), module.running_mean).device,
            dtype=next(module.parameters(), module.running_mean).dtype)
        new.load_state_dict(module.state_dict(), strict=True)
        new.train(module.training)
        if module.affine:
            new.weight.requires_grad_(module.weight.requires_grad)
            new.bias.requires_grad_(module.bias.requires_grad)
        setattr(parent, parts[-1], new)
        names.append(name)
    if not names:
        raise ValueError('no temporal BatchNorm found')
    return names


def masked_conformer_class(base):
    class MaskedConformer(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.masked_temporal_bn_names = replace_temporal_bn(self)

        def forward(self, inputs, subjects, functional=False, segments_length=None):
            if segments_length is None:
                raise ValueError('true MEG lengths required')
            stride = self.frontend[0].stride[0]
            output_len = (inputs.shape[-1] + stride - 1) // stride
            mask = self._downsample_mask(segments_length, input_len=inputs.shape[-1],
                output_len=output_len, stride=stride, device=inputs.device)
            if mask is None or mask.all(1).any():
                raise ValueError('empty valid MEG sequence')
            modules = [m for m in self.modules() if isinstance(m, MaskedTemporalBatchNorm)]
            if any(m.valid_time is not None for m in modules):
                raise ValueError('nested mask context')
            for m in modules:
                m.valid_time = ~mask
            try:
                return super().forward(inputs, subjects, functional=functional, segments_length=segments_length)
            finally:
                for m in modules:
                    m.valid_time = None
    return MaskedConformer


def MaskedConformerBrainModel(*args, **kwargs):
    # Import only after the scientific launcher sets its original encoder path.
    from brainmagick.brain_model import ConformerBrainModel
    return masked_conformer_class(ConformerBrainModel)(*args, **kwargs)
