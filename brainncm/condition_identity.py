"""Preserve exact score cancellation for mathematically identical conditions."""
import torch


def training_mean_prefix(bridge, values, mean, prefix, mask, *, force_null=False):
    reference=mean.to(device=values.device).expand_as(values)
    same=(not force_null and values.dtype==reference.dtype and torch.equal(values,reference))
    # Identical MEG conditions must use the same computed prefix. Recomputing
    # a broadcast tensor can select a different floating-point kernel/layout.
    # This is exact input identity, never an approximate similarity threshold.
    if same:
        return prefix,mask,True
    other,other_mask=bridge(reference)
    return other,other_mask,False
