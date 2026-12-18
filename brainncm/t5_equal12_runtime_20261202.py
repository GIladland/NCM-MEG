"""Fresh T5-small with shared MEG semantic12 and ordered temporal12 inputs.

The two routes consume exactly the original packed prediction: normalized
1536-dimensional semantic output and eight true-length-masked 192-dimensional
frame-bin means. Both bridges produce twelve 512-dimensional T5 input tokens.
There is no VQ model, word auxiliary, CTC head, or target-conditioned generation
route. Scientific registration, objective and stage admission belong to the
separate manifest-bound trainer/controller.
"""

import torch
from torch import nn

from .ordered_prefix import ordered_bins
from .principled_runtime import Models as OriginalModels, evaluation
from .qwen8b_11k_runtime_20261130 import prepare_training
from .soft_prefix import ADASoftPrefix


FAMILY = "T5_EQUAL12_ORDERED_ADA38"
SEMANTIC_DIM = 1536
TEMPORAL_BINS = 8
FRAME_DIM = 192
PREFIX_TOKENS = 24
T5_WIDTH = 512


class EqualMixedT5Prefix(nn.Module):
    """Same input information and 12/12 slot allocation as the NCM comparator."""

    def __init__(self, seed=82):
        super().__init__()
        self.ordered = True
        self.t5 = True
        self.width = T5_WIDTH
        self.prefix_len = PREFIX_TOKENS
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(12000 + seed)
            self.semantic = ADASoftPrefix(
                prefix_tokens=12, vq_dim=T5_WIDTH, prefix_len=PREFIX_TOKENS
            )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(13000 + seed)
            self.side = nn.Sequential(
                nn.LayerNorm(TEMPORAL_BINS * FRAME_DIM),
                nn.Linear(TEMPORAL_BINS * FRAME_DIM, 768),
                nn.GELU(),
                nn.Linear(768, 12 * T5_WIDTH),
            )
            self.null_side = nn.Parameter(torch.randn(1, 12, T5_WIDTH) * .02)

    def forward(self, prediction, *, force_null=False, dropout_mask=None):
        if prediction.ndim != 2 or prediction.shape[1] != 2 * SEMANTIC_DIM:
            raise ValueError("Expected MEG-predicted semantic1536 and temporal8x192")
        if dropout_mask is not None and (
            dropout_mask.dtype != torch.bool
            or dropout_mask.shape != (len(prediction),)
            or dropout_mask.device != prediction.device
        ):
            raise ValueError("Expected a boolean row dropout mask on the prediction device")
        semantic, _ = self.semantic(
            prediction[:, :SEMANTIC_DIM],
            force_null=force_null,
            dropout_mask=dropout_mask,
        )
        side = self.side(prediction[:, SEMANTIC_DIM:]).reshape(-1, 12, T5_WIDTH)
        null = self.null_side.expand(len(prediction), -1, -1).to(side.dtype)
        if force_null:
            side = null
        elif dropout_mask is not None:
            side = torch.where(dropout_mask[:, None, None], null, side)
        prefix = torch.cat((semantic[:, :12], side), dim=1)
        padding_mask = torch.zeros(
            (len(prediction), PREFIX_TOKENS), dtype=torch.bool, device=prediction.device
        )
        return prefix, padding_mask


class Models(OriginalModels):
    """Released T5 decoder, fresh shared encoder and fresh equal12 bridges."""

    def __init__(self, family, seed, root, vocabulary, device):
        if family != FAMILY:
            raise ValueError("Wrong T5 equal12 family")
        super().__init__("T5O768", seed, root, vocabulary, device)
        self.family = family
        self.bridge = EqualMixedT5Prefix(seed).to(device)
        # The old runtime constructs an independently initialized presence head;
        # this recipe discards it before any optimizer, forward or checkpoint.
        self.head = None
        self.groups = {
            "conformer": list(self.encoder.parameters()),
            "bridge": list(self.bridge.parameters()),
            "decoder": list(self.decoder.parameters()),
        }
        self.modules = [self.encoder, self.bridge, self.decoder]
        ids = [id(parameter) for group in self.groups.values() for parameter in group]
        if len(ids) != len(set(ids)) or self.vq is not None or not self.t5:
            raise ValueError("T5 trainable groups overlap or contain a VQ model")
        if self.decoder.config.d_model != T5_WIDTH or self.encoder.mode != "ordered":
            raise ValueError("Released T5 width or ordered MEG route differs")


def verify_prefix_route(models, signals, lengths):
    """Observe the actual encoder bins and verify route isolation on train rows.

    This read-only production check preserves the callers' module modes and
    training RNG. The separate GPU proof verifies token-CE/contrastive gradients,
    fresh initialization and full optimizer/scheduler/RNG continuation.
    """
    if models.family != FAMILY or models.encoder.mode != "ordered" or not len(signals):
        raise ValueError("Expected a nonempty T5 equal12 ordered training fixture")
    if models.head is not None or models.vq is not None or list(models.groups) != [
        "conformer", "bridge", "decoder"
    ]:
        raise ValueError("Unexpected head, VQ or trainable module group")
    captured = []

    def observe(_module, args, kwargs):
        captured.append((args[1].detach().clone(), kwargs["key_padding_mask"].detach().clone()))

    with evaluation(models.modules):
        handle = models.encoder.encoder.pool_attn.register_forward_pre_hook(
            observe, with_kwargs=True
        )
        try:
            prediction = models.predict(signals, lengths)
        finally:
            handle.remove()
        if len(captured) != 1 or prediction.shape != (len(signals), 2 * SEMANTIC_DIM):
            raise ValueError("Original packed MEG capture shape or multiplicity changed")
        sequence, frame_mask = captured[0]
        bins = ordered_bins(sequence, frame_mask, bins=TEMPORAL_BINS).flatten(1).float()
        if not torch.equal(prediction[:, SEMANTIC_DIM:], bins):
            raise ValueError("Temporal route differs from eight chronological masked means")
        if not torch.allclose(prediction[:, :SEMANTIC_DIM].norm(dim=1),
                              prediction.new_ones(len(prediction)), atol=1e-5, rtol=1e-5):
            raise ValueError("Semantic MEG prediction is not normalized")
        prefix, mask = models.bridge(prediction)
        changed_side = prediction.clone()
        changed_side[:, SEMANTIC_DIM:] = prediction[:, SEMANTIC_DIM:].flip(1)
        changed_semantic = prediction.clone()
        changed_semantic[:, :SEMANTIC_DIM] = prediction[:, :SEMANTIC_DIM].flip(1)
        temporal_changed, temporal_mask = models.bridge(changed_side)
        semantic_changed, semantic_mask = models.bridge(changed_semantic)
        null, null_mask = models.bridge(prediction, force_null=True)
        changed_null, _ = models.bridge(changed_side, force_null=True)
        dropped, drop_mask = models.bridge(
            prediction,
            dropout_mask=torch.ones(len(prediction), dtype=torch.bool, device=prediction.device),
        )
        if (prefix.shape != (len(signals), PREFIX_TOKENS, T5_WIDTH)
                or any(m.dtype != torch.bool or m.shape != (len(signals), PREFIX_TOKENS)
                       or bool(m.any())
                       for m in (mask, temporal_mask, semantic_mask, null_mask, drop_mask))
                or not torch.equal(prefix[:, :12], temporal_changed[:, :12])
                or not torch.equal(prefix[:, 12:], semantic_changed[:, 12:])
                or torch.equal(prefix[:, 12:], temporal_changed[:, 12:])
                or torch.equal(prefix[:, :12], semantic_changed[:, :12])
                or not torch.equal(null, changed_null)
                or not torch.equal(null, dropped)):
            raise ValueError("Equal12 semantic/temporal token routes, mask or null controls differ")

    return {
        "eight_ordered_masked_means_exact": True,
        "normalized_semantic_prediction": True,
        "semantic12_and_temporal12_isolated": True,
        "T5_prefix_shape": [len(signals), PREFIX_TOKENS, T5_WIDTH],
        "all24_prefix_positions_active": True,
        "null_equals_complete_condition_dropout": True,
        "trainable_parameter_counts": {
            group: sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
            for group, parameters in models.groups.items()
        },
    }
