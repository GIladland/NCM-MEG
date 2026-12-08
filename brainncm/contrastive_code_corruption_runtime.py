"""Shared ordered768 ADA contrastive model with training-only code corruption."""
import torch

from .principled_runtime import Models as PrincipledModels
from .soft_prefix import forward_with_soft_prefix
from .conditioning_code_corruption import corrupt_conditioning_codes


class Models(PrincipledModels):
    def __init__(self, family, seed, root, vocabulary, device):
        if family != 'CONTRASTIVE_CC10':
            raise ValueError('Only the registered shared-encoder contrastive CC10 arm')
        super().__init__('O768', seed, root, vocabulary, device)

    def logits(self, prediction, labels, *, force_null=False, dropout_mask=None):
        if not self.decoder.training or not torch.is_grad_enabled():
            return super().logits(prediction, labels, force_null=force_null,
                                  dropout_mask=dropout_mask)
        from train_validation_pilot import inputs_from_codes
        if any(p.requires_grad for p in self.vq.parameters()):
            raise ValueError('Codebooks/text VQ model must remain frozen')
        prefix, mask = self.bridge(prediction, force_null=force_null,
                                   dropout_mask=dropout_mask)
        clean_labels = labels.to(self.device)
        sizes = [embedding.num_embeddings for embedding in self.vq.vq.embeddings]
        conditioning, self.corruption_telemetry = corrupt_conditioning_codes(clean_labels, sizes)
        inputs, _discard_corrupted_labels = inputs_from_codes(self.vq, conditioning, self.decoder)
        return forward_with_soft_prefix(self.decoder, inputs, prefix, mask), prefix
