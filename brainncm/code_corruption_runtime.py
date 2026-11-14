"""The noADA COMBINED model with explicitly training-only code corruption."""
import torch
from .no_ada_runtime import Models as NoADAModels
from .soft_prefix import forward_with_soft_prefix
from .conditioning_code_corruption import corrupt_conditioning_codes


class Models(NoADAModels):
    def logits(self, prediction, labels, *, force_null=False, dropout_mask=None):
        if not self.decoder.training or not torch.is_grad_enabled():
            return super().logits(prediction, labels, force_null=force_null,
                                  dropout_mask=dropout_mask)
        if self.no_ada_family != 'NAD_COMBINED':
            raise ValueError('Corruption experiment requires noADA COMBINED')
        from train_validation_pilot import inputs_from_codes
        prefix, mask = self.bridge(prediction, force_null=force_null,
                                   dropout_mask=dropout_mask)
        labels = labels.to(self.device)
        sizes = [embedding.num_embeddings for embedding in self.vq.vq.embeddings]
        conditioning, self.corruption_telemetry = corrupt_conditioning_codes(labels, sizes)
        inputs, _discard_corrupted_labels = inputs_from_codes(self.vq, conditioning, self.decoder)
        return forward_with_soft_prefix(self.decoder, inputs, prefix, mask), prefix
