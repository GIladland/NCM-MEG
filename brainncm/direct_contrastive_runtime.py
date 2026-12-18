"""DIRECT architecture with separate optional conditioning-ID corruption."""
from .principled_runtime import Models as PrincipledModels
from .contrastive_code_corruption_runtime import Models as CorruptionModels

class Models(CorruptionModels):
    def __init__(self, family, seed, root, vocabulary, device):
        if family not in {'DIRECT_CONTRASTIVE', 'DIRECT_CONTRASTIVE_CC10'}:
            raise ValueError('Unregistered DIRECT contrastive family')
        self.corruption_enabled = family.endswith('_CC10')
        PrincipledModels.__init__(self, 'DIRECT', seed, root, vocabulary, device)
        if self.head is not None or self.bridge.ordered:
            raise ValueError('DIRECT must have no strict head or ordered temporal branch')

    def logits(self, prediction, labels, *, force_null=False, dropout_mask=None):
        forward = CorruptionModels.logits if self.corruption_enabled else PrincipledModels.logits
        return forward(self, prediction, labels, force_null=force_null, dropout_mask=dropout_mask)
