"""Loss-matched DIRECT/O768; p05 affects gradient-training code inputs only."""
import torch
from .principled_runtime import Models as Base
from .soft_prefix import forward_with_soft_prefix
from .conditioning_code_corruption import corrupt_conditioning_codes

ARCHITECTURES={'DIRECT_CC05':'DIRECT','O768_CC05_NOAUX':'O768'}
class Models(Base):
    def __init__(self,family,seed,root,vocabulary,device):
        if family not in ARCHITECTURES:raise ValueError('Unregistered p05 architecture')
        super().__init__(ARCHITECTURES[family],seed,root,vocabulary,device)
        self.head=None
        self.groups={'conformer':list(self.encoder.parameters()),'bridge':list(self.bridge.parameters()),'decoder':list(self.decoder.parameters())}
        self.modules=[self.encoder,self.bridge,self.decoder]
        if self.bridge.ordered!=(ARCHITECTURES[family]=='O768'):raise ValueError('Architecture route changed')
    def logits(self,prediction,labels,*,force_null=False,dropout_mask=None):
        if not self.decoder.training or not torch.is_grad_enabled():
            return super().logits(prediction,labels,force_null=force_null,dropout_mask=dropout_mask)
        from train_validation_pilot import inputs_from_codes
        if any(p.requires_grad for p in self.vq.parameters()):raise ValueError('VQ/codebook weights must remain frozen')
        prefix,mask=self.bridge(prediction,force_null=force_null,dropout_mask=dropout_mask)
        clean=labels.to(self.device);sizes=[v.num_embeddings for v in self.vq.vq.embeddings]
        conditioning,self.corruption_telemetry=corrupt_conditioning_codes(clean,sizes,probability=.05)
        inputs,_discard_corrupted_labels=inputs_from_codes(self.vq,conditioning,self.decoder)
        return forward_with_soft_prefix(self.decoder,inputs,prefix,mask),prefix
