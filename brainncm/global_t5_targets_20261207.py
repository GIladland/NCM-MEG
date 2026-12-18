"""Frozen contextual sentence labels and fixed isometric width matching."""
def global_contextual_target(hidden,attention_mask,special_tokens_mask):
 import torch
 from torch.nn import functional as F
 if hidden.ndim!=3 or hidden.shape[-1]!=512 or attention_mask.shape!=hidden.shape[:2] or special_tokens_mask.shape!=hidden.shape[:2]:raise ValueError('Expected T5-small token states and exact masks')
 if not torch.isfinite(hidden).all():raise ValueError('Nonfinite contextual states')
 keep=attention_mask.bool()&~special_tokens_mask.bool()
 if not keep.any(1).all():raise ValueError('No non-special sentence tokens')
 pooled=(hidden.float()*keep[:,:,None]).sum(1)/keep.sum(1)[:,None]
 if (pooled.norm(dim=-1)<=1e-8).any():raise ValueError('Degenerate contextual mean')
 return F.normalize(pooled,dim=-1)

def isometric1536(values):
 import numpy as np
 a=np.asarray(values,dtype=np.float32)
 if a.ndim!=2 or a.shape[1]!=512 or not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a,axis=1),1.,atol=1e-5):raise ValueError('Expected finite normalized512-dimensional sentence vectors')
 return np.tile(a,(1,3))/np.float32(3**.5)
