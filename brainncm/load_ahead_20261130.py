"""Lossless input packing and explicit four-GPU execution policy only."""
from collections import OrderedDict
import hashlib
import numpy as np
PROJECT_GPU_CAP=4
TRAIN_GPU_CAP=4

def resource_ok(jobs):
 return len(jobs)<=PROJECT_GPU_CAP and sum(name.startswith('NAD_') for _,name in jobs)<=TRAIN_GPU_CAP

class PackedSignals:
 """Original reader metadata/cache semantics, byte-identical float16 input rows."""
 def __init__(self,base,packed):
  if packed.dtype!=np.float16 or packed.shape!=(len(base.rows),306,base.padded_samples):raise ValueError('Packed input shape/dtype differs')
  self.base=base;self.packed=packed
 def __getattr__(self,name):return getattr(self.base,name)
 @property
 def limit(self):return self.base.limit
 @limit.setter
 def limit(self,value):self.base.limit=value
 def __getitem__(self,index):
  index=int(index)
  if index in self.base.cache:
   self.base.cache.move_to_end(index);return self.base.cache[index]
  value=self.packed[index]
  while self.base.cache and self.base.cache_bytes+value.nbytes>self.base.limit:
   _,old=self.base.cache.popitem(last=False);self.base.cache_bytes-=old.nbytes
  if value.nbytes<=self.base.limit:self.base.cache[index]=value;self.base.cache_bytes+=value.nbytes
  return value

def ordered_signal_hash(reader,indices):
 h=hashlib.sha256()
 for i in indices:h.update(str(int(i)).encode());h.update(reader[int(i)].tobytes())
 return h.hexdigest()
