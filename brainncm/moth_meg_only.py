"""Training-only MOTH MEG view for frozen decoding; no ADA/code array is loaded."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

class MothMEGOnlyRows(Dataset):
    def __init__(self,root,indices):
        root=Path(root);self.indices=np.asarray(indices,dtype=np.int64)
        self.meg=np.load(root/'moth_train_meg_fp16.npy',mmap_mode='r')
        self.lengths=np.load(root/'moth_train_lengths_int32.npy',mmap_mode='r')
        with np.load(root/'moth_train_metadata.npz',allow_pickle=True) as z:
            self.sentences_all=np.asarray(z['sentence']).astype(str)
            fields=[np.asarray(z[k]).astype(str) for k in ['subject','session','task','run']]
        self.groups_all=np.asarray(['moth:'+':'.join(x) for x in zip(*fields)])
        if len({len(self.meg),len(self.lengths),len(self.sentences_all),len(self.groups_all)})!=1:raise ValueError('MOTH lengths differ')
        if np.any(self.indices<0) or np.any(self.indices>=len(self.meg)):raise IndexError('MOTH training index')
    def __len__(self):return len(self.indices)
    def __getitem__(self,item):
        i=int(self.indices[item]);return torch.from_numpy(np.asarray(self.meg[i],dtype=np.float32)),torch.zeros(1),item,int(self.lengths[i])
    @property
    def sentences(self):return self.sentences_all[self.indices].tolist()
    @property
    def groups(self):return self.groups_all[self.indices]
