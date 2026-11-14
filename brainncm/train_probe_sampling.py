"""Outcome-independent training-recording selection for the frozen probe."""
import numpy as np


def select_probe(groups,rows=512,seed=82):
    groups=np.asarray(groups,dtype=str);rng=np.random.default_rng(seed);selected=[]
    if rows>len(groups):raise ValueError('probe exceeds training population')
    for group in sorted(set(groups)):
        candidates=np.flatnonzero(groups==group)
        if len(candidates)<2:raise ValueError('training recording cannot derange')
        selected.extend(rng.choice(candidates,2,replace=False).tolist())
    if len(selected)>rows:raise ValueError('too many recording groups for declared probe')
    used=set(selected);remaining=np.asarray([i for i in range(len(groups)) if i not in used])
    selected.extend(rng.choice(remaining,rows-len(selected),replace=False).tolist())
    return np.asarray(sorted(selected),dtype=np.int64)
