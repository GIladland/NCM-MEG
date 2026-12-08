"""Execution-only object lifetime and wall-budget policy; no training math."""
import hashlib,json,time
from pathlib import Path

class ResidentObjects:
    def __init__(self,rows_factory,model_factory):
        self.rows_factory=rows_factory;self.model_factory=model_factory
        self.datasets={};self.models={};self.row_constructs=0;self.model_constructs=0
    def rows(self,folder,indices=None):
        values=None if indices is None else tuple(map(int,indices))
        key=(str(Path(folder).resolve()),values)
        if key not in self.datasets:
            self.datasets[key]=self.rows_factory(folder,indices);self.row_constructs+=1
        return self.datasets[key]
    def model(self,family,seed,root,vocabulary,device):
        key=(family,int(seed),str(Path(root).resolve()),tuple(vocabulary),str(device))
        if self.models and key not in self.models:raise ValueError('Resident worker cannot switch scientific arms')
        if key not in self.models:
            self.models[key]=self.model_factory(family,seed,root,vocabulary,device);self.model_constructs+=1
        return self.models[key]

def next_boundary(manifest,completed):
    ends=manifest['segment_ends']
    if completed not in ends:raise ValueError('Unregistered completed boundary')
    i=ends.index(completed)
    return ends[i+1] if i+1<len(ends) else None

def enough_time(remaining_seconds,recent_loop_seconds):
    # Reserve re-verification/reload/SDK/checkpoint overhead and a25% loop margin.
    return remaining_seconds>=max(1800.,float(recent_loop_seconds))*1.25+600.

def save(path,value):
    path=Path(path);q=path.with_suffix('.tmp.json');q.write_text(json.dumps(value,indent=2)+'\n');q.replace(path)
