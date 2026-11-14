"""Suppress redundant capacity checkpoint I/O without touching training state."""
import json
from pathlib import Path
import time

class CapacityCheckpointWriter:
    def __init__(self,delegate,*,manifest_sha256,initial_update,target,interval,evaluation_updates,progress_path=None):
        self.delegate=delegate;self.manifest_sha256=manifest_sha256
        self.initial_update=initial_update;self.target=target;self.interval=interval
        self.evaluation_updates=frozenset(evaluation_updates);self.progress_path=Path(progress_path) if progress_path else None
        if interval<=0 or not 0<=initial_update<target:raise ValueError('invalid fixed cadence')
        self.writes=0;self.suppressed=0;self.write_seconds=0.;self.started=time.monotonic()
    def __call__(self,state,path):
        update=state['update']
        if state['manifest_sha256']!=self.manifest_sha256 or not self.initial_update<=update<=self.target:
            raise ValueError('checkpoint lineage/cursor changed')
        required={'optimizer','scheduler','python_rng','numpy_rng','torch_rng','cuda_rng','order','cursor'}
        if not required<=state.keys():raise ValueError('incomplete resumable state')
        mandatory=update==self.target or update%self.interval==0 or update in self.evaluation_updates
        if mandatory:
            start=time.monotonic();self.delegate(state,path);self.write_seconds+=time.monotonic()-start;self.writes+=1
        else:self.suppressed+=1
        # No tensor/state reference is retained. All caller RNG queries still run.
        if self.progress_path and (mandatory or update%25==0):
            value={'manifest_sha256':self.manifest_sha256,'initial_update':self.initial_update,'latest_update':update,
                   'target':self.target,'mandatory_interval':self.interval,'writes':self.writes,
                   'redundant_writes_suppressed':self.suppressed,'write_seconds':self.write_seconds,
                   'elapsed_seconds':time.monotonic()-self.started,'scientific_recipe_changed':False}
            temporary=self.progress_path.with_suffix('.tmp.json');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(self.progress_path)
        return None
