import copy
import random
from pathlib import Path
import numpy as np
import pytest
import torch
from brainncm.checkpoint_cadence import CapacityCheckpointWriter
from brainncm.checkpoint_io import atomic_checkpoint

def state(update):
    return {'manifest_sha256':'bound','update':update,'optimizer':{},'scheduler':{},
            'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
            'cuda_rng':[],'order':[0,1,2,3],'cursor':0}

def test_preserves_all_periodic_evaluation_and_endpoint_writes(tmp_path):
    observed=[]
    writer=CapacityCheckpointWriter(lambda s,p:observed.append(s['update']),manifest_sha256='bound',
        initial_update=0,target=13,interval=5,evaluation_updates=[7,13],progress_path=tmp_path/'progress.json')
    for i in range(1,14):writer(state(i),tmp_path/'resume.pt')
    writer(state(7),tmp_path/'resume.pt')  # Same-update post-evaluation history must also persist.
    assert observed==[5,7,10,13,7]
    assert writer.suppressed==9

def test_writer_does_not_retain_mutable_state(tmp_path):
    seen=[];writer=CapacityCheckpointWriter(lambda s,p:seen.append(copy.deepcopy(s)),manifest_sha256='bound',initial_update=0,target=10,interval=5,evaluation_updates=[])
    s=state(1);writer(s,tmp_path/'x');s['optimizer']['changed']=True
    assert seen==[] and not any(isinstance(v,torch.Tensor) for v in vars(writer).values())

@pytest.mark.parametrize('mutation',[{'manifest_sha256':'other'},{'update':11}])
def test_wrong_lineage_or_budget_is_rejected(tmp_path,mutation):
    writer=CapacityCheckpointWriter(lambda *a:None,manifest_sha256='bound',initial_update=0,target=10,interval=5,evaluation_updates=[])
    s=state(1);s.update(mutation)
    with pytest.raises(ValueError):writer(s,tmp_path/'x')

def test_full_and_throttled_writes_preserve_identical_training_and_rng(tmp_path):
    def run(throttle):
        random.seed(82);np.random.seed(82);torch.manual_seed(82)
        model=torch.nn.Sequential(torch.nn.Linear(3,5),torch.nn.Dropout(.2),torch.nn.Linear(5,1))
        optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
        scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=3,gamma=.8)
        path=tmp_path/('throttled.pt' if throttle else 'original.pt')
        writer=CapacityCheckpointWriter(atomic_checkpoint,manifest_sha256='bound',initial_update=0,target=12,interval=5,evaluation_updates=[7,12]) if throttle else atomic_checkpoint
        for i in range(1,13):
            optimizer.zero_grad();x=torch.randn(4,3)*(1+random.random()+float(np.random.random()));loss=model(x).square().mean();loss.backward();optimizer.step();scheduler.step()
            s=state(i);s.update(model=copy.deepcopy(model.state_dict()),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict());writer(s,path)
        return torch.load(path,weights_only=False)
    left,right=run(False),run(True)
    for k in left['model']:assert torch.equal(left['model'][k],right['model'][k])
    for key,value in left['optimizer']['state'].items():
        for field,v in value.items():
            w=right['optimizer']['state'][key][field]
            assert torch.equal(v,w) if isinstance(v,torch.Tensor) else v==w
    assert left['scheduler']==right['scheduler'] and left['python_rng']==right['python_rng']
    assert np.array_equal(left['numpy_rng'][1],right['numpy_rng'][1])
    assert torch.equal(left['torch_rng'],right['torch_rng'])

def test_setup_does_not_precreate_a_fresh_scientific_output_root(tmp_path):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from run_capacity_checkpoint_cadence import startup_directory
    output=tmp_path/'artifacts'/'NCM-144'
    setup=startup_directory(output,'NCM-144','job123')
    (setup/'probe.json').write_text('{}')
    assert setup.is_dir() and not output.exists()
    # This is the original trainer's fresh-start boundary, with no overwrite.
    output.mkdir(parents=True,exist_ok=False)
    assert output.is_dir()
