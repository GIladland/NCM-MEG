"""Synthetic preflight, executed on a worker before any scientific update."""
import math
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from brainncm.content_word_auxiliary import ContentWordHead, balanced_presence_loss, build_vocabulary, word_targets
from brainncm.checkpoint_io import atomic_checkpoint
torch.set_num_threads(2);torch.manual_seed(82)
before=torch.get_rng_state().clone();head=ContentWordHead(3)
assert torch.equal(before,torch.get_rng_state())
prefix=torch.randn(3,512,384,requires_grad=True)
targets=torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,0.]])
keep=torch.tensor([True,False,True])
loss=balanced_presence_loss(head(prefix),targets,keep);loss.backward()
assert torch.isfinite(loss) and head.weight.grad.norm()>0
assert prefix.grad[0,:16].norm()>0 and prefix.grad[1:].count_nonzero()==0
assert prefix.grad[:,16:].count_nonzero()==0
assert build_vocabulary(['red letter letter','sealed letter'])==['letter']
assert word_targets(['letter letter','Holmes'],['letter']).tolist()==[[1.],[0.]]
with tempfile.TemporaryDirectory() as folder:
    path=Path(folder)/'resume.pt';atomic_checkpoint({'head':head.state_dict()},path)
    copy=ContentWordHead(3);copy.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['head'])
    assert torch.equal(head(prefix.detach()),copy(prefix.detach()))
    original=path.read_bytes();save=torch.save
    def broken(state,f):f.write(b'incomplete');raise OSError('synthetic ENOSPC')
    try:
        torch.save=broken
        try:atomic_checkpoint({},path)
        except OSError:pass
        else:raise AssertionError('expected failed write')
    finally:torch.save=save
    assert path.read_bytes()==original
print('PASS: vocabulary, RNG, lexical gradients, dropped rows, replay, failed-write preservation')
