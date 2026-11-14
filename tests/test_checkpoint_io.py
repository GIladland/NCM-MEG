import torch
import pytest
from brainncm.checkpoint_io import atomic_checkpoint

def test_success_and_failed_write_preserve_previous_checkpoint(tmp_path,monkeypatch):
    p=tmp_path/'resume.pt'
    atomic_checkpoint({'update':7,'value':torch.arange(4)},p)
    before=p.read_bytes()
    def fail(state,f):
        f.write(b'partial')
        raise OSError('simulated full filesystem')
    monkeypatch.setattr(torch,'save',fail)
    with pytest.raises(OSError):atomic_checkpoint({'update':8},p)
    assert p.read_bytes()==before
    assert torch.load(p,weights_only=True)['update']==7
