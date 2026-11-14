"""Commit checkpoints only after a flushed, structurally complete archive exists."""
import os
from pathlib import Path
import zipfile
import torch

def atomic_checkpoint(state,path):
    path=Path(path); temporary=path.with_suffix('.tmp.pt')
    with temporary.open('wb') as f:
        torch.save(state,f)
        f.flush()
        os.fsync(f.fileno())
    with zipfile.ZipFile(temporary) as archive:
        if not any(name.endswith('/data.pkl') for name in archive.namelist()):
            raise RuntimeError('incomplete checkpoint archive')
    temporary.replace(path)
