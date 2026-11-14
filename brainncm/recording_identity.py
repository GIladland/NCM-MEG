"""Portable raw-recording guards: NFS device numbers are host-local."""
from pathlib import Path


def training_identities(records):
    current=set()
    for record in records:
        path=Path(record['path']).resolve(strict=True);stat=path.stat()
        # Canonical pathname anchors the volume; inode/size/mtime are stable
        # across workers. st_dev identifies mounts only on the current host.
        if str(path)!=record['path'] or (stat.st_ino,stat.st_size,stat.st_mtime_ns)!=(record['inode'],record['bytes'],record['mtime_ns']):
            raise ValueError('Canonical training recording changed')
        current.add((stat.st_dev,stat.st_ino))
    if len(current)!=len(records):raise ValueError('Aliased training recording counted twice')
    return current


def exclude_held(training_current,held_paths):
    for filename in held_paths:
        stat=Path(filename).resolve(strict=True).stat()
        if (stat.st_dev,stat.st_ino) in training_current:
            raise ValueError('Held raw alias overlaps a fitted normalization ancestor')
