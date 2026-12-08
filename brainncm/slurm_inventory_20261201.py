"""One scheduler snapshot: a finished job cannot invalidate a later detail query."""
import re
import subprocess
import time


def gpu_inventory(root, *, runner, attempts=3, pause=time.sleep):
    for attempt in range(attempts):
        try:
            raw = runner(['squeue', '-M', 'htc', '-h', '-u', 'glandau',
                          '-o', '%i|%j|%Z|%b|%T'])
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if attempt + 1 == attempts:
                raise
            pause(2)
    else:
        raise ValueError('A scheduler inventory requires at least one attempt')
    jobs = []
    for line in raw.splitlines():
        fields = line.split('|')
        if len(fields) != 5:
            raise ValueError('Malformed scheduler inventory; admission closed')
        jid, name, workdir, gres, state = fields
        if workdir != str(root):
            continue
        if not jid or not state or not gres:
            raise ValueError('Incomplete project scheduler inventory')
        if gres in ('N/A', '(null)', 'none'):
            continue
        if not re.search(r'(?:^|,)gpu:', gres):
            raise ValueError('Unknown project resource request: ' + gres)
        if not name.startswith(('PNT_', 'NAD_')):
            raise ValueError('Unregistered competing project GPU: ' + name)
        # Existing registered workers each request one GPU. Fail closed if this
        # ceases to hold instead of counting a multi-GPU request as one slot.
        parts = gres.split(',')
        if len(parts) != 1 or not re.fullmatch(r'gpu:(?:[^:,]+:)?1', gres):
            raise ValueError('Unregistered multi-GPU or compound request: ' + gres)
        jobs.append((jid, name))
    return jobs
