"""Reference-free duration-near derangements with deterministic pair/triple cycles."""
from collections import defaultdict
import math


def duration_derangement(durations, groups, *, allow_global=False):
    if len(durations) != len(groups) or any(not math.isfinite(x) or x <= 0 for x in durations):
        raise ValueError('Invalid duration population')
    by_group = defaultdict(list)
    for i, group in enumerate(groups):
        by_group[group].append(i)
    mode = 'within_recording'
    if any(len(ids) < 2 for ids in by_group.values()):
        if not allow_global:
            raise ValueError('Singleton recording cannot support a derangement')
        by_group = {'training_only_global': list(range(len(groups)))}
        mode = 'training_only_global'
    mapping = list(range(len(groups)))
    for ids in by_group.values():
        ids = sorted(ids, key=lambda i: (durations[i], i))
        n = len(ids)
        # Optimize contiguous blocks of2/3, not an unrestricted assignment.
        # Stable ties prefer the lexicographically smaller block-size sequence.
        dp = {0: (0., ())}
        for stop in range(2, n + 1):
            options = []
            for size in (2, 3):
                if stop - size not in dp:
                    continue
                block = ids[stop-size:stop]
                cycle = block[1:] + block[:1]
                cost = sum(abs(math.log(durations[a]) - math.log(durations[b])) for a, b in zip(block, cycle))
                old, sizes = dp[stop-size]
                options.append((old + cost, sizes + (size,)))
            if options:
                dp[stop] = min(options)
        if n not in dp:
            raise ValueError('No pair/triple partition')
        start = 0
        for size in dp[n][1]:
            block = ids[start:start+size]
            for a, b in zip(block, block[1:]+block[:1]):
                mapping[a] = b
            start += size
    if sorted(mapping) != list(range(len(groups))) or any(i == j for i, j in enumerate(mapping)):
        raise ValueError('Map is not a complete derangement')
    if mode == 'within_recording' and any(groups[i] != groups[j] for i, j in enumerate(mapping)):
        raise ValueError('Map crosses a recording')
    return mapping, mode


def map_diagnostics(mapping, durations):
    distances = [abs(durations[i]-durations[j]) for i, j in enumerate(mapping)]
    return {'mean_absolute_duration_seconds': sum(distances)/len(distances),
            'max_absolute_duration_seconds': max(distances),
            'mean_absolute_log_duration': sum(abs(math.log(durations[i])-math.log(durations[j])) for i,j in enumerate(mapping))/len(mapping)}
