"""Controls in canonical acquisition order, independent of corpus-tier order."""
import numpy as np
from .duration_matched_control import duration_derangement


def acquisition_controls(rows):
    n=len(rows);order=sorted(range(n),key=lambda i:(rows[i]['group'],rows[i]['start_sample'],rows[i]['end_sample'],i))
    groups=[rows[i]['group'] for i in order];rng=np.random.default_rng(82)
    circular=list(range(n));shuffled=list(range(n))
    for group in sorted(set(groups)):
        ix=np.asarray([i for i in order if rows[i]['group']==group],dtype=int)
        if len(ix)<2:raise ValueError('Singleton held recording')
        prior=np.roll(ix,1)
        for i,j in zip(ix,prior):circular[int(i)]=int(j)
        for _ in range(10000):
            candidate=rng.permutation(ix)
            if np.all(candidate!=ix):
                for i,j in zip(ix,candidate):shuffled[int(i)]=int(j)
                break
        else:raise ValueError('Acquisition-order derangement failed')
    duration,mode=duration_derangement([(rows[i]['end_sample']-rows[i]['start_sample'])/250 for i in order],groups)
    duration_original=list(range(n))
    for i,j in enumerate(duration):duration_original[order[i]]=order[j]
    return {'circular':circular,'shuffled':shuffled,'duration_matched':duration_original,
            'canonical_acquisition_order':order,'seed':82,'mode':mode,
            'reference_or_signal_values_used':False}
