"""Training-frequency balanced lexical evidence and broader coarse alternatives."""
from collections import Counter
import inspect
import math
import torch
from . import soft_prefix_cfg
from .coarse_code_branching import rank_pool
from .strict_content_words import strict_content_tokens

EXTRA_BRANCHES=tuple((position,rank) for position in range(4) for rank in (3,4))
_generator=None

def training_idf(training_sentences,vocabulary):
    counts=Counter(w for t in training_sentences for w in set(strict_content_tokens(t)))
    if list(vocabulary)!=sorted(w for w,c in counts.items() if c>=2):
        raise ValueError('Original training-only vocabulary no longer reconciles')
    n=len(training_sentences)
    raw=[math.log((n+1)/(counts[w]+1)) for w in vocabulary]
    mean=sum(raw)/len(raw)
    if mean<=0:raise ValueError('No nondegenerate training-frequency information')
    return {'training_rows':n,'document_frequencies':[counts[w] for w in vocabulary],
            'weights':[x/mean for x in raw],
            'rule':'log((N+1)/(document_frequency+1)), normalized to vocabulary mean1; document frequency counts each word once per training sentence'}

def rank_weighted_pool(texts,logps,evidence,vocabulary,proposals,weights):
    if len(weights)!=len(vocabulary) or any(not math.isfinite(float(x)) or x<0 for x in weights):
        raise ValueError('Invalid registered training-frequency weights')
    result=rank_pool(texts,logps,evidence,vocabulary,proposals)
    lookup={w:i for i,w in enumerate(vocabulary)}
    for row in result['candidates']:
        content=set(strict_content_tokens(row['text']))
        weighted=sum(weights[lookup[w]]*float(evidence[lookup[w]]) for w in content if w in lookup)/max(1,len(content))
        row['lexical_idf_mean_delta']=weighted
        row['lexical_score']=row['control_score']+weighted
    selected=max(range(len(texts)),key=lambda i:result['candidates'][i]['lexical_score'])
    result.update(lexical_index=selected,lexical_text=texts[selected]);return result

def choose_extended_coarse(logits,position,rank):
    if logits.ndim!=3 or logits.shape[1]!=4 or position not in range(4) or rank not in range(5):
        raise ValueError('Unregistered first-level branch')
    chosen=logits.argmax(-1)
    if rank:
        chosen=chosen.clone();order=logits[:,position,:].argsort(dim=-1,descending=True,stable=True)
        chosen[:,position]=order[:,rank]
    return chosen

def generate_extended_coarse(net,prefix,mask,null,null_mask,*,position,rank):
    global _generator
    if _generator is None:
        source=inspect.getsource(soft_prefix_cfg.generate_with_soft_prefix_cfg)
        if source.count('idx_next = guided.argmax(dim=-1)')!=2:raise ValueError('Original generator changed')
        source=source.replace('def generate_with_soft_prefix_cfg(','def registered_variety_branch(',1)
        source=source.replace('guidance_scale: float,','guidance_scale: float,\n    coarse_position: int,\n    coarse_rank: int,',1)
        source=source.replace('idx_next = guided.argmax(dim=-1)','idx_next = choose_extended_coarse(guided, coarse_position, coarse_rank)',1)
        ns=dict(vars(soft_prefix_cfg));ns['choose_extended_coarse']=choose_extended_coarse
        exec(compile(source,'registered_rank4_rank5_coarse_choices','exec'),ns);_generator=ns['registered_variety_branch']
    return _generator(net,prefix,mask,null,null_mask,guidance_scale=1.,coarse_position=position,coarse_rank=rank)
