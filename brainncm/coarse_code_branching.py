"""Deterministic nearby alternatives to the first four MEG-conditioned code choices."""
import inspect
import math
import torch
from . import soft_prefix_cfg
from .lexical_candidate_ranking import CODE_WEIGHT, REPEAT_WEIGHT, LEXICAL_WEIGHT
from .strict_content_words import strict_content_tokens

BRANCHES=tuple((position,rank) for position in range(4) for rank in (1,2))
_generator=None


def choose_coarse_code(logits,position,rank):
    if logits.ndim!=3 or logits.shape[1]!=4 or position not in range(4) or rank not in (0,1,2):
        raise ValueError('Registered four-query/top-three coarse branch differs')
    selected=logits.argmax(dim=-1)
    if rank:
        order=logits[:,position,:].argsort(dim=-1,descending=True,stable=True)
        selected=selected.clone();selected[:,position]=order[:,rank]
    return selected


def generate_coarse_branch(net,prefix,mask,null,null_mask,*,position,rank):
    global _generator
    if _generator is None:
        source=inspect.getsource(soft_prefix_cfg.generate_with_soft_prefix_cfg)
        if source.count('idx_next = guided.argmax(dim=-1)')!=2:
            raise ValueError('Original CFG generator changed')
        source=source.replace('def generate_with_soft_prefix_cfg(', 'def registered_branch(',1)
        source=source.replace('guidance_scale: float,','guidance_scale: float,\n    coarse_position: int,\n    coarse_rank: int,',1)
        source=source.replace('idx_next = guided.argmax(dim=-1)',
                              'idx_next = choose_coarse_code(guided, coarse_position, coarse_rank)',1)
        namespace=dict(vars(soft_prefix_cfg));namespace['choose_coarse_code']=choose_coarse_code
        exec(compile(source,'registered_coarse_first_level_only','exec'),namespace)
        _generator=namespace['registered_branch']
    return _generator(net,prefix,mask,null,null_mask,guidance_scale=1.,coarse_position=position,coarse_rank=rank)


def rank_pool(texts,logps,evidence,vocabulary,proposals):
    if len(texts)!=len(logps) or len(texts)!=len(proposals) or len(evidence)!=len(vocabulary):
        raise ValueError('Candidate/vocabulary shape differs')
    if len(set(vocabulary))!=len(vocabulary) or not all(math.isfinite(float(x)) for x in [*logps,*evidence]):
        raise ValueError('Invalid candidate evidence')
    lookup={w:i for i,w in enumerate(vocabulary)};records=[]
    for text,logp,proposal in zip(texts,logps,proposals):
        words=text.split();repeat=sum(a==b for a,b in zip(words,words[1:]))/max(1,len(words)-1)
        content=set(strict_content_tokens(text))
        lexical=sum(float(evidence[lookup[w]]) for w in content if w in lookup)/max(1,len(content))
        common=CODE_WEIGHT*float(logp)-REPEAT_WEIGHT*repeat
        records.append({'text':text,'proposal':proposal,'code_mean_logp':float(logp),
                        'adjacent_repeat_fraction':repeat,'lexical_mean_delta':lexical,
                        'control_score':common,'lexical_score':common+LEXICAL_WEIGHT*lexical})
    code=max(range(len(records)),key=lambda i:records[i]['control_score'])
    lex=max(range(len(records)),key=lambda i:records[i]['lexical_score'])
    return {'control_index':code,'lexical_index':lex,'control_text':texts[code],'lexical_text':texts[lex],'candidates':records}
