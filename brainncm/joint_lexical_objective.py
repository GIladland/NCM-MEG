"""Training-only strict/all-word supervision and full-panel accumulation.

No reference text, labels, or exact ADA are accepted by a generation interface.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .content_word_auxiliary import ContentWordHead, balanced_presence_loss, word_targets
from .conditioning_margin import soft_prefix_margin
from .frozen_text_metrics import words

class PairedWordHead(nn.Module):
    def __init__(self, strict_size, all_size=0):
        super().__init__();self.strict_size=int(strict_size);self.all_size=int(all_size)
        self.strict_head=ContentWordHead(strict_size,seed=10082)
        self.all_head=ContentWordHead(all_size,seed=10083) if all_size else None
        self.last_losses={}
    def forward(self,prefix):
        strict=self.strict_head(prefix)
        return torch.cat((strict,self.all_head(prefix)),dim=-1) if self.all_head is not None else strict

def make_targets(sentences,strict_vocabulary,all_vocabulary):
    strict=word_targets(sentences,strict_vocabulary)
    if not all_vocabulary:return strict
    lookup={w:i for i,w in enumerate(all_vocabulary)}
    if len(lookup)!=len(all_vocabulary):raise ValueError('Duplicate all-word vocabulary')
    labels=torch.zeros(len(sentences),len(all_vocabulary))
    for j,text in enumerate(sentences):
        for w in set(words(text)):
            if w in lookup:labels[j,lookup[w]]=1
    return torch.cat((strict,labels),dim=1)

def paired_presence_loss(logits,targets,keep,strict_size,all_weight):
    strict=balanced_presence_loss(logits[:,:strict_size],targets[:,:strict_size],keep)
    allword=balanced_presence_loss(logits[:,strict_size:],targets[:,strict_size:],keep) if all_weight else logits.sum()*0
    return .20*strict+float(all_weight)*allword,strict,allword

def training_step(*,conformer,net,bridge,head,signals,target_ada,positions,lengths,
                  train_codes,targets,domain_ids,condition,tk,optimizer_spec,
                  objective,inputs_from_codes,forward,contrastive,device):
    """One optimizer update: all selected capacity rows, in <=8-row microbatches.

    This function calls backward; the trainer owns zero_grad/clip/step/checkpoint.
    Thus the32-row fitted gate uses all32 rows on every optimizer update.
    """
    size=len(signals);totals={k:0. for k in ['total','code','cosine','contrastive','auxiliary','strict_presence','all_word_presence','meg_margin']}
    for start in range(0,size,8):
        stop=min(size,start+8);scale=(stop-start)/size
        signal=signals[start:stop].to(device,non_blocking=True);ada=target_ada[start:stop].to(device,non_blocking=True)
        idx=positions[start:stop].long();subjects=torch.zeros(len(signal),dtype=torch.long,device=device)
        predicted=F.normalize(conformer(signal,subjects=subjects,functional=False,segments_length=lengths[start:stop]).float(),dim=-1)
        codes=train_codes[idx].to(device);inputs,labels=inputs_from_codes(tk.vqvae,codes,net)
        drop=torch.rand(len(signal),device=device)<float(optimizer_spec['condition_dropout'])
        prefix,mask=bridge(condition(predicted,domain_ids[idx]),dropout_mask=drop)
        logits=forward(net,inputs,prefix,mask)
        code=F.cross_entropy(logits.flatten(0,1),labels.flatten())
        cosine=(1-F.cosine_similarity(predicted,F.normalize(ada.float(),dim=-1),dim=-1)).mean()
        cont=contrastive(predicted,ada,float(optimizer_spec['contrastive_temperature']))
        auxiliary,strict,allword=paired_presence_loss(head(prefix),targets[idx].to(device),~drop,head.strict_size,objective['all_word_weight'])
        margin=soft_prefix_margin(net,inputs,prefix,mask,labels,drop,forward) if objective['margin_weight'] else logits.sum()*0
        loss=code+float(optimizer_spec['semantic_cosine_weight'])*cosine+float(optimizer_spec['semantic_contrastive_weight'])*cont+auxiliary+float(objective['margin_weight'])*margin
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite joint objective')
        (scale*loss).backward()
        values=[loss,code,cosine,cont,auxiliary,strict,allword,margin]
        for name,value in zip(totals,values):totals[name]+=scale*float(value.detach())
    if any(not math.isfinite(v) for v in totals.values()):raise FloatingPointError(totals)
    head.last_losses={f'train/{k}':v for k,v in totals.items()}
    # Parent runtime expects an unweighted lexical diagnostic, not a second loss.
    return tuple(torch.tensor(totals[k],device=device) for k in ['total','code','cosine','contrastive','auxiliary'])

class LocalGateRun:
    """No W&B client or network call exists in audit/smoke/capacity phases."""
    url='disabled: training-only gate';summary=None
    def __init__(self):self.summary={}
    def define_metric(self,*args,**kwargs):pass
    def log(self,*args,**kwargs):raise ValueError('Gate phases cannot publish trajectory points')
    def finish(self):pass

def paired_validation_epoch_row(**kwargs):
    from .wandb_validation_contract import validation_epoch_row
    from .frozen_text_metrics import row_metrics,aggregate
    result=validation_epoch_row(**kwargs)
    for prefix,key in [('validation400','validation400'),('validation94','validation94')]:
        panel=kwargs.get(key)
        if panel is None:continue
        scores={c:aggregate([row_metrics(g,r) for g,r in zip(gens,panel['targets'])],range(len(gens))) for c,gens in panel['outputs'].items()}
        for c,s in scores.items():
            result[f'{prefix}/f1_all_words_{c}']=s['f1_words']
            if c!='matched':
                result[f'{prefix}/f1_all_words_uplift_vs_{c}']=scores['matched']['f1_words']-s['f1_words']
                result[f'{prefix}/f1_content_uplift_vs_{c}']=scores['matched']['f1_content']-s['f1_content']
        if prefix=='validation400':
            import json
            from pathlib import Path
            mapping=json.loads((Path(__file__).resolve().parents[1]/'artifacts/NCM-172/result.json').read_text())['map']
            if len(mapping)!=400 or sorted(mapping)!=list(range(400)):raise ValueError('Duration control mapping changed')
            texts=[panel['outputs']['matched'][int(i)] for i in mapping]
            duration=aggregate([row_metrics(g,r) for g,r in zip(texts,panel['targets'])],range(400))
            result[f'{prefix}/f1_all_words_duration_matched']=duration['f1_words']
            result[f'{prefix}/f1_content_duration_matched']=duration['f1_content']
            result[f'{prefix}/f1_all_words_uplift_vs_duration_matched']=scores['matched']['f1_words']-duration['f1_words']
            result[f'{prefix}/f1_content_uplift_vs_duration_matched']=scores['matched']['f1_content']-duration['f1_content']
            result[f'{prefix}/margin_vs_all_registered_controls']=scores['matched']['f1_content']-max(duration['f1_content'],*(s['f1_content'] for c,s in scores.items() if c!='matched'))
            result[f'{prefix}/wer_duration_matched']=duration['wer']
            direct=(result[f'{prefix}/f1_all_words']>.08974706935072102 and result[f'{prefix}/f1_content']>.015223861442396916
                    and result[f'{prefix}/collapse_unique_outputs']>250 and result[f'{prefix}/collapse_repetitive_rows_fraction']<.4125
                    and result[f'{prefix}/collapse_effective_modes']>168.187197432887 and result[f'{prefix}/collapse_top_output_fraction']<.0725
                    and result[f'{prefix}/collapse_empty_outputs_fraction']==0)
            frontier=(result[f'{prefix}/f1_all_words']>.08974706935072102 and result[f'{prefix}/f1_content']>.023220598845598843
                      and result[f'{prefix}/collapse_unique_outputs']>=277 and result[f'{prefix}/collapse_repetitive_rows_fraction']<=.01
                      and result[f'{prefix}/collapse_effective_modes']>=200.2101735544143 and result[f'{prefix}/collapse_top_output_fraction']<=.0475
                      and result[f'{prefix}/collapse_empty_outputs_fraction']==0)
            result[f'{prefix}/beats_direct_jointly']=int(direct)
            result[f'{prefix}/beats_saved_frontier_jointly']=int(frontier)
    return result
