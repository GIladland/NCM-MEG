"""Fresh models, target-free generation and explicit loss reductions for PNT."""
import contextlib
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .soft_prefix import ADASoftPrefix, forward_with_soft_prefix, generate_with_soft_prefix
from .ordered_prefix import PackedMEG
from .content_word_auxiliary import ContentWordHead, balanced_presence_loss, word_targets
from .strict_content_words import strict_content_overlap_metrics, strict_content_tokens, WORD_RE
from .generation_diagnostics import secondary_metrics
from .collapse_diagnostics import collapse_diagnostics
from .t5_collapse import raw_and_normalized_sentence_concentration

LEVELS = (4,6,10,14,20,26,32,40,48)


class Prefix(nn.Module):
    def __init__(self, family, seed):
        super().__init__()
        self.ordered = family != 'DIRECT'
        self.t5 = family == 'T5O768'
        self.width = 512 if self.t5 else 384
        self.prefix_len = 24 if self.t5 else 512
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(12000+seed)
            self.semantic = ADASoftPrefix(vq_dim=self.width, prefix_len=self.prefix_len)
        if self.ordered:
            hidden = 3072 if family == 'O3072' else 768
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(13000+seed)
                self.side = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536,hidden),
                                          nn.GELU(),nn.Linear(hidden,8*self.width))
                self.null_side = nn.Parameter(torch.randn(1,8,self.width)*.02)

    def forward(self, prediction, *, force_null=False, dropout_mask=None):
        expected = 3072 if self.ordered else 1536
        if prediction.ndim != 2 or prediction.shape[1] != expected:
            raise ValueError('Expected MEG-predicted representation only')
        prefix, mask = self.semantic(prediction[:,:1536],force_null=force_null,dropout_mask=dropout_mask)
        if not self.ordered:
            return prefix, mask
        side = self.side(prediction[:,1536:]).view(-1,8,self.width)
        null = self.null_side.expand(len(prediction),-1,-1)
        if force_null:
            side = null
        elif dropout_mask is not None:
            side = torch.where(dropout_mask[:,None,None],null,side)
        active = torch.cat([prefix[:,:16],side],1)
        prefix = F.pad(active,(0,0,0,self.prefix_len-24))
        mask = torch.arange(self.prefix_len,device=prediction.device)[None]>=24
        return prefix, mask.expand(len(prediction),-1)


def tensor_hash(module):
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@contextlib.contextmanager
def evaluation(modules):
    rng = (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    modes = [m.training for m in modules]
    try:
        for module in modules: module.eval()
        with torch.no_grad(): yield
    finally:
        for module, mode in zip(modules,modes): module.train(mode)
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
        torch.cuda.set_rng_state_all(rng[3])


class Models:
    def __init__(self, family, seed, root, vocabulary, device):
        from brainmagick.brain_model import ConformerBrainModel
        self.family=family;self.seed=seed;self.device=device;self.t5=family=='T5O768'
        # Shared fresh encoder initialization is independent of decoder loading.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            encoder=ConformerBrainModel(in_channels=306,out_channels=1536,n_subjects=1,
                dropout=.3,aggregation='attention',attention_heads=4,use_project_head=True,
                norm_type='batch',conformer_dim=192,conformer_layers=3,conformer_downsample=8,
                conformer_ff_mult=4,conformer_conv_kernel=31)
        self.initial_encoder_sha256=tensor_hash(encoder)
        self.encoder=(PackedMEG(encoder,'ordered') if family!='DIRECT' else encoder).to(device)
        self.bridge=Prefix(family,seed).to(device)
        self.head=ContentWordHead(len(vocabulary),seed=10000+seed,width=self.bridge.width).to(device) if family!='DIRECT' else None
        self.vocabulary=vocabulary
        if self.t5:
            from transformers import AutoModelForSeq2SeqLM,AutoTokenizer
            self.tk=AutoTokenizer.from_pretrained(root/'artifacts/t5-small',local_files_only=True)
            self.decoder=AutoModelForSeq2SeqLM.from_pretrained(root/'artifacts/t5-small',local_files_only=True).to(device)
            self.vq=None
        else:
            from train_capacity import load_models
            _,self.tk,self.decoder,_unused=load_models(root/'artifacts/xsum',device)
            self.vq=self.tk.vqvae
            self.vq.eval();self.vq.requires_grad_(False)
            self.decoder.requires_grad_(True)
        self.groups={'conformer':list(self.encoder.parameters()),'bridge':list(self.bridge.parameters()),'decoder':list(self.decoder.parameters())}
        if self.head is not None:self.groups['head']=list(self.head.parameters())
        self.modules=[self.encoder,self.bridge,self.decoder]+([self.head] if self.head is not None else [])

    def predict(self, signals, lengths):
        subjects=torch.zeros(len(signals),dtype=torch.long,device=self.device)
        p=self.encoder(signals.to(self.device),subjects=subjects,functional=False,segments_length=lengths).float()
        return p if self.family!='DIRECT' else F.normalize(p,dim=-1)

    def labels(self,texts):
        if self.t5:
            batch=self.tk(texts,padding=True,return_tensors='pt',truncation=False)
            if batch['input_ids'].shape[1]>128:raise ValueError('T5 targets over128')
            return batch['input_ids'].masked_fill(batch['attention_mask']==0,-100)
        from train_capacity import make_token_ids
        from train_validation_pilot import encode_codes
        return encode_codes(self.vq,make_token_ids(self.tk.pre_tokenizer,texts),self.device,16)

    def logits(self,prediction,labels,*,force_null=False,dropout_mask=None):
        prefix,mask=self.bridge(prediction,force_null=force_null,dropout_mask=dropout_mask)
        if self.t5:
            logits=self.decoder(inputs_embeds=prefix,attention_mask=(~mask).long(),labels=labels.to(self.device)).logits
        else:
            from train_validation_pilot import inputs_from_codes
            inputs,targets=inputs_from_codes(self.vq,labels.to(self.device),self.decoder)
            if targets.shape[1]!=200:raise ValueError('All200 NCM labels required')
            logits=forward_with_soft_prefix(self.decoder,inputs,prefix,mask)
        return logits,prefix

    def nll(self,logits,labels):
        labels=labels.to(self.device)
        losses=F.cross_entropy(logits.flatten(0,1),labels.flatten(),ignore_index=-100,reduction='none').view_as(labels)
        if self.t5:
            mask=labels!=-100
            counts=mask.sum(1)
            if (counts==0).any():raise ValueError('Empty teacher token row')
            return (losses*mask).sum(1)[:,None]/counts[:,None],counts
        if labels.shape[1]!=sum(LEVELS):raise ValueError('Code schedule changed')
        return torch.stack([x.mean(1) for x in losses.split(LEVELS,1)],1),torch.full((len(labels),),200,device=self.device)

    def aggregate_nll(self,levels,counts):
        if self.t5:return (levels[:,0]*counts).sum()/counts.sum()
        return (levels*levels.new_tensor(LEVELS)/200).sum(1).mean()

    @torch.no_grad()
    def generate(self,prediction,*,force_null=False,profile='native',audit=False):
        # References, text labels, target codes and target length are absent.
        prefix,mask=self.bridge(prediction.to(self.device),force_null=force_null)
        if self.t5:
            if profile!='native':raise ValueError('T5 only has native decoding')
            ids=self.decoder.generate(inputs_embeds=prefix,attention_mask=(~mask).long(),
                                      do_sample=False,num_beams=1,max_new_tokens=128)
            return self.tk.batch_decode(ids,skip_special_tokens=True)
        from train_capacity import decode_codes
        if profile=='native':
            return decode_codes(self.tk,generate_with_soft_prefix(self.decoder,prefix,mask))
        if profile!='coarse12':raise ValueError(profile)
        from .soft_prefix_cfg import generate_with_soft_prefix_cfg
        from .coarse_code_branching import generate_coarse_branch,BRANCHES
        from train_validation_pilot import inputs_from_codes
        null,null_mask=self.bridge(prediction.to(self.device),force_null=True)
        candidates=[];scores=[];first=None;candidate_codes=[];candidate_logps=[];proposals=[]
        for i,proposal in enumerate([('cfg',s) for s in [0.,.5,1.,2.]]+[('branch',b) for b in BRANCHES]):
            kind,value=proposal
            if kind=='cfg':
                codes=generate_with_soft_prefix_cfg(self.decoder,prefix,mask,null,null_mask,guidance_scale=value)
                if value==0 and not torch.equal(codes,generate_with_soft_prefix(self.decoder,prefix,mask)):
                    raise ValueError('CFG0/native equivalence failed')
                if value==1 and not torch.equal(codes,generate_coarse_branch(self.decoder,prefix,mask,null,null_mask,position=0,rank=0)):
                    raise ValueError('Rank0/CFG1 equivalence failed')
            else:
                codes=generate_coarse_branch(self.decoder,prefix,mask,null,null_mask,position=value[0],rank=value[1])
            if first is None:first=codes[:,:4].clone()
            if kind=='cfg' and not torch.equal(codes[:,:4],first):raise ValueError('CFG mutated first codes')
            if kind=='branch':
                changed=(codes[:,:4]!=first)
                expected=torch.zeros_like(changed);expected[:,value[0]]=True
                if not torch.equal(changed,expected):raise ValueError('Invalid single-code branch')
            inputs,generated_labels=inputs_from_codes(self.vq,codes,self.decoder)
            logits=forward_with_soft_prefix(self.decoder,inputs,prefix,mask)
            logp=-F.cross_entropy(logits.flatten(0,1),generated_labels.flatten(),reduction='none').view(len(codes),-1).mean(1)
            texts=decode_codes(self.tk,codes);candidates.append(texts)
            if audit:
                candidate_codes.append(codes.cpu().tolist());candidate_logps.append(logp.cpu().tolist());proposals.append(proposal)
            repeats=[]
            for text in texts:
                words=text.split();repeats.append(sum(a==b for a,b in zip(words,words[1:]))/max(1,len(words)-1))
            scores.append(.25*logp.cpu()-torch.tensor(repeats))
        winner=torch.stack(scores).argmax(0).tolist() # Stable original-order ties.
        selected=[candidates[j][i] for i,j in enumerate(winner)]
        if audit:
            records=[{'candidates':[v[i] for v in candidates],
                      'generated_codes':[v[i] for v in candidate_codes],
                      'mean_code_logps':[v[i] for v in candidate_logps],
                      'control_scores':[float(v[i]) for v in scores],
                      'proposals':proposals,'selected_index':winner[i]} for i in range(len(winner))]
            return selected,records
        return selected


def score_outputs(outputs,targets,groups):
    strict={c:strict_content_overlap_metrics(texts,targets) for c,texts in outputs.items()}
    scores={c:float(v['f1']) for c,v in strict.items()}
    control=max((c for c in scores if c!='matched'),key=lambda c:scores[c])
    vocabulary={}
    for c,texts in outputs.items():
        overlaps=[r['overlap_counts'] for r in strict[c]['per_sample']]
        vocabulary[c]={'generated_words':len({w for t in texts for w in WORD_RE.findall(t.lower())}),
                       'generated_content_words':len({w for t in texts for w in strict_content_tokens(t)}),
                       'correct_content_tokens':sum(sum(v.values()) for v in overlaps),
                       'correct_content_types':len({w for v in overlaps for w in v}),
                       'content_hit_rows':sum(bool(v) for v in overlaps)}
    per_group={}
    for group in sorted(set(groups)):
        ix=[i for i,g in enumerate(groups) if g==group]
        ref=[targets[i] for i in ix]
        sub={c:[texts[i] for i in ix] for c,texts in outputs.items()}
        fs={c:float(strict_content_overlap_metrics(texts,ref)['f1']) for c,texts in sub.items()}
        per_group[group]={'rows':len(ix),'strict_f1':fs,'secondary_metrics':secondary_metrics(sub,ref)}
    return {'rows':len(targets),'targets':targets,'groups':list(groups),'outputs':outputs,
            'strict_f1':scores,'strict_precision':{c:float(v['precision']) for c,v in strict.items()},
            'strict_recall':{c:float(v['recall']) for c,v in strict.items()},
            'worst_control':control,'worst_control_f1':scores[control],
            'margin':scores['matched']-scores[control],'secondary_metrics':secondary_metrics(outputs,targets),
            'collapse_diagnostics':collapse_diagnostics(outputs),
            'whole_sentence_concentration':raw_and_normalized_sentence_concentration(outputs),
            'vocabulary':vocabulary,'per_group':per_group}


def telemetry_row(panel,epoch,update):
    # Complete validation278 trajectory; no legacy400 aliases or padding.
    if panel['rows']!=278:raise ValueError('Only complete validation278 trajectories')
    row={'epoch':epoch,'optimizer_update':update}
    row['validation278/f1_content']=panel['strict_f1']['matched']
    row['validation278/f1_all_words']=panel['secondary_metrics']['matched']['all_word_macro_f1']
    row['validation278/precision_content']=panel['strict_precision']['matched']
    row['validation278/recall_content']=panel['strict_recall']['matched']
    raw=panel['collapse_diagnostics']['matched']
    for key,source in [('collapse_unique_outputs','unique_outputs'),('collapse_unique_outputs_fraction','unique_output_fraction'),
                       ('collapse_effective_modes','effective_modes'),('collapse_top_output_fraction','top1_fraction'),
                       ('collapse_top10_outputs_fraction','top10_fraction'),('collapse_repetitive_rows_fraction','adjacent_repeat_row_fraction'),
                       ('collapse_empty_outputs_fraction','empty_fraction')]:row['validation278/'+key]=raw[source]
    recovered=panel['vocabulary']['matched']
    row['validation278/rows_hit']=recovered['content_hit_rows']
    row['validation278/rows_hit_fraction']=recovered['content_hit_rows']/278
    row['validation278/words_hit']=recovered['correct_content_tokens']
    row['validation278/different_words_hit']=recovered['correct_content_types']
    for c,f in panel['strict_f1'].items():
        row[f'validation278/f1_content_{c}']=f
        row[f'validation278/f1_all_words_{c}']=panel['secondary_metrics'][c]['all_word_macro_f1']
        if c!='matched':
            row[f'validation278/f1_content_uplift_vs_{c}']=panel['strict_f1']['matched']-f
            row[f'validation278/f1_all_words_uplift_vs_{c}']=panel['secondary_metrics']['matched']['all_word_macro_f1']-panel['secondary_metrics'][c]['all_word_macro_f1']
    row['validation278/margin_vs_strongest_control']=panel['margin']
    for key,value in panel['whole_sentence_concentration']['matched']['case_whitespace_normalized'].items():
        if isinstance(value,(int,float)):row['validation278/collapse_normalized_'+key]=value
    return row
