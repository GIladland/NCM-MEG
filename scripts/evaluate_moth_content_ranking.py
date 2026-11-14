#!/usr/bin/env python3
"""Frozen paired candidate ranking; references are scorer inputs only."""
import argparse
import html
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm'),
               '/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM',
               '/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts']
from audit_legacy56_corpus import atomic_json
from brainncm.content_word_auxiliary import ContentWordHead
from brainncm.lexical_candidate_ranking import SCALES, rank_candidates
from brainncm.soft_prefix import generate_with_soft_prefix, forward_with_soft_prefix
from brainncm.soft_prefix_cfg import generate_with_soft_prefix_cfg
from brainncm.strict_content_words import strict_content_overlap_metrics
from brainncm.wandb_validation_contract import panel_metrics
from evaluate_soft_prefix_cfg import score_panel, subset
from train_capacity import decode_codes, derangements, frequency_baseline, load_models, set_seed
from train_raw_meg_ncm_saturation_evalmode import predict_dataset
from train_validation_pilot import inputs_from_codes
from validate_moth_content import validate_ranking as validate, sha
from brainncm.mixed_moth_dataset import MixedRows
from brainncm.moth_meg_only import MothMEGOnlyRows


class MEGOnlyRows(Dataset):
    """Audited raw MEG windows; no target embedding/code lookup is opened."""
    def __init__(self, assets, indices):
        from brainmosaic_sherlock_chunks import LazySignals
        self.reader = LazySignals(assets/'signals.json',max_cache_gb=2.)
        self.indices = np.asarray(indices,dtype=np.int64)
        with np.load(assets/'metadata.npz',allow_pickle=True) as z:
            self.sentences_all = np.asarray(z['sentence']).astype(str)
            self.groups_all = np.asarray(z['group']).astype(str)
    def __len__(self): return len(self.indices)
    def __getitem__(self,item):
        i = int(self.indices[item]); row = self.reader.rows[i]
        return (torch.as_tensor(self.reader[i],dtype=torch.float32),torch.zeros(1),item,
                int(row['end_sample']-row['start_sample']))
    @property
    def sentences(self): return self.sentences_all[self.indices].tolist()
    @property
    def groups(self): return self.groups_all[self.indices]


@torch.no_grad()
def build_pools(net,tk,bridge,head,predictions,mean_logits,vocabulary,*,force_null=False):
    """Only predicted representations and model-generated codes enter here."""
    result = []
    device = next(net.parameters()).device
    for start in range(0,len(predictions),16):
        values = predictions[start:start+16].to(device)
        prefix, mask = bridge(values,force_null=force_null)
        null, null_mask = bridge(values,force_null=True)
        evidence = (head(prefix)-mean_logits).cpu().tolist()
        texts, logps, codes_by_scale = [], [], []
        for scale in SCALES:
            codes = generate_with_soft_prefix_cfg(net,prefix,mask,null,null_mask,guidance_scale=scale)
            if scale == 0. and not torch.equal(codes,generate_with_soft_prefix(net,prefix,mask)):
                raise ValueError('scale0 differs from original greedy code generation')
            # These labels are the newly GENERATED codes, never target codes.
            inputs, generated_labels = inputs_from_codes(tk.vqvae,codes,net)
            logits = forward_with_soft_prefix(net,inputs,prefix,mask)
            nll = F.cross_entropy(logits.flatten(0,1),generated_labels.flatten(),reduction='none')
            logps.append((-nll.view(len(values),-1).mean(1)).cpu().tolist())
            texts.append(decode_codes(tk,codes)); codes_by_scale.append(codes.cpu().tolist())
        for row in range(len(values)):
            ranked = rank_candidates([t[row] for t in texts],[p[row] for p in logps],evidence[row],vocabulary)
            for index,candidate in enumerate(ranked['candidates']): candidate['generated_codes'] = codes_by_scale[index][row]
            result.append(ranked)
    return result


def route_pools(net,tk,bridge,head,predictions,mean_prediction,mean_logits,vocabulary,groups):
    circular, shuffled, mode = derangements(np.asarray(groups,dtype=str),82)
    matched = build_pools(net,tk,bridge,head,predictions,mean_logits,vocabulary)
    routes = {'matched':matched,'circular':[matched[int(i)] for i in circular],
              'shuffled':[matched[int(i)] for i in shuffled]}
    routes['absent'] = build_pools(net,tk,bridge,head,predictions,mean_logits,vocabulary,force_null=True)
    routes['mean_prediction'] = build_pools(net,tk,bridge,head,mean_prediction.expand_as(predictions),mean_logits,vocabulary)
    # With zero lexical delta both paired rules must coincide exactly.
    if any(row['control_text'] != row['lexical_text'] for row in routes['mean_prediction']):
        raise ValueError('mean-prediction lexical evidence is not zero')
    return routes, {'circular_index':circular.tolist(),'shuffled_index':shuffled.tolist(),'permutation_mode':mode}


def make_panel(routes,kind,targets,groups,frequency,maps,manifest_hash,update):
    key = kind+'_text'
    outputs = {condition:[row['candidates'][0]['text'] if kind=='greedy' else row[key] for row in rows]
               for condition,rows in routes.items()}
    outputs['frequency_prior'] = [frequency]*len(targets)
    panel = score_panel(outputs,targets)
    panel.update(groups=list(groups),update=update,manifest_sha256=manifest_hash,
                 evidence_label='FROZEN_DECODING_DEVELOPMENT_SNAPSHOT',**maps)
    panel['strict_per_row'] = {condition:strict_content_overlap_metrics(texts,targets)['per_sample']
                               for condition,texts in outputs.items()}
    panel['per_group'] = {group:{condition:strict_content_overlap_metrics(
        [text for text,g in zip(texts,groups) if g==group],
        [target for target,g in zip(targets,groups) if g==group])['f1']
        for condition,texts in outputs.items()} for group in sorted(set(groups))}
    return panel


def write_examples(path,panel):
    scores = panel['strict_per_row']['matched']; texts = panel['outputs']['matched']
    order = sorted(range(400),key=lambda i:(-scores[i]['f1'],i))
    def repeated(i):
        words = texts[i].split(); return sum(a==b for a,b in zip(words,words[1:]))
    bad = sorted((i for i in order if scores[i]['f1']==0),key=lambda i:(-repeated(i),i))[:2]
    examples = [{'label':label,'row':i,'reference':panel['targets'][i],'generation':texts[i],
                 'strict_f1':scores[i]['f1'],'overlap_counts':scores[i]['overlap_counts']}
                for label,indices in [('good',order[:2]),('medium',order[199:201]),('bad',bad)] for i in indices]
    selection = 'Top two strict-F1 rows; ranks200/201 descending F1; two zero-F1 rows with most adjacent whitespace-word repeats. All ties by original row index.'
    atomic_json(path.with_suffix('.json'),{'selection':selection,'examples':examples})
    m = panel_metrics(panel,'validation400',expected_rows=400)
    body = '<!doctype html><meta charset="utf-8"><title>Frozen decoding examples</title><style>body{font:16px/1.5 system-ui;margin:30px}td,th{padding:10px;text-align:left;vertical-align:top;border-bottom:1px solid #ddd}</style>'
    body += '<p>Development-exposed400 only; rows hit '+str(m['validation400/rows_hit'])+'/400 ('+str(100*m['validation400/rows_hit_fraction'])+'%). '+html.escape(selection)+'</p><table><tr><th>Label/row</th><th>Reference</th><th>Generation</th><th>Overlap/F1</th></tr>'
    for row in examples:
        body += '<tr>'+''.join('<td>'+html.escape(str(value))+'</td>' for value in [row['label']+'/'+str(row['row']),row['reference'],row['generation'],str(row['overlap_counts'])+' / '+str(row['strict_f1'])])+'</tr>'
    path.write_text(body+'</table>')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--update',type=int,choices=[30000,60000],required=True)
    a = p.parse_args()
    manifests = [validate(ROOT/f'experiment-manifests/NCM-{i}.json',update=a.update) for i in [155,156]]
    seal_path = ROOT/f'artifacts/moth_content_v1/update_{a.update:06d}/seal.json'
    seal = json.loads(seal_path.read_text()); checkpoint = Path(seal['checkpoint_path'])
    paired = seal_path.parent/'paired_decoding'; paired.mkdir(exist_ok=True)
    if (paired/'COMPLETED.json').exists(): raise FileExistsError('paired endpoint already complete')
    set_seed(82); torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    device = torch.device('cuda')
    from brainmagick.brain_model import ConformerBrainModel
    _,tk,net,bridge = load_models(ROOT/'artifacts/xsum',device)
    base = torch.load(manifests[0]['parents']['ncm034_epoch20']['path'],map_location='cpu',weights_only=False)
    tk.vqvae.load_state_dict(base['models']['vqvae'],strict=True); del base
    conformer = ConformerBrainModel(in_channels=306,out_channels=1536,n_subjects=1,dropout=.3,
        aggregation='attention',attention_heads=4,use_project_head=True,norm_type='batch',
        conformer_dim=192,conformer_layers=3,conformer_downsample=8,conformer_ff_mult=4,conformer_conv_kernel=31).to(device)
    vocabulary = json.loads(Path(manifests[0]['data']['vocabulary_path']).read_text())['words']
    head = ContentWordHead(len(vocabulary)).to(device)
    def reload():
        state = torch.load(checkpoint,map_location='cpu',weights_only=False)
        if (state['manifest_sha256'] != seal['parent_manifest_sha256'] or state['update'] != a.update
                or state['word_vocabulary'] != vocabulary): raise ValueError('sealed model lineage changed')
        for module,key in [(conformer,'conformer'),(bridge,'bridge'),(net,'ncm'),(head,'content_head')]:
            module.load_state_dict(state[key],strict=True)
        for module in [conformer,bridge,net,head,tk.vqvae]: module.eval(); module.requires_grad_(False)
        del state
    reload()
    assets = Path(manifests[0]['data']['assets']); stage0 = Path(manifests[0]['data']['selection_root'])
    moth_assets = Path(manifests[0]['data']['moth_assets'])
    def mixed(selection):
        return MixedRows(MEGOnlyRows(assets,np.load(stage0/(selection+'_sherlock_indices.npy'))),
                         MothMEGOnlyRows(moth_assets,np.load(stage0/(selection+'_moth_indices.npy'))))
    train = mixed('train'); fitted = mixed('capacity32')
    if len(train)!=13967 or len(fitted)!=32: raise ValueError('training selection changed')
    train_prediction = predict_dataset(conformer,train,device,16,4)
    mean_prediction = train_prediction.mean(0,keepdim=True)
    with torch.no_grad(): mean_logits = head(bridge(mean_prediction.to(device).expand(16,-1))[0])
    # Training-only replay gate completes before constructing the development loader.
    fitted_prediction = predict_dataset(conformer,fitted,device,16,0)
    before,maps = route_pools(net,tk,bridge,head,fitted_prediction,mean_prediction,mean_logits,vocabulary,fitted.groups)
    reload()
    replay_prediction = predict_dataset(conformer,fitted,device,16,0)
    with torch.no_grad(): replay_mean_logits = head(bridge(mean_prediction.to(device).expand(16,-1))[0])
    after,again_maps = route_pools(net,tk,bridge,head,replay_prediction,mean_prediction,replay_mean_logits,vocabulary,fitted.groups)
    if before != after or maps != again_maps or not torch.equal(fitted_prediction,replay_prediction):
        atomic_json(paired/'FAILED_TRAIN_ONLY_REPLAY.json',{'status':'IMPLEMENTATION_FAILED','final_test_opened':False})
        raise ValueError('train-only all-condition candidates/decisions changed after checkpoint reload')
    gate = {'status':'SMOKE_PASSED','rows':32,'optimizer_updates':0,'all_condition_reload_identical':True,
            'scale0_original_code_identical':True,'trainable_parameters':[],
            'seal_sha256':sha(seal_path),'manifest_sha256':[sha(ROOT/f'experiment-manifests/NCM-{i}.json') for i in [155,156]],
            'gpu':torch.cuda.get_device_name(),'torch_version':torch.__version__,'final_test_opened':False}
    atomic_json(paired/'TRAIN_ONLY_REPLAY_PASSED.json',gate)
    held = MEGOnlyRows(assets,np.load(assets/'validation_indices.npy'))
    if len(held)!=400 or set(train.sherlock.indices)&set(held.indices): raise ValueError('development split changed')
    observed = {g:int(sum(held.groups==g)) for g in set(held.groups)}
    if observed != {'0:11:Sherlock1:2':55,'0:12:Sherlock1:2':39,'0:6:Sherlock8:1':306}: raise ValueError('development recording panel changed')
    positions = np.asarray([i for i,g in enumerate(held.groups) if g.split(':')[2]=='Sherlock1' and g.split(':')[1] in {'11','12'}])
    if len(positions)!=94: raise ValueError('exact94 changed')
    cache = paired/'candidate_pools.json'
    if cache.exists():
        cached = json.loads(cache.read_text())
        if cached['seal_sha256']!=sha(seal_path) or cached['implementation_sha256']!=sha(Path(__file__)):
            raise ValueError('cached candidate lineage differs')
        routes, maps = cached['routes'], cached['maps']
    else:
        prediction = predict_dataset(conformer,held,device,16,4)
        routes,maps = route_pools(net,tk,bridge,head,prediction,mean_prediction,mean_logits,vocabulary,held.groups)
        if maps['permutation_mode']!='within_recording': raise ValueError('development needs within-recording controls')
        atomic_json(cache,{'seal_sha256':sha(seal_path),'implementation_sha256':sha(Path(__file__)),
                           'routes':routes,'maps':maps})
    frequency = frequency_baseline(train.sentences)
    greedy = make_panel(routes,'greedy',held.sentences,held.groups,frequency,maps,sha(ROOT/'experiment-manifests/NCM-154.json'),a.update)
    atomic_json(paired/'greedy_full400.json',greedy); write_examples(paired/'greedy_examples.html',greedy)
    import wandb
    for m,kind in zip(manifests,['control','lexical']):
        output = Path(m['artifact_root'])/f'update_{a.update:06d}'; output.mkdir(parents=True,exist_ok=True)
        full = make_panel(routes,kind,held.sentences,held.groups,frequency,maps,sha(ROOT/f'experiment-manifests/{m["experiment_id"]}.json'),a.update)
        full['experiment_id'] = m['experiment_id']; full['parent_checkpoint_sha256'] = seal['checkpoint_sha256']
        small = subset(full,positions); small.update(update=a.update,groups=held.groups[positions].tolist())
        atomic_json(output/'validation400.json',full); atomic_json(output/'validation94.json',small)
        write_examples(output/'examples.html',full)
        row = {'checkpoint_update':a.update,**panel_metrics(full,'validation400',expected_rows=400),
               **panel_metrics(small,'validation94',expected_rows=94),**panel_metrics(greedy,'greedy400',expected_rows=400)}
        baseline = m['development_reference']['metrics']; v = lambda k:row['validation400/'+k]; b = lambda k:baseline['validation400/'+k]
        higher = ['collapse_unique_outputs','collapse_effective_modes']; lower = ['collapse_top_output_fraction','collapse_repetitive_rows_fraction','collapse_empty_outputs_fraction']
        joint = (all(v(k)>b(k) for k in ['f1_content','rows_hit','words_hit','different_words_hit'])
            and all(v(k)>=b(k) for k in higher) and all(v(k)<=b(k) for k in lower)
            and (any(v(k)>b(k) for k in higher) or any(v(k)<b(k) for k in lower)))
        run = wandb.init(project=m['wandb']['project'],entity=m['wandb']['entity'],group=m['wandb']['group'],
                         id=m['wandb']['run_id'],name=m['wandb']['run_name'],resume='allow',config=m)
        run.define_metric('checkpoint_update')
        for prefix in ['validation400','validation94','greedy400']: run.define_metric(prefix+'/*',step_metric='checkpoint_update')
        run.summary.update({'gate/train_only_reload_identical':True,'gate/trainable_parameters':0})
        flag=f'checkpoint_{a.update}_complete'
        if not run.summary.get(flag,False): run.log(row); run.summary[flag]=True
        result = {'experiment_id':m['experiment_id'],'status':'COMPLETED_HISTORICAL_DIAGNOSTIC',
                  'update':a.update,'metrics':row,'joint_development_challenge_passed':joint,
                  'formal_scientific_pass':False,'wandb_url':run.url,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
                  'manifest_sha256':full['manifest_sha256'],'checkpoint_sha256':seal['checkpoint_sha256'],
                  'final_test_opened':False}
        run.summary.update({'status':result['status'],'joint_development_challenge_passed':joint}); run.finish()
        atomic_json(output/'result.json',result); print(json.dumps(result,indent=2),flush=True)
    if sha(checkpoint)!=seal['checkpoint_sha256']: raise ValueError('frozen parent checkpoint changed')
    atomic_json(paired/'COMPLETED.json',{'status':'COMPLETED_HISTORICAL_DIAGNOSTIC','update':a.update,
        'all_six_conditions':True,'all_400_rows':True,'all_94_rows':True,'train_only_replay_passed':True,'final_test_opened':False})


if __name__ == '__main__': main()
