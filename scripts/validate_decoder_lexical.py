#!/usr/bin/env python3
"""Fail-closed source/data/gate validation for the decoder-word pair."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
REMOTE=Path('/data/engs-pnpl/glandau/BrainNCM')
sys.path.insert(0,str(ROOT))
from brainncm.wandb_validation_contract import validate_manifest,validate_manifest_set
from validate_training_collapse_probe import sha


def validate(path,pending=False,local_sources_only=False):
    m=json.loads(Path(path).read_text());number=int(m['experiment_id'].split('-')[1])
    if not 142<=number<=149 or m['campaign']!='decoder_lexical_v1':raise ValueError('unregistered decoder-word arm')
    phase=(number-142)%4;frozen=number>=146
    base=json.loads((ROOT/f'experiment-manifests/NCM-{121+phase:03d}.json').read_text())
    for key in ['optimizer','data','controls','seeds','completion_gate','success_gate']:
        if m[key]!=base[key]:raise ValueError('baseline recipe changed: '+key)
    expected={'kind':'strict_words_at_target_free_NCM_queries','weight':.20,'head_width':768,
              'head_seed':10082,'minimum_document_frequency':2,'dropped_rows':'excluded',
              'feature_pool':'mean_first4_query_hidden_after_final_layernorm','freeze_ncm':frozen,
              'train_mode_dropout':'same_as_direct_in_both_arms','label_invariance_tolerance':1e-6}
    if m['objective']!=expected:raise ValueError('decoder-word objective changed')
    if m['stage']!=base['stage'].replace('-content-word-','-decoder-word-'):raise ValueError('stage changed')
    if m['test_lock_state']!='LOCKED_UNAVAILABLE' or not m['no_exact_generation']:raise ValueError('generation/test boundary')
    groups=['fresh conformer','NCM-034 ADASoftPrefix bridge']
    if not frozen:groups+=['NCM-034 next-concept transformer']
    groups+=['training-only768-to-vocabulary decoder-query word head']
    if m['trainable_parameters']!=groups:raise ValueError('trainable groups changed')
    frozen_groups=list(base['frozen_parameters'])+(['all NCM-034 next-concept transformer parameters'] if frozen else [])
    if m['frozen_parameters']!=frozen_groups:raise ValueError('frozen groups changed')
    validate_manifest(m)
    siblings=[json.loads((ROOT/f'experiment-manifests/NCM-{n}.json').read_text()) for n in range(142,150)]
    validate_manifest_set(siblings)
    for sibling in siblings:
        n=int(sibling['experiment_id'].split('-')[1]);run='ncm149-frozen-decoder-word-supervision-s82' if n>=146 else 'ncm145-decoder-word-supervision-s82'
        if sibling['wandb']['run_id']!=run:raise ValueError('phase W&B identity changed')
    for record in m['parents'].values():
        source=Path(record['path'])
        if local_sources_only:
            try:relative=source.relative_to(REMOTE)
            except ValueError:continue
            if relative.parts[0] not in {'scripts','brainncm','submit-jobs','experiment-manifests'}:continue
            source=ROOT/relative
        if not source.is_file() or sha(source)!=record['sha256']:raise ValueError('changed parent: '+str(source))
    if local_sources_only:return m
    ready=Path(m['data']['selection_root'])/'READY.json';audit=json.loads(ready.read_text())
    if audit['status']!='PASSED':raise ValueError('unpassed original data audit')
    for relative,digest in audit['files'].items():
        if sha(ready.parent/relative)!=digest:raise ValueError('training selection changed')
    vocabulary=json.loads(Path(m['data']['vocabulary_path']).read_text())
    if (vocabulary['validation_used_for_vocabulary'] or vocabulary['test_opened']
            or vocabulary['training_rows']!=11315
            or vocabulary['train_indices_sha256']!=m['parents']['raw_train_indices']['sha256']):
        raise ValueError('lexical vocabulary boundary changed')
    prerequisite=m['runtime_prerequisite'];marker=Path(prerequisite['marker'])
    if marker.exists():
        receipt=json.loads(marker.read_text())
        if receipt.get('status') not in prerequisite['allowed_status']:raise ValueError('scientific prerequisite failed')
        if phase and receipt.get('manifest_sha256')!=sha(ROOT/f'experiment-manifests/NCM-{number-1}.json'):
            raise ValueError('prerequisite lineage changed')
    elif not pending:raise ValueError('missing scientific prerequisite')
    if phase==3 and m['scheduler_segments']['segment_end_updates']!=list(range(5000,60001,5000)):
        raise ValueError('fixed full budget changed')
    return m


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True,type=Path);p.add_argument('--pending',action='store_true');p.add_argument('--local-sources-only',action='store_true');a=p.parse_args()
    m=validate(a.manifest,a.pending,a.local_sources_only);print('VALID '+m['experiment_id'])
