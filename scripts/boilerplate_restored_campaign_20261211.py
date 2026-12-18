"""Source-bound adapter for fresh boilerplate-restored55k/66k training."""
import hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
def composed_source():
 source=(ROOT/'scripts/t5_scaling_55k66k_20261211.py').read_text()
 changes={
 'import prepare_t5_scaling_55k66k_20261211 as prep':'import prepare_boilerplate_restored_training_20261211 as prep',
 "BASE=ROOT/'campaign-status/t5_scaling_55k66k_20261211'":"BASE=ROOT/'campaign-status/boilerplate_restored_training_20261211'",
 "PLAN='experiment-plans/t5_scaling_55k66k_20261211.json'":"PLAN='experiment-plans/boilerplate_restored_training_20261211.json'",
 'submit-jobs/t5_scaling_55k66k_cpu_20261211.sbatch':'submit-jobs/boilerplate_restored_cpu_20261211.sbatch',
 'submit-jobs/t5_scaling_55k66k_gpu_20261211.sbatch':'submit-jobs/boilerplate_restored_gpu_20261211.sbatch',
 '55460':'55750','66552':'66842',
 'REGISTERED_AUTHORIZED55K66K_BEFORE_MODEL_FITTING':'REGISTERED_AUTHORIZED_BOILERPLATE_RESTORED_BEFORE_MODEL_FITTING',
 'fresh_nested_scaling55k66k_minimum_duration_shift':'fresh_nested_scaling55k66k_boilerplate_restored',
 't5-scaling-{N}-s84-v1':'t5-scaling-{N}-boilerplate-s84-v1',
 'T5 scaling | {N} | seed84':'T5 scaling + boilerplate | {N} | seed84',
 "' trainingrows; minimum duration-mix TV='":"' training rows with290restored boilerplate spans; duration-mix TV='",
 ' return total\n':' return total+prep.obligations()\n'}
 for before,after in changes.items():
  assert before in source,before
  source=source.replace(before,after)
 return source

def namespace():
 source=composed_source();ns={'__file__':__file__,'__name__':'boilerplate_restored_bound_module'};exec(compile(source,'<source-bound-boilerplate-restored-campaign>','exec'),ns)
 # Native marked groups stay fixed; new training exposure is an extra annotation.
 original=ns['quality_update']
 def quality_update(cell):
  original(cell)
  from brainncm.development_quality_20261208 import aggregate
  from brainncm.content_words_relational_v2 import content_overlap_metrics
  import prepare_boilerplate_restored_training_20261211 as prep
  flags=[json.loads(x) for x in __import__('gzip').decompress((prep.OUT/'development1027_annotations.jsonl.gz').read_bytes()).decode().splitlines()]
  for p in sorted((ROOT/'artifacts'/cell['experiment_id']).glob('validation1027_native_epoch_*.json'),reverse=True)[:1]:
   dest=ns['OUT']/'quality'/('restored_exposure_'+p.name)
   if dest.exists():continue
   panel=prep.read(p);assert all(f['row']==i and f['reference']==panel['targets'][i] and f['group']==panel['groups'][i] for i,f in enumerate(flags));masks={k:[i for i,f in enumerate(flags) if f['known_restored_training_text']==v] for k,v in [('known_restored_boilerplate_text',True),('other_references',False)]};result={'panel_sha256':prep.sha(p),'model_state_sha256':panel['model_state_sha256'],'exposure_annotation_sha256':prep.sha(prep.OUT/'development1027_annotations.jsonl.gz'),'groups':{}}
   for k,ids in masks.items():
    result['groups'][k]={}
    for condition,texts in panel['outputs'].items():
     g=[texts[i] for i in ids];refs=[panel['targets'][i] for i in ids];v=aggregate(g,refs)
     if ids:v.update(content_overlap_metrics(g,refs)|{}) ;v.pop('per_sample',None)
     result['groups'][k][condition]=v
   prep.save(dest,result)
 ns['quality_update']=quality_update
 return ns
if __name__=='__main__':
 action=sys.argv[1];assert action in ['register','review','watch','worker','start','tick'];namespace()[action]()
