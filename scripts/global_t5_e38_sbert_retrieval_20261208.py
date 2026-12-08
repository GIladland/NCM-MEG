"""GlobalT5e38 exact same SBERT retrieval protocol as fixed varsity9.

One additive native278/all7 checkpoint; reuse tested source/math/probes, skip
only three-seed aggregation for this one-seed measurement. No generation/fitting.
"""
import copy,gzip,hashlib,inspect,json,sys,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import varsity_sentence_retrieval_20261208 as base
OUT=ROOT/'campaign-status/global_t5_e38_sbert_retrieval_20261208'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
 OUT.mkdir(exist_ok=False);r=copy.deepcopy(read(base.REG));p=read(ROOT/'campaign-status/global_t5_e38_semantics_20261208/NCM-530_e38_s84/panel.json');assert (p['epoch'],p['update'],p['rows'])==(38,52706,278)
 key='NCM-530_s84_e38';dest=OUT/key;dest.mkdir();(dest/'panel.json').write_text(json.dumps(p)+'\n')
 source=inspect.getsource(base.run);site="for name in sorted(set(s['recipe'] for s in r['selected'])):";assert source.count(site)==1
 composed=source.replace(site,'for name in []:').replace('COMPLETED_9_FIXED_CHECKPOINTS_ALL278_ALL7_SBERT_RETRIEVAL','COMPLETED_GLOBALT5_E38_ALL278_ALL7_SBERT_RETRIEVAL')
 r.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),authorization='User clarifies globalT5 e38 comparison should be retrievalnDCG, not scalarSBERT/BERTScore; run same SBERT retrieval protocol Dec8.',selected=[{'key':key,'experiment':'NCM-530','recipe':'global_T5','seed':84,'epoch':38,'update':52706,'model_state_sha256':p['model_state_sha256'],'manifest_sha256':p['manifest_sha256'],'panel_sha256':sha(dest/'panel.json')}],selection='Previously fixed globalT5 lexicalpeak38, one seed, compare descriptively to fixedvarsity9 without retrievalcheckpointsearch.',sources={'scripts/varsity_sentence_retrieval_20261208.py':sha(ROOT/'scripts/varsity_sentence_retrieval_20261208.py'),'scripts/global_t5_e38_sbert_retrieval_20261208.py':sha(__file__)},composed_scorer_sha256=hashlib.sha256(composed.encode()).hexdigest(),one_seed_no_recipe_aggregation=True)
 r['inputs'].update({'campaign-status/global_t5_e38_semantics_20261208/NCM-530_e38_s84/panel.json':sha(ROOT/'campaign-status/global_t5_e38_semantics_20261208/NCM-530_e38_s84/panel.json')})
 (OUT/'registration.json').write_text(json.dumps(r,indent=2)+'\n');ns=dict(vars(base));ns.update(OUT=OUT,REG=OUT/'registration.json');exec(compile(composed,'<unchanged-varsity-retrieval-one-global-checkpoint>','exec'),ns);ns['run']()
if __name__=='__main__':
 try:main()
 except BaseException as e:
  if OUT.exists():(OUT/'failure.json').write_text(json.dumps({'error':repr(e),'automatic_retry':False},indent=2)+'\n')
  raise
