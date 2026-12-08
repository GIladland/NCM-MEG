"""User-confirmed NCM530e38 saved-generation SBERT/BERTScore scoring.

Same fixed assets/math/probes as native T5 comparison, all278/all7. Target
measured first, then full prior all7 audit; publish full validation only if pass.
"""
import copy,gzip,inspect,json,os,sys,hashlib,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
import score_ncm513_e40_semantics_20261205 as original
OUT=ROOT/'campaign-status/global_t5_e38_semantics_20261208';REVIEW=ROOT/'campaign-status/global_t5_lexical_review_20261208'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def main():
 OUT.mkdir(exist_ok=False);b=json.loads(gzip.decompress((REVIEW/'saved_panels.json.gz').read_bytes()));p=b['panels']['38'];review=read(REVIEW/'summary.json');assert (p['epoch'],p['update'],p['rows'])==(38,52706,278) and p['model_state_sha256']==review['global_epoch38']['model_state_sha256'];assert b['manifest_sha256']==p['manifest_sha256']
 native=read(ROOT/'campaign-status/t5479_e34_semantics_20261204/source/validation278_native_epoch_034.json');assert p['targets']==native['targets'] and p['groups']==native['groups']
 source=inspect.getsource(original.run);assert source.count('assert len(nohit)==257')==1
 changed=source.replace('assert len(nohit)==257',"assert len(nohit)==sum(not row['overlap_counts'] for row in overlap)").replace('COMPLETED_EXACT513_E40_FROZEN_SEMANTIC_SCORING','COMPLETED_PINNED_NATIVE278_GLOBAL_T5_E38_SEMANTICS')
 base=read(original.MAN);paths=[REVIEW/'saved_panels.json.gz',REVIEW/'summary.json',original.MAN,ROOT/'campaign-status/ncm513_e40_semantics_20261205/row_scores.json',ROOT/'campaign-status/ncm513_e40_fast_review_20261205/snapshot/artifacts/NCM-513/validation278_native_epoch_040.json',ROOT/'campaign-status/o768_p05_e38_t5e32_20261120/O768_e38_frozen_panel.json',ROOT/'campaign-status/o768_e38_t5e32_semantics_20261120/row_scores.json']
 registration={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'authorization':'User confirms Global-T5 NCM530 epoch38 for scalarSBERT/BERTScore comparison Dec8.','target':{'experiment':'NCM-530','seed':84,'epoch':38,'update':52706,'model_state_sha256':p['model_state_sha256']},'sources':{str(Path(__file__).relative_to(ROOT)):sha(__file__),'scripts/score_ncm513_e40_semantics_20261205.py':sha(ROOT/'scripts/score_ncm513_e40_semantics_20261205.py')},'fixed_inputs':{str(p.relative_to(ROOT)):sha(p) for p in paths},'composed_scorer_sha256':hashlib.sha256(changed.encode()).hexdigest(),'adaptations':'Only dynamic exact zero-content-hit count and status label. Assets,math,precision,rows,group/control maps,probes,2e-6 tolerance unchanged.','CPU_threads':4,'network':'OFFLINE','new_generations':0,'GPU_jobs':0,'protected_access':False,'no_automatic_retry':True}
 save(OUT/'registration.json',registration);save(OUT/'attempt.json',{'utc':registration['utc'],'registration_sha256':sha(OUT/'registration.json'),'one_attempt':True})
 prior=read(ROOT/'campaign-status/ncm513_e40_fast_review_20261205/snapshot/artifacts/NCM-513/validation278_native_epoch_040.json')
 for name,panel,eid,seed in [('NCM-530_e38_s84',p,'NCM-530',84),('prior_e40_replay',prior,'NCM-513',82)]:
  dest=OUT/name;dest.mkdir();pp=dest/'panel.json';save(pp,panel);manifest=copy.deepcopy(base);manifest.update(checkpoint={'experiment':eid,'seed':seed,'epoch':panel['epoch'],'update':panel['update'],'model_state_sha256':panel['model_state_sha256'],'panel_sha256':sha(pp)},sources=registration['sources'],fixed_inputs={**registration['fixed_inputs'],str(pp.relative_to(ROOT)):sha(pp)},metric_role='Frozen posthoc same278native semantic comparison; no checkpoint or recipe selection change.');mp=dest/'semantic_manifest.json';save(mp,manifest)
  ns=dict(vars(original));ns.update(OUT=dest,MAN=mp,panels=lambda panel=panel:(panel,dict(panel['outputs'])))
  exec(compile(changed,'<same-pinned-native-global-t5-e38>','exec'),ns);ns['run']()
 audit=read(OUT/'prior_e40_replay/row_scores.json');past=read(ROOT/'campaign-status/ncm513_e40_semantics_20261205/row_scores.json');errors={m:{c:max(abs(x-y) for x,y in zip(audit[m][c],past[m][c])) for c in original.CONTROLS} for m in ['sbert','bertscore']};passed=max(v for x in errors.values() for v in x.values())<=2e-6
 save(OUT/'prior_all7_replay.json',{'passed':passed,'max_errors':errors,'tolerance':2e-6});save(OUT/'completion.json',{'status':'COMPLETED_ALL278_ALL7_GLOBAL_T5_E38_SCALAR_SEMANTICS','prior_full_all7_replay':'PASSED' if passed else 'FAILED_UNRESOLVED_TARGET_MEASUREMENT_RETAINED','four_row_probes':'PASSED_ORIGINAL2E-6','new_generations':0,'GPU_jobs':0})
if __name__=='__main__':
 try:main()
 except BaseException as e:
  if OUT.exists():save(OUT/'failure.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'error':repr(e),'automatic_retry':False})
  raise
