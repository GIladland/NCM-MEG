"""Add the twelve historical panels to existing nine varsity + global SBERT ranks.
Uses unchanged saved-text scorer and rank/tie/control math, no recipe aggregation.
"""
import copy,datetime as dt,hashlib,inspect,json,signal,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import varsity_sentence_retrieval_20261208 as base
OUT=ROOT/'campaign-status/all_contenders_sbert_retrieval_20261208'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=False)
 reg=copy.deepcopy(read(base.REG));extpath=ROOT/'campaign-status/all_contenders_bertscore_retrieval_20261208/registration.json';ext=read(extpath)
 selected=[]
 for c in ext['cases']:
  if c['reuse_original_case'] or c['experiment']=='NCM-530':continue
  src=extpath.parent/c['key']/'panel.json';p=read(src);assert sha(src)==c['panel_sha256']
  assert p['epoch']==c['epoch'] and p['model_state_sha256']==c['model_state_sha256'] and p['manifest_sha256']==c['manifest_sha256']
  dest=OUT/c['key'];dest.mkdir();(dest/'panel.json').write_bytes(src.read_bytes())
  selected.append({**c,'recipe':'autoregressive_T5_baseline' if c['experiment']=='NCM-479' else 'historical_contender','seed':None})
 assert len(selected)==12 and any(c['experiment']=='NCM-479' and c['epoch']==34 for c in selected)
 source=inspect.getsource(base.run);site="for name in sorted(set(s['recipe'] for s in r['selected'])):";assert source.count(site)==1
 composed=source.replace(site,'for name in []:').replace('COMPLETED_9_FIXED_CHECKPOINTS_ALL278_ALL7_SBERT_RETRIEVAL','COMPLETED_12_HISTORICAL_FIXED_CHECKPOINTS_ALL278_ALL7_SBERT_RETRIEVAL')
 reg.update(selected=selected,authorization='User explicitly requests SBERT and BERTScore nDCG for all contenders including autoregressive T5 baseline NCM479/e34.',utc=dt.datetime.now(dt.timezone.utc).isoformat(),selection='Same frozen22 lexical-selected panels as BERTScore; reuse existing9+global SBERT, add12 historical panels, no retrieval-based checkpoint selection.',sources={'scripts/varsity_sentence_retrieval_20261208.py':sha(ROOT/'scripts/varsity_sentence_retrieval_20261208.py'),'scripts/all_contenders_sbert_retrieval_20261208.py':sha(__file__)},composed_scorer_sha256=hashlib.sha256(composed.encode()).hexdigest())
 reg['inputs'][str(extpath.relative_to(ROOT))]=sha(extpath)
 (OUT/'registration.json').write_text(json.dumps(reg,indent=2)+'\n');(OUT/'composed_scorer.py').write_text(composed)
 signal.alarm(12*3600)
 ns=dict(vars(base));ns.update(OUT=OUT,REG=OUT/'registration.json');exec(compile(composed,'<unchanged-retrieval-no-three-seed-aggregation>','exec'),ns);ns['run']()
if __name__=='__main__':
 try:main()
 except BaseException as e:
  if OUT.exists():(OUT/'failure.json').write_text(json.dumps({'error':repr(e),'automatic_retry':False})+'\n')
  raise
