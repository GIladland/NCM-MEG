"""Read-only proposal: early saved epochs dominated on recorded lexical criteria."""
import collections,concurrent.futures as cf,datetime as dt,hashlib,json,os,re,stat
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'campaign-status/early_checkpoint_storage_proposal_20261211'
RUNS=['NCM-527','NCM-528','NCM-529','NCM-530','NCM-531'];CONTROLS=['shuffled','circular','duration_matched','absent','mean_prediction']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8*2**20),b''):h.update(x)
 return h.hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def metrics(panel):
 fs=panel['strict_f1'];s=panel['secondary_metrics'];m={'content_F1':fs['matched'],'content_precision':panel['strict_precision']['matched'],'content_recall':panel['strict_recall']['matched'],'all_word_F1':s['matched']['all_word_macro_f1'],'negative_WER':-s['matched']['wer'],'content_margin':fs['matched']-max(fs[c] for c in CONTROLS)}
 if 'vocabulary' in panel:
  v=panel['vocabulary']['matched'];m.update(content_hits=v['correct_content_tokens'],content_types=v['correct_content_types'],content_hit_rows=v['content_hit_rows'])
 if 'collapse_diagnostics' in panel:
  raw=panel['collapse_diagnostics']['matched'];q=panel['whole_sentence_concentration']['matched']['case_whitespace_normalized'];m.update(unique_fraction=q['unique_fraction'] if 'unique_fraction' in q else q.get('unique_output_fraction',q['unique_count']/panel['rows'] if 'unique_count' in q else raw['unique_output_fraction']),negative_top1=-q.get('top1_fraction',raw['top1_fraction']),negative_top10=-q.get('top10_fraction',raw.get('top10_fraction',1)),negative_adjacent_repeat=-raw['adjacent_repeat_row_fraction'])
 for c in CONTROLS+['frequency_prior']:
  m['content_uplift_'+c]=fs['matched']-fs[c];m['all_word_uplift_'+c]=s['matched']['all_word_macro_f1']-s[c]['all_word_macro_f1'];m['WER_reduction_'+c]=s[c]['wer']-s['matched']['wer']
 return m

def main():
 assert not OUT.exists();OUT.mkdir();explicit=set()
 def walk(x):
  if isinstance(x,dict):
   for v in x.values():walk(v)
  elif isinstance(x,list):
   for v in x:walk(v)
  elif isinstance(x,str) and re.search(r'model_epoch_\d+\.pt$',x):explicit.add(str(Path(x) if x.startswith('/') else ROOT/x))
 for folder in ['experiment-manifests','experiment-plans']:
  for p in (ROOT/folder).glob('*.json'):walk(json.loads(p.read_text()))
 selected={'NCM-527':35,'NCM-528':22,'NCM-529':41,'NCM-530':38,'NCM-531':34};candidates=[];protection={};evidence={}
 for run in RUNS:
  d=ROOT/'artifacts'/run;panels={};groupmetrics={}
  for p in sorted(d.glob('validation*_native_epoch_*.json')):
   panel=json.loads(p.read_text());epoch=panel['epoch'];panels[epoch]={'metrics':metrics(panel),'panel_sha256':sha(p),'model_state_sha256':panel['model_state_sha256'],'update':panel['update'],'manifest_sha256':panel['manifest_sha256']};groupmetrics[epoch]={g:metrics(v) for g,v in panel['per_group'].items()}
  assert len(panels)==(50 if run=='NCM-529' else 40);protected=collections.defaultdict(list)
  for e in panels:
   if e>=20:protected[e].append('ALL_EPOCHS20PLUS_RETAINED')
  protected[selected[run]].append('EXPLICIT_SELECTED_CONTENDER')
  # Preserve every tied peak on every nonconstant recorded main/control metric.
  for group in ['pooled',*sorted(next(iter(groupmetrics.values())))]:
   mm={e:(p['metrics'] if group=='pooled' else groupmetrics[e][group]) for e,p in panels.items()}
   for metric in next(iter(mm.values())):
    values=[v[metric] for v in mm.values()]
    if max(values)-min(values)<=1e-15:continue
    best=max(values)
    for e,v in mm.items():
     if abs(v[metric]-best)<=1e-12:protected[e].append('TIED_RECORDED_PEAK:'+group+':'+metric)
  dims=['content_hits','content_types','content_F1','all_word_F1','content_margin','unique_fraction','negative_top1','negative_adjacent_repeat']
  dominating={}
  for e,p in panels.items():
   better=[other for other,v in panels.items() if other!=e and all(v['metrics'][k]>=p['metrics'][k]-1e-12 for k in dims) and any(v['metrics'][k]>p['metrics'][k]+1e-12 for k in dims)]
   if not better:protected[e].append('LEXICAL_AND_COLLAPSE_PARETO_FRONTIER')
   else:dominating[e]=better
  for e,p in panels.items():
   path=d/f'model_epoch_{e:03d}.pt'
   if str(path) in explicit:protected[e].append('EXPLICIT_MANIFEST_OR_PLAN_REFERENCE')
   if protected[e] or e>=20 or not path.exists():continue
   s=path.lstat();assert stat.S_ISREG(s.st_mode) and not path.is_symlink() and s.st_uid==os.getuid() and s.st_nlink==1;candidates.append({'path':str(path),'experiment':run,'epoch':e,'bytes':s.st_size,'inode':s.st_ino,'mtime_ns':s.st_mtime_ns,'links':s.st_nlink,'manifest_sha256':p['manifest_sha256'],'model_state_sha256':p['model_state_sha256'],'panel_sha256':p['panel_sha256'],'dominated_by_epochs':dominating[e],'recorded_metrics':p['metrics']})
  protection[run]={str(e):why for e,why in protected.items() if why};evidence[run]=panels
 def hashed(row):return {**row,'checkpoint_file_sha256':sha(row['path'])}
 with cf.ThreadPoolExecutor(max_workers=2) as pool:candidates=list(pool.map(hashed,candidates))
 result={'status':'READ_ONLY_EARLY_CHECKPOINT_PROPOSAL_NOT_APPROVED','utc':dt.datetime.now(dt.timezone.utc).isoformat(),'source_sha256':sha(__file__),'candidate_count':len(candidates),'candidate_bytes':sum(x['bytes'] for x in candidates),'candidates':candidates,'protected_epochs_and_reasons':protection,'selection_evidence':evidence,'retained':'Everyepoch20plus, allselectedcontenders, everytiedpeak on nonconstant saved lexical/uplift/WER/collapse axes inclperrecording, lexical/collapseParetofrontier, allmanifests/plansnamedweights, allresumes, allotherexperiments andallpredictions/metrics','limitations':'Not a claim of non-winning on uncomputed SBERT/BERTScore. Removing listedweights would prevent future generation/ablation for thoseepochs unless exactweights separatelyarchived. No deletion or mutation performed.','user_approval_required':True,'mutations':0};save(OUT/'proposal.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['candidates','protected_epochs_and_reasons','selection_evidence']}),flush=True)
if __name__=='__main__':main()
