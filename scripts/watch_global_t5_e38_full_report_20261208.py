"""Bounded read-only report update; no scoring, inference or scheduler writes."""
import datetime as dt,gzip,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'campaign-status/global_t5_e38_full_report_20261208';BASE=ROOT/'campaign-status/all_contenders_bertscore_retrieval_20261208';ORIG=ROOT/'campaign-status/varsity_bertscore_retrieval_20261208'
def read(p):return json.loads(p.read_text())
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def main():
 deadline=dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=31)
 save('updater_receipt.json',{'pid':os.getpid(),'expires_utc':deadline.isoformat(),'poll_seconds':60,'no_new_scoring_or_generation_or_scheduler_writes':True})
 while dt.datetime.now(dt.timezone.utc)<deadline:
  p=BASE/'NCM-530_e38/result.json';m=p.parent/'full_same_recording_scores.json.gz'
  if p.exists() and m.exists():
   assert read(BASE/'four_row_probe.json')['passed'] and read(BASE/'prior_full_all7_replay.json')['passed']
   import numpy as np
   from sklearn.metrics import ndcg_score
   r=read(p);mat=json.loads(gzip.decompress(m.read_bytes()));errors=[]
   for group,conditions in mat.items():
    for condition,a in conditions.items():
     a=np.asarray(a);err=abs(ndcg_score(np.eye(len(a)),a,k=10,ignore_ties=False)-r['per_recording'][group]['conditions'][condition]['ndcg10']);assert err<1e-12;errors.append(err)
   save('BERTScore_retrieval_independent_check.json',{'status':'PASSED','matrices':len(errors),'max_error':max(errors),'result_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
   subprocess.run([sys.executable,str(ROOT/'scripts/render_global_t5_e38_full_report_20261208.py')],check=True)
   save('updater_completion.json',{'status':'REPORT_UPDATED_WITH_VERIFIED_BERTSCORE_RETRIEVAL','utc':dt.datetime.now(dt.timezone.utc).isoformat()})
   subprocess.run(['osascript','-e','display notification "Global-T5 e38 full report now includes BERTScore retrieval." with title "BrainNCM report updated"'],capture_output=True)
   return
  failures=[p for p in [BASE/'failure.json',ORIG/'failure.json'] if p.exists()]
  if failures:save('updater_stopped.json',{'status':'SCORING_STOPPED_OUTPUTS_PRESERVED','failures':[str(p) for p in failures]});return
  time.sleep(60)
 save('updater_stopped.json',{'status':'EXPIRED_REPORT_RETAINS_PENDING_STATUS'})
if __name__=='__main__':
 try:main()
 except Exception as e:save('updater_failure.json',{'error':repr(e),'no_automatic_retry':True});raise
