#!/usr/bin/env python3
"""Validate the fixed post-hoc NCM-034 epoch-20 → epoch-50 continuation."""

import argparse, hashlib, json
from pathlib import Path

from validate_experiment import PreflightError, validate as validate_base
from validate_legacy56_epoch20 import validate_resume_payload as validate_epoch20_payload

BUDGET={"minimum_epochs":50,"maximum_epochs":50,"start_epoch":20,
        "evaluation_epochs":[30,40,50],"expected_optimizer_updates":203800,
        "additional_optimizer_updates":122280,"early_stopping":False,
        "sessions11_12_evaluation_epochs":list(range(21,51))}

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
 return h.hexdigest()

def require(value,message):
 if not value: raise PreflightError(message)

def validate_resume_payload(value,*,initial):
 required={"models","optimizer","epoch","completed","global_step","python_rng","numpy_rng","torch_rng","cuda_rng","order","next_batch","totals","seen"}
 require(not(required-value.keys()) and bool(value.get("optimizer",{}).get("state")),"missing full resume state")
 if initial:
  require((value["epoch"],value["completed"],value["global_step"],value["order"],value["next_batch"])==(20,20,81520,None,0),"parent is not completed epoch-20 resume state")
 require(20 <= value["epoch"] <= 50 and 81520 <= value["global_step"] <= 203800,"resume cursor outside epoch-50 continuation")

def validate(manifest_path,launcher_path=None):
 m=json.loads(Path(manifest_path).read_text()); parent=json.loads(Path(m["parents"]["parent_manifest"]["path"]).read_text())
 require((m.get("experiment_id"),m.get("campaign"),m.get("stage"))==("NCM-050","legacy56_epoch50_posthoc_v1","3-pilot-legacy56-epoch50-posthoc"),"wrong lineage")
 require(m.get("completion_gate")==BUDGET,"epoch-50 budget changed")
 for key in ("data","optimizer","seeds","adaptation","trainable_parameters","frozen_parameters","primary_metric","representation_source","controls","no_exact_generation","test_lock_state","evidence_label"):
  require(m.get(key)==parent.get(key),f"parent recipe changed: {key}")
 require(m.get("selection_rule")=="Fixed epoch-50 endpoint; sessions11/12 are diagnostic-only at epochs 21-50 and never select, stop, or alter training.","selection changed")
 panel=m.get("sessions11_12_diagnostic",{})
 require(panel.get("required_each_epoch") is True and panel.get("epochs")==list(range(21,51)),"sessions11/12 epoch schedule changed")
 require(panel.get("selection_role")=="diagnostic_only_never_selects_or_stops","sessions11/12 diagnostic role changed")
 require(panel.get("panel_path")==m["parents"]["sessions11_12_panel"]["path"],"sessions11/12 panel binding changed")
 require(panel.get("panel_rows")==425 and panel.get("session_rows")=={"11":217,"12":208},"sessions11/12 population changed")
 scheduler=m.get("scheduler_budget",{})
 require(scheduler.get("maximum_segments")==3 and scheduler.get("hours_per_segment")==12
         and scheduler.get("segment_end_epochs")==[30,40,50],"scheduler segmentation changed")
 c=m["continuation"]
 require(c.get("experiment_id")=="NCM-034" and c.get("start_epoch")==20 and c.get("start_global_step")==81520 and c.get("mode")=="full_model_optimizer_rng_sampler_cursor","exact continuation required")
 require(c.get("checkpoint")==m["parents"]["parent_resume"]["path"] and c.get("manifest_sha256")==m["parents"]["parent_manifest"]["sha256"],"parent binding changed")
 require(m.get("posthoc_after_sherlock12_epoch20") is True,"post-hoc status missing")
 checked=validate_base(Path(manifest_path),Path(launcher_path) if launcher_path else None)
 result=json.loads(Path(m["parents"]["parent_result"]["path"]).read_text())
 require(result.get("epochs_completed")==20 and result.get("updates_completed")==81520 and result.get("checkpoint_reload_identical") is True,"parent completion invalid")
 require(digest(c["checkpoint"])==m["parents"]["parent_resume"]["sha256"],"parent resume hash changed")
 return checked

if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--launcher',type=Path); a=p.parse_args()
 print(json.dumps(validate(a.manifest,a.launcher),indent=2),flush=True)
