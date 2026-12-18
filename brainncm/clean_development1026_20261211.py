"""Population-only1026 adaptation; training/model kernels remain inherited."""
import inspect
from . import t5_scaling_runtime_20261207 as parent
PRODUCTION=parent.production_source;NAMESPACE=parent.namespace;TECHNICAL=parent.technical_source

def production_source(rows):
 if rows==1026:return PRODUCTION(1027).replace('1027','1026')
 return PRODUCTION(rows)
def score_outputs(outputs,targets,groups):
 fn=parent.compile_function(inspect.getsource(parent.score_outputs).replace('!=1027','!=1026'),dict(parent.__dict__),'clean1026-score');return fn(outputs,targets,groups)
def namespace(rows):
 if rows!=1026:return NAMESPACE(rows)
 n=NAMESPACE(1027);n['score_outputs']=score_outputs
 n['calculate_dev_objective']=parent.composed_function(n['calculate_dev_objective'],[('1027','1026')],'clean1026-dev-objective')
 route=n['calculate_secondary_route_diagnostic'];n['calculate_secondary_route_diagnostic']=parent.compile_function(inspect.getsource(route),{**route.__globals__,'score_outputs':score_outputs},'clean1026-route')
 telemetry=n['telemetry_row'];legacy=telemetry.__globals__['legacy_telemetry'];legacy=parent.composed_function(legacy,[('1027','1026')],'clean1026-legacy-telemetry');n['telemetry_row']=parent.compile_function(inspect.getsource(telemetry).replace('1027','1026'),{**telemetry.__globals__,'legacy_telemetry':legacy},'clean1026-telemetry');return n
def technical_source(source):
 return TECHNICAL(source.replace('1026','1027')).replace('1027','1026') if 'validation1026' in source else TECHNICAL(source)
def proof_source(rows):
 return PROOF(1027).replace('1027','1026') if rows==1026 else PROOF(rows)
def resize_function(function):
 source=inspect.getsource(inspect.unwrap(function));old='1026' if '1026' in source else '1027' if '1027' in source else '278';return parent.composed_function(function,[(old,'32')],'clean1026-training32-helper')
def install():
 parent.production_source=production_source;parent.namespace=namespace;parent.technical_source=technical_source
 import t5_scaling_worker_20261207 as worker
 worker.proof_source=proof_source;worker.resize_function=resize_function
 import t5_scaling_campaign_20261207 as campaign
 original=campaign.assets_check
 def assets_check(root):
  if root.parent.name!='boilerplate_train_clean_dev_20261211':return original(root)
  fn=parent.compile_function(inspect.getsource(ASSETS_CHECK).replace('!=1027','!=1026'),dict(campaign.__dict__),'clean1026-assets-check');return fn(root)
 campaign.assets_check=assets_check
# Captured originals are immutable; install is once per fresh process.
import t5_scaling_worker_20261207 as _worker
PROOF=_worker.proof_source
import t5_scaling_campaign_20261207 as _campaign
ASSETS_CHECK=_campaign.assets_check
