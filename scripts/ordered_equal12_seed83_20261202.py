"""Fresh seed-83 replication of the ordered 12+12 native ADA/p05 recipe."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from brainncm.capacity_early_pass_20261130 import compose, validate_evidence
from brainncm.ordered_equal12_source_20261201 import (
    campaign_main as ordered_campaign,
    proof_main as ordered_proof,
    replace_once,
    training_main as ordered_training,
)
from register_code_corruption import read, sha


ENTRY = "ordered_equal12_seed83_20261202"
TRAINER = f"scripts/train_{ENTRY}.py"
PLAN_PATH = "experiment-plans/ordered_equal12_seed83_20261202.json"
OUT = ROOT / "campaign-status" / ENTRY
SEED = 83
CPU_BATCH = "submit-jobs/ordered_equal12_seed83_cpu_20261202.sbatch"
GPU_BATCH = "submit-jobs/ordered_equal12_seed83_gpu_20261202.sbatch"
RUN_ID = "pnt-ordered-equal12-p05-38-v1-native-s83"


def training_main():
    """Use the same training body with the prospective capacity rule."""
    return compose(ordered_training())


def proof_main(root):
    """Demonstrate the actual production path on independent train-only rows."""
    source = ordered_proof(root)
    changes = (
        ("from ordered_equal12_campaign_20261201 import OUT,FAMILY,verify_registration,now",
         f"from {ENTRY} import OUT,FAMILY,SEED,verify_registration,now"),
        ("from brainncm.ordered_equal12_source_20261201 import training_main as transformed_main",
         f"from {ENTRY} import training_main as transformed_main"),
        (" model=Models(FAMILY,82,ROOT,vocab,device)", " set_seed(SEED);model=Models(FAMILY,SEED,ROOT,vocab,device)"),
        (" if model.initial_encoder_sha256!=read(asset/'fresh_encoder_seed82.json')['encoder_sha256']:raise ValueError('Fresh released encoder differs')",
         """ seed_encoder_hash=model.initial_encoder_sha256
 if SEED!=83 or reg['seed']!=SEED or seed_encoder_hash==read(asset/'fresh_encoder_seed82.json')['encoder_sha256']:
  raise ValueError('Independent fresh seed83 encoder identity not established')"""),
        ("set_seed(20082);optimizer=", "set_seed(20000+SEED);optimizer="),
        (" reference=Reference('O768_EQUAL12_CC05_NOAUX',82,ROOT,vocab,device)",
         " set_seed(SEED);reference=Reference('O768_EQUAL12_CC05_NOAUX',SEED,ROOT,vocab,device)"),
        ("experiment_id='TECHNICAL_QWEN11K_EQUAL12',family=FAMILY,phase=",
         "experiment_id='TECHNICAL_ORDERED_EQUAL12_SEED83',family=FAMILY,seed=SEED,phase="),
        (" objects=ResidentObjects(rows_factory,Models)",
         """ def verified_model(family,seed,root,vocabulary,device):
  if seed!=SEED:raise ValueError('Production proof fixture used the wrong seed')
  fresh=Models(family,seed,root,vocabulary,device)
  if initial_hash!={k:tensor_hash(getattr(fresh,k)) for k in initial_hash}:raise ValueError('Production fresh core differs from independent seed83 construction')
  return fresh
 objects=ResidentObjects(rows_factory,verified_model)"""),
        ("define_loss_dynamics_metrics=define_run_metrics,", "define_loss_dynamics_metrics=define_run_metrics,make_early_checker=None,"),
        (" receipt={'status':'PASSED',",
         """ seed_path=asset/f'fresh_encoder_seed{SEED}.json'
 if read(seed_path)!={'seed':SEED,'encoder_sha256':seed_encoder_hash}:raise ValueError('Train-only production did not bind the exact fresh encoder')
 seed_receipt={'path':str(seed_path),'sha256':sha(seed_path),'seed':SEED,'encoder_sha256':seed_encoder_hash}
 receipt={'status':'PASSED','seed':SEED,'seed_initialization_identity':seed_receipt,'production_fresh_core_matches':True,"""),
        ("ORDERED_EQUAL12_PROOF_PASSED", "ORDERED_EQUAL12_SEED83_PROOF_PASSED"),
    )
    for before, after in changes:
        source = replace_once(source, before, after)
    compile(source, "<ordered-equal12-seed83-proof>", "exec")
    return source


def verify_early(record, manifest):
    """Use the same measured gate checks at both stage handoff and admission."""
    path = ROOT / "experiment-manifests" / f"{manifest['experiment_id']}.json"
    validate_evidence(record, manifest, sha(path), OUT / "registration.json")


def verify_seed_identity(manifest, proof):
    """Bind the exact unfitted initialization identity written by train-only proof."""
    proof_identity = proof["seed_initialization_identity"]
    path = Path(manifest["data_root"]) / "fresh_encoder_seed83.json"
    if (proof["seed"] != SEED or proof["production_fresh_core_matches"] is not True or
        manifest["seed_initialization_identity"] != proof_identity or
        proof_identity["seed"] != SEED or proof_identity["path"] != str(path) or
        proof_identity["sha256"] != sha(path) or
        read(path) != {"seed": SEED, "encoder_sha256": proof_identity["encoder_sha256"]}):
        raise ValueError("Unbound or changed seed83 initializer identity")
    if proof_identity["encoder_sha256"] == read(path.with_name("fresh_encoder_seed82.json"))["encoder_sha256"]:
        raise ValueError("Seed83 encoder is not independent")
    prior = manifest["prerequisite"]
    if prior and Path(prior["marker"]).is_file():
        prior_manifest = read(ROOT / prior["manifest"])
        marker = read(Path(prior["marker"]))
        if marker.get("early_capacity_pass"):
            verify_early(marker, prior_manifest)


def campaign_source(root=ROOT):
    """Compose the existing bounded controller in a separate namespace and root."""
    source = ordered_campaign(root)
    changes = (
        ("from brainncm.ordered_equal12_source_20261201 import training_main,proof_main\n", ""),
        ("OUT=ROOT/'campaign-status/ordered_equal12_20261201';", f"OUT=ROOT/'campaign-status/{ENTRY}';"),
        ("PLAN='experiment-plans/ordered_equal12_replay_20261201.json'", f"PLAN='{PLAN_PATH}'"),
        ("TRAINER='scripts/train_ordered_equal12_20261201.py'", f"TRAINER='{TRAINER}'"),
        ("FILES=['scripts/ordered_equal12_campaign_20261201.py', TRAINER, 'scripts/run_ordered_equal12_20261201.py',",
         f"""FILES=['scripts/{ENTRY}.py', TRAINER, '{CPU_BATCH}', '{GPU_BATCH}',
 'brainncm/capacity_early_pass_20261130.py','scripts/ordered_equal12_campaign_20261201.py','scripts/run_ordered_equal12_20261201.py',"""),
        ("'full_epochs':38,'full_updates':END,'seed':82,'gates':plan['gates'],",
         "'full_epochs':38,'full_updates':END,'seed':SEED,'gates':plan['gates'],"),
        ("'pnt-ordered-equal12-replay-p05-38-v1-native-s82'", f"'{RUN_ID}'"),
        ("PrincipledNCM | O768 ordered 12+12 p05 contrastive replay | native | seed82",
         "PrincipledNCM | O768 ordered 12+12 p05 contrastive replication | native | seed83"),
        ("'comparison':'Fixed existing408 same ordered278 rows, complete trajectory1..38; common38 endpoint and34/36/38 window, descriptive best lexical checkpoints. Olde25 weights unavailable, frozen generated outputs retained. Exposed development, single seed; no confirmation/test claim.',",
         "'comparison':'NCM408 seed82 plus NCM467 same-seed replay on common exposed278, fixed38 and 34/36/38; qualify independent seed83 separately; no test claim.',"),
        ("'parents','initialization','conditioning_code_corruption'", "'parents','conditioning_code_corruption'"),
        ("m['seed']!=82", "m['seed']!=SEED or r['seed']!=SEED or m['initialization']!=seed_initialization(base)"),
        (" if proof['sources']!=r['sources']", " verify_seed_identity(m,proof)\n if proof['sources']!=r['sources']"),
        ("arm_set='ordered_equal12_20261201'", f"arm_set='{ENTRY}',seed=SEED,initialization=seed_initialization(m)"),
        ("  m['comparison_principal_change']=r['principal_change']",
         "  m['seed_initialization_identity']=read(OUT/'proof.json')['seed_initialization_identity']\n  m['comparison_principal_change']=r['principal_change']"),
        ("cmd+=['submit-jobs/ordered_equal12_cpu_20261201.sbatch']", f"cmd+=['{CPU_BATCH}']"),
        (",'submit-jobs/ordered_equal12_gpu_20261201.sbatch']", f",'{GPU_BATCH}']"),
        ("       if rec.get('early_capacity_pass') or end!=m['updates']:raise ValueError('Original fixed capacity budget not completed')",
         """       if rec.get('early_capacity_pass'):verify_early(rec,m)
       elif end!=m['updates']:raise ValueError('Original fixed capacity budget not completed')"""),
    )
    for before, after in changes:
        source = replace_once(source, before, after)
    source = source.replace("PNT_ORDERED_equal12_", "PNT_ORDERED_equal12_seed83_")
    compile(source, "<ordered-equal12-seed83-campaign>", "exec")
    return source


def seed_initialization(base):
    return replace_once(base["initialization"], "seed82", "seed83")


def worker_source(root=ROOT):
    """Bind the resident cache/proof/restart worker to the new campaign."""
    source = (Path(root) / "scripts/run_direct_equal12_20261201.py").read_text()
    for before, after in (
        ("import direct_equal12_campaign_20261201 as campaign", f"import {ENTRY} as campaign"),
        ("import train_direct_equal12_20261201 as trainer", f"import train_{ENTRY} as trainer"),
        ("from brainncm.direct_equal12_source_20261201 import proof_main", f"from {ENTRY} import proof_main"),
        ("DIRECT_EQUAL12_ACTION", "ORDERED_EQUAL12_SEED83_ACTION"),
    ):
        source = replace_once(source, before, after)
    return source


# Keep the base verifier, controller, and admission guards unchanged.
# The verified source edits above touch only the new seed, paths and early gates.
exec(compile(campaign_source(), __file__, "exec"), globals())
