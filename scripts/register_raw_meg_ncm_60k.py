#!/usr/bin/env python3
"""Register NCM-046..049 for the raw-MEG conformer/NCM 60k campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()


def parent(path: Path, *, required_now=True):
    if not path.is_file(): raise FileNotFoundError(path)
    return {"path":str(path),"sha256":digest(path),"required_now":required_now}


def write(path: Path, value: dict, *, replace=False):
    if path.exists():
        old=json.loads(path.read_text())
        if old != value: raise FileExistsError(f"refusing to rewrite {path}")
        return
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--assets-dir",type=Path,required=True)
    p.add_argument("--xsum-dir",type=Path,required=True)
    p.add_argument("--meg2sem-root",type=Path,required=True)
    p.add_argument("--mode",choices=("stage0","stage0-recovery","remaining"),required=True)
    a=p.parse_args(); project=a.project
    manifests=project/"experiment-manifests"; artifacts=project/"artifacts"
    contract=manifests/"raw_meg_conformer_ncm_60k_v1.contract.md"
    common_parents={
        "scientific_contract":parent(contract),
        "trainer":parent(project/"scripts/train_raw_meg_ncm_60k.py"),
        "stage0_runner":parent(project/"scripts/prepare_raw_meg_ncm_60k.py"),
        "registration":parent(project/"scripts/register_raw_meg_ncm_60k.py"),
        "validator":parent(project/"scripts/validate_raw_meg_ncm_60k.py"),
        "raw_asset_audit":parent(a.assets_dir/"audit.json"),
        "raw_signals_manifest":parent(a.assets_dir/"signals.json"),
        "raw_metadata":parent(a.assets_dir/"metadata.npz"),
        "raw_train_indices":parent(a.assets_dir/"train_indices.npy"),
        "raw_validation_indices":parent(a.assets_dir/"validation_indices.npy"),
        "ncm034_epoch20":parent(artifacts/"NCM-034/epoch_020.pt"),
        "ncm034_manifest":parent(manifests/"NCM-034.json"),
        "xsum_manifest":parent(a.xsum_dir/"manifest.json"),
        "conformer_source":parent(a.meg2sem_root/"brainmagick/brain_model.py"),
    }
    base={"schema":"brainncm_experiment_v1","campaign":"raw_meg_conformer_ncm_60k_v1",
        "question":"Can jointly trained raw-MEG conformer conditioning prevent NCM corpus-prior collapse and recover sentence content?",
        "baseline":"Fixed NCM-034 epoch-20 bridge/NCM state; fresh PBD-038 conformer architecture; frozen XSum VQ-VAE.",
        "principal_change":"Replace cached predicted ADA with a trainable raw-MEG conformer in the generation path.",
        "representation_source":"Raw short-sentence MEG passed through the registered trainable conformer.",
        "no_exact_generation":True,"test_lock_state":"NO_PROSPECTIVE_FINAL_TEST_ASSIGNED",
        "evidence_label":"HISTORICALLY_DEVELOPMENT_EXPOSED_SHERLOCK11_12_DIAGNOSTIC",
        "data":{"assets":str(a.assets_dir),"excluded_sherlock1_sessions":[11,12],"held_report":"Sherlock1 sessions11/12 only",
            "held_role":"historical diagnostic; not untouched final test","token_rule":"GPT-2 tokens including EOS <=48"},
        "trainable_parameters":["fresh conformer","NCM-034 ADASoftPrefix bridge","NCM-034 next-concept transformer"],
        "frozen_parameters":["VQ text autoencoder","VQ codebooks","GPT-2 tokenizer"],
        "primary_metric":{"name":"core_lexical_v1 row-macro strict content-word F1","margin":"matched minus strongest registered control"},
        "controls":["matched","within_recording_circular","within_recording_shuffled","absent","train_prediction_mean","frequency_prior"],
        "seeds":{"parameter_seed":82,"permutation_seed":82,"bootstrap_seed":82,"decoding":"greedy, CFG off"},
        "selection_rule":"Fixed registered endpoint; sessions11/12 are never used for checkpoint selection.",
        "parents":common_parents,"wandb":{"project":"Principled_BrainNCM","group":"raw_meg_conformer_ncm_60k_v1"}}
    if a.mode in {"stage0","stage0-recovery"}:
        stage0_parents={**common_parents,"launcher":parent(project/"submit-jobs/prepare_ncm046_raw_meg_stage0.sbatch")}
        m={**base,"experiment_id":"NCM-046","stage":"0-raw-meg-assets","artifact_root":str(artifacts/"NCM-046"),
            "status":"PLANNED","principal_change":"Audit and freeze the raw-MEG train/capacity/sessions11-12 row populations.",
            "trainable_parameters":[],"completion_gate":{"written_audit":True,"unresolved_overlap":0},
            "parents":stage0_parents,"wandb":{**base["wandb"],"run_id":"ncm046-raw-meg-stage0-s82","run_name":"NCM-046 raw-MEG stage 0 audit"}}
        manifest_path=manifests/"NCM-046.json"
        if a.mode=="stage0-recovery":
            old=json.loads(manifest_path.read_text())
            m["recovery_history"]=[{"attempt":1,"slurm_job_id":"9196587","classification":"INFRASTRUCTURE_FAILED",
                "reason":"stage-0 runner imported a nonexistent tokenizer module before reading or generating scientific rows",
                "scientific_output_produced":False},{"attempt":2,"change":"load the identical registered local GPT-2 tokenizer directly"}]
            manifest_path.write_text(json.dumps(m,indent=2,sort_keys=True)+"\n")
        else:
            write(manifest_path,m)
        print(manifest_path); return

    ready=artifacts/"NCM-046/READY.json"; audit=artifacts/"NCM-046/audit.json"
    if json.loads(ready.read_text()).get("status")!="PASSED": raise RuntimeError("NCM-046 not passed")
    audited={"stage0_ready":parent(ready),"stage0_audit":parent(audit)}
    specs=[
      ("NCM-047","2a-raw-meg-capacity4",5000,[100,500,1000,2000,5000],4,None,{"matched_strict_f1_min":.80,"worst_control_margin_min":.50}),
      ("NCM-048","2b-raw-meg-capacity32",10000,[500,1000,2000,5000,10000],32,artifacts/"NCM-047/PASSED.json",{"matched_strict_f1_min":.50,"worst_control_margin_min":.25}),
      ("NCM-049","3-raw-meg-fixed60k",60000,[],json.loads(audit.read_text())["eligible_train_rows"],artifacts/"NCM-048/PASSED.json",{"diagnostic_only":True}),
    ]
    for exp,stage,updates,evals,rows,marker,gate in specs:
        launcher={"NCM-047":"train_ncm047_raw_meg_capacity4.sbatch","NCM-048":"train_ncm048_raw_meg_capacity32.sbatch","NCM-049":"train_ncm049_raw_meg_60k.sbatch"}[exp]
        pp={**common_parents,**audited,"launcher":parent(project/"submit-jobs"/launcher)}
        prereq=None
        if marker is not None:
            prereq={"marker":str(marker),"required_status":"PASSED_FITTED"}
        m={**base,"experiment_id":exp,"stage":stage,"artifact_root":str(artifacts/exp),"status":"PLANNED","parents":pp,
           "data":{**base["data"],"train_rows":rows,"stage0_audit":str(audit)},
           "optimizer":{"name":"AdamW","batch_size":8,"num_workers":4,"conformer_learning_rate":1e-4,"bridge_learning_rate":3e-5,
               "ncm_learning_rate":1e-6,"weight_decay":.01,"condition_dropout":.10,"gradient_clip_norm":1.0,"eval_batch_size":16,
               "semantic_cosine_weight":3.0,"semantic_contrastive_weight":2.0,"contrastive_temperature":.07,"schedule":"cosine","minimum_lr_ratio":.1},
           "completion_gate":{"optimizer_updates":updates,"evaluation_updates":evals,"early_stopping":False},"success_gate":gate,
           "checkpoint_interval_updates":250,"runtime_prerequisite":prereq,
           "wandb":{**base["wandb"],"run_id":f"{exp.lower()}-raw-meg-s82","run_name":f"{exp} {stage}"}}
        write(manifests/f"{exp}.json",m); print(manifests/f"{exp}.json")


if __name__=="__main__": main()
