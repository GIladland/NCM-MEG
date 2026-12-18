#!/usr/bin/env python3
"""Original-platform TRAIN32 absent-only context/flag numerical probe.

No signal reader, MEG array, free generation, optimizer or backward call exists
in this entrypoint. Training text supplies identical teacher labels only.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm'),
 '/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM','/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts']
import frozen471_absent_probe_campaign_20261203 as campaign
from brainncm.frozen471_absent_probe_20261203 import (
 CASES,budget,original_batch_blocks,constructor_flags,set_flags,named_parameters,
 tensor_witness,tensor_difference,summarize_absent,check_case_inventory,
 readiness,
)
from brainncm.frozen471_contribution_runtime_20261203 import MODEL_SHA,LEVELS,exact_diff,validate_checkpoint


def environment(torch,np):
    properties=torch.cuda.get_device_properties(0)
    xml=subprocess.run(['nvidia-smi','-q','-x'],check=True,text=True,capture_output=True,timeout=30).stdout
    tree=ET.fromstring(xml);inventory=[]
    for gpu in tree.findall('gpu'):
        inventory.append({'uuid':gpu.findtext('uuid'),'name':gpu.findtext('product_name'),
            'pci_bus_id':gpu.findtext('pci/pci_bus_id'),'architecture':gpu.findtext('product_architecture')})
    # A tiny technical allocation makes this process visible to NVML. Resolve
    # the allocated device by our PID, never by ordinal or same-name inventory.
    torch.empty(1,device='cuda');torch.cuda.synchronize()
    process_csv=subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],
        check=True,text=True,capture_output=True,timeout=30).stdout
    observed_uuid,uuid_source=resolve_uuid(getattr(properties,'uuid',None),os.getpid(),process_csv)
    return {'host':platform.node().split('.')[0],'python':platform.python_version(),'kernel':platform.release(),
        'platform':platform.platform(),'glibc':platform.libc_ver()[1],
        'torch':torch.__version__,'numpy':np.__version__,'torch_CUDA':torch.version.cuda,
        'CUDA_runtime_package':importlib.metadata.version('nvidia-cuda-runtime-cu12'),
        'cuDNN_package':importlib.metadata.version('nvidia-cudnn-cu12'),
        'cuDNN_api_version':torch.backends.cudnn.version(),'driver_version':tree.findtext('driver_version'),
        'driver_capability':tree.findtext('cuda_version'),'GPU':properties.name,'UUID':observed_uuid,
        'UUID_resolution':uuid_source,'CUDA_process_inventory':process_csv,
        'CUDA_visible_device_count':torch.cuda.device_count(),'NVML_inventory':inventory,
        'compute_properties':{'major':properties.major,'minor':properties.minor,
            'multi_processor_count':properties.multi_processor_count,'total_memory':properties.total_memory},
        'intraop_threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads(),
        'interop_override_applied':False,
        'math_flags':{'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'cudnn_benchmark':torch.backends.cudnn.benchmark,
            'cudnn_deterministic':torch.backends.cudnn.deterministic,'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'flash_sdp_enabled':torch.backends.cuda.flash_sdp_enabled(),
            'mem_efficient_sdp_enabled':torch.backends.cuda.mem_efficient_sdp_enabled(),
            'math_sdp_enabled':torch.backends.cuda.math_sdp_enabled()},
        'environment':{key:os.environ.get(key) for key in ['CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER','CUBLAS_WORKSPACE_CONFIG',
            'CUDA_LAUNCH_BLOCKING','PYTORCH_CUDA_ALLOC_CONF','OMP_NUM_THREADS']}}


def resolve_uuid(property_uuid,pid,process_csv):
    import re
    reported=str(property_uuid or '')
    if reported and not reported.startswith('GPU-'):reported='GPU-'+reported
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',reported):reported=None
    own={parts[1].strip() for line in process_csv.splitlines()
         if len(parts:=line.split(','))==2 and parts[0].strip()==str(pid)}
    if len(own)!=1:raise ValueError('Own allocated CUDA process UUID is absent or ambiguous')
    current=next(iter(own))
    if reported is not None and reported!=current:raise ValueError('CUDA properties and own-process UUID disagree')
    return current,'CUDA properties + own PID' if reported else 'own CUDA PID via nvidia-smi compute-apps'


def validate_environment(observed,expected):
    for key in ['host','python','kernel','glibc','GPU','driver_capability']:
        if observed[key]!=expected[key]:raise ValueError('Original observed platform mismatch: '+key)
    for key,value in [('torch',expected['actual_torch_build']),('numpy',expected['packages']['numpy']),
                      ('CUDA_runtime_package',expected['packages']['nvidia-cuda-runtime-cu12']),
                      ('cuDNN_package',expected['packages']['nvidia-cudnn-cu12'])]:
        if observed[key]!=value:raise ValueError('Original package mismatch: '+key)
    if observed['CUDA_visible_device_count']!=1 or observed['intraop_threads']!=4 or observed['interop_override_applied']:
        raise ValueError('Original device/thread execution boundary changed')


def main():
    descriptor=campaign.verify(review=True,heavy=True)
    allocation=campaign.verify_worker_allocation(descriptor)
    out=campaign.OUT/'output';out.mkdir(exist_ok=True)
    if (out/'probe_result.json').exists() or (out/'probe_started.json').exists():raise FileExistsError('One preserved probe attempt only')
    campaign.save(out/'probe_started.json',{'utc':campaign.now(),'job_id':os.environ.get('SLURM_JOB_ID'),
        'manifest_sha256':campaign.sha(campaign.MAN),'MEG_arrays':0,'generation_calls':0,'optimizer_updates':0})
    import numpy as np
    import torch
    from torch.nn import functional as F
    from brainncm.principled_runtime import evaluation,tensor_hash
    from brainncm.hierarchy_checkpoint_binding_20261121 import load_model_state_exact
    from brainncm.soft_prefix import forward_with_soft_prefix
    from train_validation_pilot import inputs_from_codes
    from train_capacity import set_seed
    import train_ordered_equal12_seed83_20261202 as original
    from frozen471_contribution_campaign_20261203 import model_hash
    torch.set_num_threads(4);set_seed(83)
    if not torch.cuda.is_available():raise RuntimeError('Registered original CUDA device required')
    observed=environment(torch,np)
    observed['original_GPU_UUID']=descriptor['platform']['UUID']
    observed['same_physical_GPU_as_original']=observed['UUID']==descriptor['platform']['UUID']
    observed['UUID_equality_is_admission_gate']=False
    campaign.save(out/'observed_environment.json',observed)
    validate_environment(observed,descriptor['platform'])
    asset=Path(descriptor['data_root']);device=torch.device('cuda')
    models=original.Models('O768_EQUAL12_CC05_NOAUX',83,ROOT,campaign.read(asset/'vocabulary.json')['words'],device)
    flags=constructor_flags(models)
    if any(value for key,value in flags.items() if key.startswith('vq.')):raise ValueError('Released VQ unexpectedly trainable')
    checkpoint=torch.load(campaign.CP,map_location='cpu',weights_only=False);validate_checkpoint(checkpoint,model_hash=model_hash)
    load_model_state_exact(models,checkpoint['models'])
    for module in models.modules:module.eval()
    models.vq.eval();vq_hash=tensor_hash(models.vq)
    if vq_hash!=descriptor['prior_audit_recheck']['VQ_state_sha256']:
        raise ValueError('Loaded released VQ differs from the prior full ancestor audit')
    if model_hash({name:getattr(models,name).state_dict() for name in ['encoder','bridge','decoder']})!=MODEL_SHA:
        raise ValueError('Loaded model differs from pinned epoch36')
    campaign.save(out/'constructor_parameter_flags.json',{'flags':flags,'eligible_parameters':sum(flags.values()),
        'actually_optimized_parameter_groups':[],'model_state_sha256':MODEL_SHA,'VQ_state_sha256':vq_hash})
    with np.load(asset/'train/metadata.npz',allow_pickle=False) as metadata:
        texts=metadata['sentence'].astype(str).tolist();allgroups=metadata['group'].astype(str).tolist()
    ids=descriptor['training32_indices'];groups=[allgroups[i] for i in ids]
    if groups!=descriptor['training32_groups']:raise ValueError('Original ordered training32 groups changed')
    blocks=original_batch_blocks(ids)
    if blocks!=descriptor['original_label_batch16_blocks']:raise ValueError('Original global label-batch membership changed')
    teacher_by_id={};block_witnesses=[]
    # Exact original label batching, no neural signal reader or prediction.
    with evaluation(models.modules):
        for block in blocks:
            labels=models.labels([texts[i] for i in block]).cpu()
            if labels.shape!=(len(block),200):raise ValueError('All200 original VQ teacher codes required')
            block_witnesses.append({'original_training_indices':block,'teacher_codes':tensor_witness(labels)})
            for i,label in zip(block,labels):teacher_by_id[i]=label.clone()
    teacher=torch.stack([teacher_by_id[i] for i in ids]);del teacher_by_id,texts
    campaign.save(out/'training_teacher_label_identity.json',{'training32_indices':ids,'original_batch16_blocks':block_witnesses,
        'selected_teacher_codes':tensor_witness(teacher),'training_text_rows_encoded':sum(map(len,blocks)),
        'generation_calls':0,'MEG_arrays':0,'teacher_labels_are_generation_inputs':False})
    fixed=[]
    with evaluation(models.modules):
        for start in range(0,32,8):
            labels=teacher[start:start+8].to(device);zero=torch.zeros(8,3072,device=device);one=torch.ones_like(zero)
            prefix,mask=models.bridge(zero,force_null=True);other,othermask=models.bridge(one,force_null=True)
            if not torch.equal(prefix,other) or not torch.equal(mask,othermask):raise ValueError('Force-null prefix depends on prediction fixture')
            inputs,targets=inputs_from_codes(models.vq,labels,models.decoder)
            if not torch.equal(targets,labels):raise ValueError('Original teacher-code target plumbing changed')
            # Preserve the actual original tensors and strides, notably the
            # expanded null mask's (0,1) layout. All forwards are read-only.
            fixed.append({'labels':labels.detach(),'prefix':prefix.detach(),'mask':mask.detach(),'inputs':inputs.detach()})
    fixed_witnesses=[{key:tensor_witness(value) for key,value in source.items()} for source in fixed]
    campaign.save(out/'fixed_teacher_and_null_route_identity.json',fixed_witnesses)
    expected=campaign.read(descriptor['fixture']['path'])['expected_absent'];reference_tensors={};results={};started=time.monotonic()

    def run_case(name,mode,flag_mode,*,reference=False):
        set_flags(models,flags,flag_mode=='all_frozen')
        context=torch.no_grad if mode=='no_grad' else torch.inference_mode
        rows=[];counts=[];witnesses=[]
        with context():
            for batch,source in enumerate(fixed):
                values=source
                logits=forward_with_soft_prefix(models.decoder,values['inputs'],values['prefix'],values['mask'])
                position_ce=F.cross_entropy(logits.flatten(0,1),values['labels'].flatten(),ignore_index=-100,reduction='none').view_as(values['labels'])
                nll,ns=models.nll(logits,values['labels'])
                if not torch.isfinite(nll).all():raise FloatingPointError('Nonfinite absent teacher NLL')
                reconstructed=torch.stack([part.mean(1) for part in position_ce.split(LEVELS,1)],1)
                if not torch.equal(nll,reconstructed):raise ValueError('NLL primitive and per-position CE reconstruction differ')
                cpu_nll=nll.cpu();rows.append(cpu_nll);counts.append(ns.cpu())
                current={'logits':logits.detach().cpu(),'position_CE':position_ce.detach().cpu(),
                         'GPU_per_row9_NLL':nll.detach().cpu(),'CPU_per_row9_NLL':cpu_nll.detach().cpu()}
                tensor_hashes={key:tensor_witness(value) for key,value in
                    {'logits':logits,'position_CE':position_ce,'GPU_per_row9_NLL':nll,'CPU_per_row9_NLL':cpu_nll}.items()}
                if reference:
                    reference_tensors[batch]={key:value.clone() for key,value in current.items()}
                comparisons={key:tensor_difference(reference_tensors[batch][key],value) for key,value in current.items()}
                data_witness={key:tensor_witness(value) for key,value in values.items()}
                if data_witness!=fixed_witnesses[batch]:
                    raise ValueError('Factorial condition changed fixed teacher/prefix/input values or layout')
                native_logits,_=models.logits(torch.zeros(8,3072,device=device),values['labels'],force_null=True)
                witnesses.append({'batch':batch,'training32_positions':list(range(batch*8,batch*8+8)),
                    'fixed_data':data_witness,'tensor_hashes':tensor_hashes,
                    'differences_from_original':comparisons,'actual_model_logits_vs_fixed_plumbing':tensor_difference(logits,native_logits)})
            row_nll=torch.cat(rows);row_counts=torch.cat(counts);summary=summarize_absent(models,row_nll,row_counts,groups)
        differences=exact_diff(expected,summary)
        value={'case':name,'mode':mode,'parameter_flags':flag_mode,'intraop':torch.get_num_threads(),
            'interop':torch.get_num_interop_threads(),'interop_override_applied':False,
            'eligible_parameters':sum(constructor_flags(models).values()),'actually_optimized_parameter_groups':[],
            'batches':witnesses,'per_row9_NLL':row_nll.tolist(),'position_counts':row_counts.tolist(),'absolute_absent':summary,
            'archive_exact':not differences,'archive_differences':differences,
            'all_fixed_plumbing_native_logits_exact':all(item['actual_model_logits_vs_fixed_plumbing']['equal'] for item in witnesses),
            'model_state_sha256':MODEL_SHA,'VQ_state_sha256':vq_hash,'optimizer_updates':0,'generation_calls':0,'MEG_arrays':0}
        campaign.save(out/(name+'.json'),value)
        print(json.dumps({'case':name,'archive_exact':value['archive_exact'],'differences':len(differences)}),flush=True)
        return value

    for name,(mode,flag_mode) in CASES.items():results[name]=run_case(name,mode,flag_mode,reference=name==next(iter(CASES)))
    check_case_inventory(results)
    repeat=run_case('original_profile_repeat','no_grad','original')
    original_case=results['original_no_grad_original_flags']
    set_flags(models,flags,False)
    final_hash=model_hash({name:getattr(models,name).state_dict() for name in ['encoder','bridge','decoder']})
    immutable=final_hash==MODEL_SHA and tensor_hash(models.vq)==vq_hash and all(value.grad is None for value in named_parameters(models).values())
    gates=readiness(results,repeat,immutable);ready=all(gates.values())
    result={'status':'PASSED_ORIGINAL_PROFILE_EXACT_ARCHIVED_ABSENT_REPLAY' if ready else 'FAILED_ORIGINAL_PROFILE_ARCHIVED_ABSENT_REPLAY',
        'utc':campaign.now(),'job_id':int(os.environ['SLURM_JOB_ID']),'manifest_sha256':campaign.sha(campaign.MAN),
        'epoch':36,'update':49932,'model_state_sha256':MODEL_SHA,'checkpoint_sha256':descriptor['checkpoint_sha256'],
        'observed_environment':observed,'worker_allocation':allocation,'readiness_gates':gates,'model_and_VQ_immutable':immutable,
        'cases':{name:{'archive_exact':value['archive_exact'],'difference_count':len(value['archive_differences']),
            'native_plumbing_exact':value['all_fixed_plumbing_native_logits_exact']} for name,value in results.items()},
        'readiness_case_fixed_before_probe':'original_no_grad_original_flags','automatic_full_replay':False,
        'budget':budget(),'elapsed_numeric_probe_seconds':time.monotonic()-started,
        'optimizer_updates':0,'generation_calls':0,'MEG_arrays':0,'development_or_protected_values_to_models':False}
    campaign.save(out/'probe_result.json',result)
    if not ready:raise ValueError('Original execution profile did not restore exact archived training32 absent NLL; no full replay')


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args();main()
