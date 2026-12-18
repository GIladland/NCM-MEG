"""Training-only absent-prefix numerical localization; no MEG or generation."""
from __future__ import annotations
from collections import OrderedDict
import copy
import hashlib
import re

from .frozen471_contribution_runtime_20261203 import LEVELS, exact_diff

CASES = OrderedDict([
    ('original_no_grad_original_flags', ('no_grad', 'original')),
    ('no_grad_all_frozen', ('no_grad', 'all_frozen')),
    ('inference_original_flags', ('inference', 'original')),
    ('inference_all_frozen', ('inference', 'all_frozen')),
])
FAILED_SECONDS = 2740
PROBE_LIMIT_SECONDS = 2400
CONDITIONAL_REPLAY_LIMIT_SECONDS = 23400
ORIGINAL_TOTAL_SECONDS = 28800


def budget():
    return {'original_combined_GPU_seconds': ORIGINAL_TOTAL_SECONDS,
            'original_failed_GPU_seconds': FAILED_SECONDS,
            'remaining_after_failure_seconds': ORIGINAL_TOTAL_SECONDS-FAILED_SECONDS,
            'this_probe_max_GPU_seconds': PROBE_LIMIT_SECONDS,
            'conditional_full_replay_max_GPU_seconds': CONDITIONAL_REPLAY_LIMIT_SECONDS,
            'maximum_combined_reserved_seconds': FAILED_SECONDS+PROBE_LIMIT_SECONDS+CONDITIONAL_REPLAY_LIMIT_SECONDS,
            'unreserved_seconds': ORIGINAL_TOTAL_SECONDS-FAILED_SECONDS-PROBE_LIMIT_SECONDS-CONDITIONAL_REPLAY_LIMIT_SECONDS}


def conditional_replay_seconds(probe_elapsed_seconds):
    """A future reviewed replay is bounded by actual Slurm probe accounting."""
    if isinstance(probe_elapsed_seconds,bool) or not isinstance(probe_elapsed_seconds,int) or not 0<probe_elapsed_seconds<=PROBE_LIMIT_SECONDS:
        raise ValueError('Completed probe ElapsedRaw within its registered limit required')
    return min(CONDITIONAL_REPLAY_LIMIT_SECONDS,ORIGINAL_TOTAL_SECONDS-FAILED_SECONDS-probe_elapsed_seconds)


def original_batch_blocks(indices, *, population=11092, batch_size=16):
    """Whole original global label batches; never regroup the selected32 texts."""
    ids = [int(i) for i in indices]
    if len(ids)!=32 or len(set(ids))!=32 or any(not 0<=i<population for i in ids):
        raise ValueError('Exactly32 distinct original training indices required')
    return [list(range(start,min(start+batch_size,population)))
            for start in sorted({(i//batch_size)*batch_size for i in ids})]


def recover_expected_training_losses(actual, differences):
    """Recover only archived TRAIN32 values from its actual+exact-diff witness.

    This avoids reopening any development loss/text payload in the new probe.
    The failed comparison preserved every differing leaf's original value.
    """
    expected=copy.deepcopy(actual)
    for difference in differences:
        if set(difference)!={'path','expected','actual'}:
            raise ValueError('Only complete scalar exact-difference witnesses supported')
        path=difference['path']
        if not path.startswith('$.'):raise ValueError('Unexpected archived difference path')
        tokens=[]
        for name,index in re.findall(r'([^\.\[\]]+)|\[(\d+)\]',path[2:]):
            tokens.append(int(index) if index else name)
        cursor=expected
        for token in tokens[:-1]:cursor=cursor[token]
        if cursor[tokens[-1]]!=difference['actual']:
            raise ValueError('Difference witness does not match failed actual value')
        cursor[tokens[-1]]=difference['expected']
    if exact_diff(expected,actual)!=differences:
        raise ValueError('Reconstructed archived training-loss differences do not replay')
    return expected


def absent_only(losses):
    result={}
    for group,value in losses.items():
        absolute=value['absolute_NLL']['absent']
        if set(absolute)!={'aggregate','levels_or_token_row_mean','denominator_positions_or_tokens'} or len(absolute['levels_or_token_row_mean'])!=9:
            raise ValueError('Complete all-nine-level absolute absent fields required')
        result[group]={'rows':value['rows'],'absolute_NLL':{'absent':copy.deepcopy(absolute)}}
    if len(result)!=33 or result['pooled']['rows']!=32 or any(value['rows']!=1 for key,value in result.items() if key!='pooled'):
        raise ValueError('Original32 distinct recording groups plus pooled required')
    return result


def summarize_absent(models, row_nll_cpu, counts_cpu, groups):
    """Unchanged original losses() CPU grouping, reductions and position counts."""
    if tuple(row_nll_cpu.shape)!=(32,9) or len(groups)!=32 or len(set(groups))!=32:
        raise ValueError('Complete original32 rows/33 groups required')
    summary={}
    for group in ['pooled',*sorted(set(groups))]:
        ix=list(range(32)) if group=='pooled' else [i for i,g in enumerate(groups) if g==group]
        summary[group]={'rows':len(ix),'absolute_NLL':{'absent':{
            'aggregate':float(models.aggregate_nll(row_nll_cpu[ix],counts_cpu[ix])),
            'levels_or_token_row_mean':row_nll_cpu[ix].mean(0).tolist(),
            'denominator_positions_or_tokens':int(counts_cpu[ix].sum())}}}
    return summary


def named_parameters(models):
    return {f'{module}.{name}':value for module in ['encoder','bridge','decoder','vq']
            for name,value in getattr(models,module).named_parameters()}


def constructor_flags(models):
    return {name:bool(value.requires_grad) for name,value in named_parameters(models).items()}


def set_flags(models, original, frozen):
    parameters=named_parameters(models)
    if set(parameters)!=set(original):raise ValueError('Original parameter flag inventory changed')
    for name,value in parameters.items():value.requires_grad_(False if frozen else original[name])
    if any(value.requires_grad for name,value in parameters.items() if name.startswith('vq.')):
        raise ValueError('Released VQ must remain frozen in every condition')


def tensor_witness(tensor):
    value=tensor.detach().cpu().contiguous()
    return {'sha256':hashlib.sha256(value.numpy().tobytes()).hexdigest(),
            'shape':list(value.shape),'dtype':str(value.dtype),'device':str(tensor.device),'stride':list(tensor.stride()),
            'is_inference':bool(tensor.is_inference()),'requires_grad':bool(tensor.requires_grad)}


def tensor_difference(reference, actual):
    import torch
    a,b=reference.detach().cpu(),actual.detach().cpu()
    if a.shape!=b.shape or a.dtype!=b.dtype:return {'equal':False,'shape_or_dtype_changed':True}
    changed=(a!=b).flatten();count=int(changed.sum())
    if not count:return {'equal':True,'different_values':0,'max_abs_difference':0.0}
    flat=int(torch.nonzero(changed,as_tuple=False)[0]);left,right=a.flatten()[flat],b.flatten()[flat]
    return {'equal':False,'different_values':count,
            'max_abs_difference':float((a.double()-b.double()).abs().max()),
            'first_flat_index':flat,'first_reference':left.item(),'first_actual':right.item()}


def check_case_inventory(cases):
    if list(cases)!=list(CASES):raise ValueError('All four predeclared context/flag combinations required')
    return True


def readiness(cases,repeat,immutable):
    """Only the prospectively chosen original profile can open later review."""
    check_case_inventory(cases)
    original=cases['original_no_grad_original_flags']
    names={'logits','position_CE','GPU_per_row9_NLL','CPU_per_row9_NLL'}
    if len(repeat['batches'])!=4 or any(set(batch['differences_from_original'])!=names for batch in repeat['batches']):
        raise ValueError('Four complete original-profile repeat tensor comparisons required')
    repeat_tensors=all(value['equal'] for batch in repeat['batches']
                       for value in batch['differences_from_original'].values())
    repeat_summary=not exact_diff(original['absolute_absent'],repeat['absolute_absent'])
    return {'original_profile_archived_absent_exact':bool(original['archive_exact']),
            'original_profile_native_plumbing_exact':bool(original['all_fixed_plumbing_native_logits_exact']),
            'original_profile_repeated_absolute_exact':repeat_summary,
            'original_profile_repeated_all_tensor_values_exact':repeat_tensors,
            'original_profile_repeat_native_plumbing_exact':bool(repeat['all_fixed_plumbing_native_logits_exact']),
            'model_VQ_and_gradients_unchanged':bool(immutable)}
