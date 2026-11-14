import ast
import copy
import json
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from run_clean_loss_guarded import build_source
from evaluate_clean_coarse import assert_native
from clean_contender_support import audit_recording_boundaries


def test_distinct_path_audit_retains_full_window_group_and_alias_exclusion(tmp_path):
    train=tmp_path/'train.h5';dev=tmp_path/'dev.h5';alias=tmp_path/'alias.h5'
    train.touch();dev.touch();alias.symlink_to(train)
    rows=[{'h5':str(train)},{'h5':str(train)},{'h5':str(dev)},{'h5':str(alias)}]
    proof=audit_recording_boundaries(rows,['a','a','b','c'],[0,1],[2])
    assert proof=={'distinct_training_raw_paths':1,'distinct_development_raw_paths':1}
    with pytest.raises(ValueError,match='alias/window'):audit_recording_boundaries(rows,['a','a','b','c'],[0,1],[2,3])
    with pytest.raises(ValueError,match='group'):audit_recording_boundaries(rows,['a','b','b','c'],[0,1],[2])


def test_guarded_source_keeps_clean_objective_and_fixed_endpoint():
    from run_joint_lexical import build_source as original
    before=original();after=build_source()
    marker='        final=json.loads((a.output_dir/f"eval_{total_updates:06d}.json").read_text())'
    insertion='        if not (a.output_dir/f"eval_{total_updates:06d}.json").exists():\n            evaluate_fitted(f"eval_{total_updates:06d}.json")\n'
    assert after==before.replace(marker,insertion+marker)
    assert 'ncm034_epoch20' not in after
    assert 'training_step(conformer=conformer' in after
    compile(after,'loss-runtime','exec')


def test_native_gate_checks_all_routes_references_and_order():
    native={'targets':['a','b'],'outputs':{'matched':['x','y'],'absent':['z','z']}}
    assert_native(copy.deepcopy(native),native)
    for changed in [dict(native,targets=['b','a']),dict(native,outputs={'matched':['x','y'],'absent':['q','z']})]:
        with pytest.raises(ValueError):assert_native(changed,native)


def test_candidate_generation_does_not_accept_references_or_target_codes():
    tree=ast.parse((ROOT/'scripts/evaluate_clean_coarse.py').read_text())
    pool=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=='pool')
    assert [a.arg for a in pool.args.args]==['prediction','mean_logits','force_null']
    names={x.id for x in ast.walk(pool) if isinstance(x,ast.Name)}
    assert not names & {'targets','train_codes','held_codes','target_ada','embeddings','references'}
    source=ast.unparse(pool)
    assert 'generated_labels' in source and 'codes' in source
    assert 'head.strict_head(prefix)' in source
    main=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='main')
    source=ast.unparse(main)
    assert source.index("save(output / 'TRAIN_ONLY_REPLAY_PASSED.json'")<source.index('held = MEGOnlyRows')
    native_checks=[n.lineno for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
        and n.func.id=='assert_native' and isinstance(n.args[0],ast.Name) and n.args[0].id=='native']
    development_pools=[n.lineno for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
        and n.func.id=='routes' and isinstance(n.args[0],ast.Name) and n.args[0].id=='prediction']
    assert min(native_checks)<min(development_pools)


def test_registered_portfolio_budgets_and_parent_identity_if_present():
    path=ROOT/'campaign-status/clean_contenders_20261107/registration.json'
    if not path.exists():pytest.skip('Registration occurs on ARC after data provenance checks')
    r=json.loads(path.read_text())
    assert r['scientific_gate_waivers']==0 and r['max_gpu_lanes']==4
    assert r['loss_recovery']['NCM-191']['extra_attempts']==1
    assert r['loss_recovery']['all_full_arms']['updates']==60000
    for n,parent in [(206,204),(207,192),(208,192)]:
        m=json.loads((ROOT/f'experiment-manifests/NCM-{n}.json').read_text())
        assert m['parent_snapshot']['experiment_id']==f'NCM-{parent}'
        assert m['parent_snapshot']['update']==60000 and m['optimizer_updates']==0
        assert m['trainable_parameters']==[] and m['final_test_opened'] is False
