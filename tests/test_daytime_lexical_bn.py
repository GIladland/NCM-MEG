import copy
import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('day',ROOT/'scripts/daytime_lexical_bn.py')
day=importlib.util.module_from_spec(spec);spec.loader.exec_module(day)


def test_duration_extension_keeps_original_horizon_and_original_sources():
    s=day.training_source('NCM-160')
    assert 'min(step,60000)/60000' in s
    assert 'resume_valid(state,manifest_hash,m)' in s
    assert '3-content-word-extension80k' in s
    assert 'fixed_60k_endpoint' not in s
    assert 'balanced_presence_loss' in s


def test_masked_arm_changes_only_validator_and_encoder_factory():
    old=(ROOT/day.TRAIN_SOURCE).read_text();new=day.training_source('NCM-163')
    restored=new.replace('from daytime_lexical_bn import runtime_training_manifest as validate, resume_valid','from validate_content_word_auxiliary import validate')
    restored=restored.replace("from daytime_lexical_bn import get_encoder_class\n    ConformerBrainModel = get_encoder_class(os.environ['NCM_DAY_ID'])",'from brainmagick.brain_model import ConformerBrainModel')
    assert restored==old


def test_parent_resume_requires_full_state_exact60000_lineage():
    m={'experiment_id':'NCM-160','parent_manifest_sha256':'old'}
    keys=['conformer','bridge','ncm','content_head','optimizer','scheduler','python_rng','numpy_rng','torch_rng','cuda_rng','order','cursor','word_vocabulary','lexical_grad_seen']
    state={k:None for k in keys};state.update(manifest_sha256='old',update=60000)
    assert day.resume_valid(state,'new',m)
    wrong=copy.deepcopy(state);wrong['update']=59999
    assert not day.resume_valid(wrong,'new',m)
    wrong=copy.deepcopy(state);wrong.pop('optimizer')
    assert not day.resume_valid(wrong,'new',m)
    assert not day.resume_valid(state,'new',dict(m,experiment_id='NCM-163'))


def test_rankers_keep_candidate_generation_and_scores_unchanged():
    for family in ('extension','masked'):
        s=day.ranking_source(family)
        assert "routes,maps = route_pools" in s
        assert "for m,kind in zip(manifests,['control','lexical'])" in s
        assert 'scale0_original_code_identical' in s
        assert 'FAILED_TRAIN_ONLY_REPLAY' in s
