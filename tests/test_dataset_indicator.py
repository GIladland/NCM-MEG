import copy
import torch
import pytest
from brainncm.soft_prefix import ADASoftPrefix
from brainncm.dataset_indicator import DatasetIndicatorPrefix, append_domain, fixed_domain_routes

def model():
    return DatasetIndicatorPrefix(ADASoftPrefix(hidden_dim=8))

def test_initial_bias_is_exact_baseline_without_rng_consumption():
    base=ADASoftPrefix(hidden_dim=8)
    state=torch.get_rng_state().clone()
    tagged=DatasetIndicatorPrefix(base)
    assert torch.equal(state,torch.get_rng_state())
    ada=torch.randn(2,1536)
    expected,mask=base(ada)
    actual,actual_mask=tagged(append_domain(ada,torch.tensor([0,1])))
    assert torch.equal(expected,actual) and torch.equal(mask,actual_mask)

def test_indicator_survives_null_and_drop_and_padding_remains_zero():
    tagged=model()
    with torch.no_grad():tagged.dataset_bias[1].fill_(.25)
    ada=torch.randn(2,1536)
    condition=append_domain(ada,torch.tensor([0,1]))
    null,mask=tagged(condition,force_null=True)
    dropped,_=tagged(condition,dropout_mask=torch.ones(2,dtype=torch.bool))
    assert torch.equal(null,dropped)
    assert torch.allclose(null[1,:16]-null[0,:16],torch.full((16,384),.25),atol=1e-7)
    assert torch.count_nonzero(null[:,16:])==0
    assert mask[:,:16].sum()==0 and mask[:,16:].all()

def test_null_does_not_depend_on_meg_and_indicator_receives_gradients():
    tagged=model()
    ids=torch.tensor([0,1])
    a=append_domain(torch.randn(2,1536),ids)
    b=append_domain(torch.randn(2,1536),ids)
    assert torch.equal(tagged(a,force_null=True)[0],tagged(b,force_null=True)[0])
    tagged(a)[0].sum().backward()
    assert tagged.dataset_bias.grad is not None
    assert (tagged.dataset_bias.grad.abs().sum((1,2))>0).all()

def test_controls_keep_target_domain_even_for_cross_domain_capacity_permutations():
    ada=torch.randn(4,1536);ids=torch.tensor([0,0,1,1]);perm=torch.tensor([3,2,1,0])
    routes=fixed_domain_routes(append_domain(ada,ids),append_domain(ada.mean(0,keepdim=True),torch.zeros(1)),perm,perm)
    for condition,_ in routes.values():assert torch.equal(condition[:,-1],ids.float())
    assert torch.equal(routes['shuffled'][0][:,:-1],ada[perm])

def test_checkpoint_replay_and_invalid_id():
    a=model();b=model();b.load_state_dict(copy.deepcopy(a.state_dict()))
    values=append_domain(torch.randn(2,1536),torch.tensor([0,1]))
    assert torch.equal(a(values)[0],b(values)[0])
    with pytest.raises(ValueError):append_domain(torch.randn(1,1536),torch.tensor([2]))
