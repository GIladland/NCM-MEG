"""Train-free source integration check on synthetic encoder inputs only."""
def check():
    import torch
    from brainmagick.brain_model import ConformerBrainModel
    from brainncm.masked_temporal_batchnorm import MaskedConformerBrainModel, MaskedTemporalBatchNorm
    rng=torch.get_rng_state().clone()
    try:
        args=dict(in_channels=306,out_channels=1536,n_subjects=1,dropout=.3,
            aggregation='attention',attention_heads=4,use_project_head=True,norm_type='batch',
            conformer_dim=192,conformer_layers=3,conformer_downsample=8,
            conformer_ff_mult=4,conformer_conv_kernel=31)
        torch.manual_seed(82);seed=torch.get_rng_state().clone()
        old=ConformerBrainModel(**args);after=torch.get_rng_state().clone()
        torch.set_rng_state(seed);new=MaskedConformerBrainModel(**args)
        if not torch.equal(after,torch.get_rng_state()):raise ValueError('initialization RNG changed')
        if any(not torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items()):raise ValueError('initialization changed')
        x=torch.randn(2,306,128);subjects=torch.zeros(2,dtype=torch.long)
        state=torch.get_rng_state().clone()
        a=old(x,subjects,segments_length=[128,128])
        torch.set_rng_state(state);b=new(x,subjects,segments_length=[128,128])
        if not torch.equal(a,b):raise ValueError('all-valid encoder outputs changed')
        if any(not torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items()):raise ValueError('all-valid state updates changed')
        old.eval();new.eval();x[0,:,64:]=0
        with torch.no_grad():
            a=old(x,subjects,segments_length=[64,128]);b=new(x,subjects,segments_length=[64,128])
        if not torch.equal(a,b) or not torch.isfinite(b).all():raise ValueError('eval/checkpoint identity changed')
        if any(m.valid_time is not None for m in new.modules() if isinstance(m,MaskedTemporalBatchNorm)):raise ValueError('mask context leaked')
        print('MASKED_BN_INTEGRATION_PASSED: exact initialization/RNG, all-valid training state/output, mixed-length eval checkpoint identity',flush=True)
    finally:torch.set_rng_state(rng)


if __name__=='__main__':check()
