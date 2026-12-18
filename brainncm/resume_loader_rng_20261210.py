"""Preserve an uninterrupted epoch's CPU RNG when rebuilding its iterator."""
def loader_factory(original, partial_epoch):
    def loader(*args,**kwargs):
        # Training supplies its frozen remaining-row sampler; evaluation does not.
        # Inspect every invocation, including later resident segments. A remaining
        # sampler shorter than the unchanged dataset identifies a partial epoch.
        sampler=kwargs.get('sampler')
        dataset=args[0] if args else kwargs.get('dataset')
        partial=sampler is not None and len(sampler)<len(dataset)
        if partial:
            if kwargs.get('num_workers',0)!=0 or kwargs.get('generator') is not None:
                raise ValueError('Unregistered iterator execution mode')
            import torch
            kwargs['generator']=torch.Generator().manual_seed(0)
        return original(*args,**kwargs)
    return loader
