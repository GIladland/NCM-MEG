"""Fresh shared12/12 on original11k assets; lossless bounded raw-row cache."""
from .future_o768_equal_12_20261125 import Models as EqualModels
from .equal12_ctc_fast_20261128 import warm_rows
FAMILY='QWEN8B_EQUAL12_P05_40'
class Models(EqualModels):
    def __init__(self,family,seed,root,vocabulary,device):
        if family!=FAMILY:raise ValueError('Wrong11k12/12 family')
        super().__init__('O768_EQUAL12_CC05_NOAUX',seed,root,vocabulary,device)
        self.family=family

def prepare_training(models,train,manifest,out,identity):
    from train_principled import save
    if manifest['cache_signals'] is not True:raise ValueError('Lossless cache contract missing')
    if hasattr(train,'_qwen11k_equal12_cache_receipt'):
        receipt=train._qwen11k_equal12_cache_receipt
        if len(train.reader.cache)!=len(train.indices) or train.reader.limit!=manifest['cache_budget_bytes']:raise ValueError('Resident raw cache changed')
    else:
        receipt=warm_rows(train,budget_bytes=manifest['cache_budget_bytes'])
        train._qwen11k_equal12_cache_receipt=receipt
    save(out/'signal_cache.json',{'manifest_sha256':identity,**receipt,'predictions_cached':False})
    return receipt
