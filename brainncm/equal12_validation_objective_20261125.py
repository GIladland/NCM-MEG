"""Fixed-batch development ADA contrastive and full no-aux objective."""
import math
import numpy as np
import torch
from train_dataset_indicator import contrastive

@torch.inference_mode()
def calculate(predictions, rows, held_loss, device):
    if len(rows)!=278 or len(predictions)!=278:raise ValueError('Expected complete 278-row development cohort')
    total=0.;count=0
    for start in range(0,278,8):
        end=min(start+8,278);source_indices=rows.indices[start:end]
        targets=torch.from_numpy(np.asarray(rows.ada[source_indices]).copy()).to(device)
        value=contrastive(predictions[start:end,:1536].to(device),targets,.07)
        if not torch.isfinite(value):raise FloatingPointError('Nonfinite validation contrastive')
        total+=float(value)*(end-start);count+=end-start
    if count!=278:raise ValueError('Incomplete validation contrastive')
    raw=total/count;code=float(held_loss['pooled']['absolute_NLL']['matched']['aggregate'])
    if not math.isfinite(code):raise ValueError('Nonfinite validation code loss')
    return {'code_CE_raw':code,'code_CE_weighted':code,'contrastive_raw':raw,'contrastive_weighted':2*raw,'total':code+2*raw,'rows':count,'batch_size':8,'temperature':.07,'mode':'eval','contrastive_reduction':'fixed ordered batches; row-count-weighted mean','code_reduction':'all 200 positions per row','auxiliary':'disabled'}
