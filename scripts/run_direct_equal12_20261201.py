"""Technical proof or exact own-stage training; never promote fitted stage weights."""
import datetime,gc,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import direct_equal12_campaign_20261201 as campaign
from register_code_corruption import read,sha,write_new,provenance_verify
from brainncm.equal12_resident_execution_20261129 import ResidentObjects,enough_time


def proof():
    campaign.verify_registration();provenance_verify(ROOT/'experiment-manifests/NCM-408.json')
    from brainncm.direct_equal12_source_20261201 import proof_main
    ns={'__name__':'__main__','__file__':str(ROOT/'scripts/proof_qwen8b_11k_20261130.py')}
    exec(compile(proof_main(ROOT),'<registered-DIRECT-equal12-actual-worker-proof>','exec'),ns)


def train():
    import train_direct_equal12_20261201 as trainer
    mp=ROOT/os.environ['PNT_MANIFEST'];m=trainer.verify(mp);jid=int(os.environ['SLURM_JOB_ID'])
    end=int(os.environ['PNT_FIRST_END']);attempt=int(os.environ['PNT_ATTEMPT'])
    if end not in m['segment_ends'] or attempt not in [1,2]:raise ValueError('Unregistered boundary or retry')
    if m['phase']=='full':
        # Bind the exact original unfitted pack and prove actual tensor/RNG
        # equivalence before the original cache warmup or optimizer runs.
        import pickle,random,numpy as np,torch
        from brainncm.load_ahead_20261130 import PackedSignals
        cache=ROOT/'artifacts/clean11k_training_input_pack_20261130';ready=read(cache/'READY.json')
        if ready['status']!='PASSED_EXACT_TRAINING_INPUT_PACK' or sha(cache/ready['file'])!=ready['file_sha256']:raise ValueError('Training pack bytes changed')
        parent=read(ROOT/'campaign-status/load_ahead_20261130/registration.json')
        if sha(Path(m['data_root'])/'train/signals.json')!=parent['training_signals_sha256'] or sha(Path(m['data_root'])/'train_indices.npy')!=parent['training_indices_sha256'] or ready['ordered_original_row_sha256']!=parent['expected_original_ordered_signal_sha256']:raise ValueError('Pack source/order/normalization changed')
        pack=np.load(cache/ready['file'],mmap_mode='r');original_rows=trainer.original.Rows
        def rng():return pickle.dumps((random.getstate(),np.random.get_state(),torch.get_rng_state().numpy().tobytes(),[v.cpu().numpy().tobytes() for v in torch.cuda.get_rng_state_all()]))
        def rows(folder,indices=None):
            data=original_rows(folder,indices)
            if Path(folder).name=='train':
                before=rng();cold=[data[i] for i in range(min(32,len(data)))];data.reader.cache.clear();data.reader.cache_bytes=0;data.reader=PackedSignals(data.reader,pack)
                for i,a in enumerate(cold):
                    if not all(torch.equal(x,y) if torch.is_tensor(x) else x==y for x,y in zip(a,data[i])):raise ValueError('Packed/cold tensor/label/length/order mismatch')
                if rng()!=before:raise ValueError('Pack consumed training RNG')
                campaign.save(Path(m['artifact_root'])/'pack_parity.json',{'manifest_sha256':sha(mp),'registration_sha256':sha(campaign.OUT/'registration.json'),'parity_rows':len(cold),'tensor_label_length_order_exact':True,'RNG_unchanged':True,'pack_sha256':ready['file_sha256']})
            return data
        trainer.original.Rows=rows
    objects=ResidentObjects(trainer.original.Rows,trainer.Models);trainer.original.Rows=objects.rows;trainer.Models=objects.model
    detail=campaign.run(['scontrol','-M','htc','show','job',str(jid),'-o']);stamp=next(v.split('=',1)[1] for v in detail.split() if v.startswith('EndTime='));deadline=datetime.datetime.fromisoformat(stamp).replace(tzinfo=datetime.timezone.utc).timestamp()
    out=campaign.OUT/'allocations';out.mkdir(exist_ok=True);path=out/f'{jid}.json'
    if path.exists():raise FileExistsError('Duplicate allocation writer')
    receipt={'job_id':jid,'manifest_sha256':sha(mp),'registration_sha256':sha(campaign.OUT/'registration.json'),'status':'STARTING','current_end':end,'attempt':attempt,'last_completed_end':None,'completed_boundaries':[]}
    while True:
        receipt.update(status='TRAINING_OR_LOADING',current_end=end);campaign.save(path,receipt)
        sys.argv=['registered-DIRECT-equal12','--manifest',str(mp),'--end-update',str(end)];trainer.main();gc.collect()
        marker=Path(m['artifact_root'])/('result.json' if m['phase']!='full' or end==m['updates'] else f'SEGMENT_{end:06d}.json');record=read(marker);actual=record['update']
        if record['manifest_sha256']!=sha(mp) or record['status'] not in ['PASSED','COMPLETED_FAILED_GATE','SEGMENT_COMPLETE','COMPLETED_FIXED38']:raise ValueError('Uncommitted scientific boundary')
        if m['phase']=='full' and actual!=end:raise ValueError('Full update changed')
        receipt['completed_boundaries'].append({'end':actual,'marker_sha256':sha(marker)})
        receipt.update(last_completed_end=actual,model_constructs=objects.model_constructs,dataset_constructs=objects.row_constructs)
        if m['phase']!='full' or actual==m['updates']:
            receipt.update(status='COMPLETED_STAGE',current_end=None);campaign.save(path,receipt);break
        nxt=m['segment_ends'][m['segment_ends'].index(end)+1];predicted=record['runtime_seconds']*(nxt-end)/max(1,record['updates_this_allocation'])
        if not enough_time(deadline-time.time(),predicted):receipt.update(status='COMPLETED_ALLOCATION_BOUNDARY',current_end=None);campaign.save(path,receipt);break
        end=nxt


if __name__=='__main__':{'proof':proof,'train':train}[os.environ['DIRECT_EQUAL12_ACTION']]()
