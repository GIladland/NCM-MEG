"""Same registered scientific pair with exact identical-condition evaluation."""
import argparse
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]


def build_source():
    from run_clean_sentence_night import build_source as original
    s=original()
    def replace(old,new):
        nonlocal s
        if s.count(old)!=1:raise ValueError('Repair integration drift: '+old[:60])
        s=s.replace(old,new)
    replace('from clean_sentence_night import validate_decoder,registration,assert_original_pool',
        'from clean_sentence_repair import validate_decoder,registration,repair_sha\n    from clean_sentence_night import assert_original_pool\n    from brainncm.condition_identity import training_mean_prefix')
    replace("output=ROOT/'artifacts/clean_sentence_night_v1'","output=ROOT/'artifacts/clean_sentence_night_v2'")
    replace('            mean_prefix,mean_mask=bridge(mean.to(device).expand_as(values))',
        '''            mean_prefix,mean_mask,same_condition=training_mean_prefix(bridge,values,mean,prefix,mask,force_null=force_null)
            if len(prediction)==32 and same_condition:
                old_prefix,old_mask=bridge(mean.to(device).expand_as(values))
                diagnostic={'same_input':True,'original_prefix_equal':torch.equal(prefix,old_prefix),
                    'original_max_prefix_error':float((prefix-old_prefix).abs().max()),
                    'mask_equal':torch.equal(mask,old_mask),'identity_reuse':mean_prefix is prefix}
                print(json.dumps({'training_only_condition_identity':diagnostic}),flush=True)
                if not torch.equal(prefix,mean_prefix) or not torch.equal(mask,mean_mask):raise ValueError('Identical condition changed prefix')''')
    replace('    from report_clean_sentence_night import report','    from clean_sentence_repair import report')
    replace("'metrics':row,'manifest_sha256':sha(path),'parent_checkpoint_sha256':seal['checkpoint_sha256'],",
        "'metrics':row,'manifest_sha256':sha(path),'parent_checkpoint_sha256':seal['checkpoint_sha256'],\n            'execution_amendment_sha256':repair_sha(),")
    compile(s,'registered_clean_sentence_repair','exec');return s


def main():
    p=argparse.ArgumentParser();p.add_argument('--previous-attempt',type=int);p.add_argument('--build-only',action='store_true')
    p.add_argument('--watch',action='store_true');p.add_argument('--window',type=int);a=p.parse_args()
    from clean_sentence_repair import OUT,validate_decoder,registration
    from submit_joint_lexical import save
    from supervise_registered_overnight import job_states
    if a.build_only:build_source();print('VALID repaired runtime');return
    if a.watch:
        s=(ROOT/'scripts/watch_clean_sentence_night.py').read_text().replace('from clean_sentence_night import OUT,registration','from clean_sentence_repair import OUT,registration').replace('artifacts/clean_sentence_night_v1','artifacts/clean_sentence_night_v2')
        ns={'__name__':'repaired_sentence_observer','__file__':str(__file__)}
        exec(compile(s,'repaired_sentence_observer','exec'),ns)
        sys.argv=[str(__file__),'--window',str(a.window)];ns['main']();return
    if a.previous_attempt:
        state=job_states([a.previous_attempt]).get(a.previous_attempt,{}).get('state')
        if state not in {'TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'}:
            print(json.dumps({'status':'RETRY_SKIPPED','previous_state':state}));return
    import shutil
    if shutil.disk_usage(ROOT).free<5*1024**3:raise ValueError('Insufficient output headroom')
    r=registration();checks=json.loads((OUT/'cpu_checks.json').read_text())
    from validate_clean_direct import sha
    if checks['status']!='PASSED' or checks['registration_sha256']!=sha(OUT/'registration.json'):raise ValueError('Missing repair checks')
    proofs=[validate_decoder(ROOT/f'experiment-manifests/NCM-{n}.json')[1] for n in [227,228]]
    save(OUT/'workers'/os.environ['SLURM_JOB_ID']/'no_meg_leak_audit.json',proofs)
    ns={'__name__':'registered_repaired_sentence_runtime','__file__':str(__file__)}
    exec(compile(build_source(),'registered_clean_sentence_repair','exec'),ns)
    sys.argv=[str(__file__),'--pair','direct'];ns['main']()


if __name__=='__main__':main()
