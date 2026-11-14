"""Reuse the hash-pinned clean evaluator with two explicit frozen interventions."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def build_source():
    s = (ROOT / 'scripts/evaluate_clean_coarse.py').read_text()
    def replace(old, new, count=1):
        nonlocal s
        if s.count(old) != count:
            raise ValueError('Clean evaluator integration changed: ' + old[:80])
        s = s.replace(old, new)
    replace('from clean_contender_support import validate_decoder,registration',
            'from clean_sentence_night import validate_decoder,registration,assert_original_pool')
    replace("ids=[206] if a.pair=='direct' else [207,208]", 'ids=[227,228]')
    replace("output=ROOT/f'artifacts/clean_coarse_{a.pair}_v1'", "output=ROOT/'artifacts/clean_sentence_night_v1'")
    replace("'candidate_pool_origin':'New generation in this clean lineage; no historical pool loaded.'",
            "'candidate_pool_origin':'New generation; original clean206 pools are replay checks only.'")
    replace('from brainncm.coarse_code_branching import BRANCHES,generate_coarse_branch,rank_pool',
            'from brainncm.coarse_code_branching import BRANCHES,generate_coarse_branch,rank_pool\n    from brainncm.coarse_followup import generate_coarse_guided,rank_conditional_codes')
    replace("            for i in range(len(values)):\n", """            mean_prefix,mean_mask=bridge(mean.to(device).expand_as(values))
            background=[]
            for codes,scores in zip(all_codes,logps):
                if torch.equal(prefix,mean_prefix) and torch.equal(mask,mean_mask):
                    background.append(scores)
                else:
                    generated=torch.tensor(codes,device=device,dtype=torch.long)
                    inputs,labels=inputs_from_codes(tk.vqvae,generated,net)
                    logits=forward_with_soft_prefix(net,inputs,mean_prefix,mean_mask)
                    nll=F.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction='none')
                    background.append((-nll.view(len(values),-1).mean(1)).cpu().tolist())
            identity=generate_coarse_guided(net,prefix,mask,null,null_mask,strength=0.)
            if identity.cpu().tolist()!=all_codes[2]:raise ValueError('Zero first-level CFG changed baselineCFG1')
            for strength in [.5,1.]:
                append(generate_coarse_guided(net,prefix,mask,null,null_mask,strength=strength),
                       {'coarse_guidance_strength':strength,'later_cfg':1.})
            for i in range(len(values)):
""")
    replace('zip(all_codes[4:],proposals[4:])', 'zip(all_codes[4:12],proposals[4:12])')
    replace('                records.append(ranked)', """                baseline=rank_pool([x[i] for x in texts[:12]],[x[i] for x in logps[:12]],[],[],proposals[:12])
                selector=rank_conditional_codes([x[i] for x in texts[:12]],
                    [x[i] for x in logps[:12]],[x[i] for x in background],[],[],proposals[:12])
                for candidate,code in zip(selector['candidates'],all_codes[:12]):candidate['generated_codes']=code[i]
                ranked.update(control_text=selector['control_text'],control_index=selector['control_index'],
                    contrastive_candidates=selector['candidates'],baseline_text=baseline['control_text'],
                    baseline_index=baseline['control_index'])
                records.append(ranked)""")
    replace("        if any(r['control_index']!=r['lexical_index'] for r in result['mean_prediction']):raise ValueError('Nonzero training-mean lexical evidence')",
            "        if any(c['code_evidence_delta']!=0. for r in result['mean_prediction'] for c in r['contrastive_candidates']):raise ValueError('Nonzero same-condition code evidence')")
    replace("    anchor=panel(route,'greedy'", "    assert_original_pool(route,maps)\n    save(output/'ORIGINAL12_REPLAY_PASSED.json',{'all400_all_routes':True,'conditional_tolerance':1e-4,'final_test_opened':False})\n    anchor=panel(route,'greedy'")
    # The original evaluator already records all controls, duration map, W&B and
    # full32-row replay before constructing the development loader.
    replace("    save(output/'COMPLETED.json'", "    from report_clean_sentence_night import report\n    report()\n    save(output/'COMPLETED.json'")
    compile(s, 'registered_clean_sentence_night', 'exec')
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--previous-attempt', type=int)
    p.add_argument('--build-only', action='store_true')
    a = p.parse_args()
    source = build_source()
    if a.build_only:
        print('VALID clean sentence source'); return
    from clean_sentence_night import OUT, validate_decoder
    from submit_joint_lexical import save
    from supervise_registered_overnight import job_states
    import os
    if a.previous_attempt:
        state = job_states([a.previous_attempt]).get(a.previous_attempt, {}).get('state')
        if state not in {'TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL'}:
            print(json.dumps({'status': 'RETRY_SKIPPED', 'previous_state': state})); return
    import shutil
    if shutil.disk_usage(ROOT).free < 5*1024**3:
        raise ValueError('Frozen-output storage floor violated')
    proofs = [validate_decoder(ROOT / f'experiment-manifests/NCM-{n}.json')[1] for n in [227,228]]
    save(OUT / 'workers' / os.environ['SLURM_JOB_ID'] / 'no_meg_leak_audit.json', proofs)
    namespace = {'__name__': 'registered_clean_sentence_runtime', '__file__': str(__file__)}
    exec(compile(source, 'registered_clean_sentence_night', 'exec'), namespace)
    sys.argv = [str(__file__), '--pair', 'direct']
    namespace['main']()


if __name__ == '__main__':
    main()
