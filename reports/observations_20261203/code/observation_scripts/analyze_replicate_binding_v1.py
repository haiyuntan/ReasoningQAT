"""Frozen paired confirm analysis; dev-fitted scales are never refitted here."""
import json,math,os,socket
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    source=ROOT/'runs/20261201-181659-283147_replicate_binding_score_v1'
    out=Path(os.environ['REALPROVER_RUN_DIR']);dev=json.loads((ROOT/'runs/20261128-172506-157510_expanded_binding_v2/binding_results.json').read_text())
    scales={r['model']:r['positive_scale_fit_same_dev'] for r in dev['models']}
    quartets=[json.loads(l) for l in (source/'binding_quartets.jsonl').read_text().splitlines()];ids=sorted(r['group_id'] for r in quartets);assert len(set(ids))==len(ids)==108
    warnings={r['group_id']:bool(r.get('data_quality_warnings')) for r in quartets}
    models={};basis=np.array([[1,s,n,s*n] for s,n in [(1,1),(1,-1),(-1,1),(-1,-1)]])
    for name in [f'P{i}' for i in range(7)]:
        status=json.loads((source/name/'status.json').read_text());assert status['groups']==len(ids)
        rows={}
        for line in (source/name/'scores.jsonl').open():
            r=json.loads(line);key=(r['group_id'],r['s'],r['n']);assert key not in rows;assert r['split']=='expanded_replicate';rows[key]=r['margin']
        assert len(rows)==4*len(ids)
        models[name]=np.array([[rows[(g,s,n)] for s,n in [(1,1),(1,-1),(-1,1),(-1,-1)]] for g in ids])
    s=np.array([1,1,-1,-1]);base=models['P0'];base_acc=(base*s>0).all(1);results=[]
    rng=np.random.default_rng(1703);idx=rng.integers(0,len(ids),(10000,len(ids)))
    for name,m in models.items():
        correct=m*s>0;acc=correct.all(1);delta=acc.astype(float)-base_acc.astype(float)
        lost=int((base_acc&~acc).sum());gained=int((~base_acc&acc).sum());disc=lost+gained;k=min(lost,gained)
        exact=min(1.,2*sum(math.comb(disc,j) for j in range(k+1))/2**disc) if disc else 1.
        scale=scales[name];parts=m@basis/4
        strata={}
        for flag in [False,True]:
            mask=np.array([warnings[g]==flag for g in ids]);n=int(mask.sum())
            strata['warning_present' if flag else 'warning_absent']=dict(groups=n,robust_accuracy=float(acc[mask].mean()) if n else None,delta_vs_P0=float(delta[mask].mean()) if n else None)
        results.append(dict(model=name,groups=len(ids),pair_accuracy=float(correct.mean()),robust_accuracy=float(acc.mean()),robust_correct=int(acc.sum()),delta_robust_vs_P0=float(delta.mean()),ci95=np.quantile(delta[idx].mean(1),[.025,.975]).tolist(),P0_correct_model_wrong=lost,P0_wrong_model_correct=gained,exact_discordant_p=exact,dev_frozen_scale=scale,raw_margin_mse=float(((m-base)**2).mean()),dev_scale_adjusted_margin_mse=float(((m-scale*base)**2).mean()),mean_B_S_N_I=parts.mean(0).tolist(),strata=strata))
    secondary=sorted([r for r in results if r['model'] not in ['P0','P4']],key=lambda r:r['exact_discordant_p']);running=0.
    for i,r in enumerate(secondary):running=max(running,min(1.,(len(secondary)-i)*r['exact_discordant_p']));r['secondary_Holm_p']=running
    payload=dict(status='REPLICATE_ANALYSIS_COMPLETE',source=str(source),primary='P4 minus P0 robust accuracy',bootstrap='10000 paired group resamples seed1703',models=results,limits=['108 selected AI-reviewed groups, below approximate planned power target','Same-source selected-probe association; no Lean or human certification','No matched capability controls: binding specificity not established','Scale uncertainty not included; no confirm refit','Warning flags retained as supplied by reviewers; absence is not quality certification'])
    (out/'replicate_results.json').write_text(json.dumps(payload,indent=2))
    lines=['# 自然 O1/O2 独立组复核观察','','| 模型 | 组数 | PairAcc | RobustAcc | 相对P0差值 | 95% CI |','|---|---:|---:|---:|---:|---|']
    for r in results:lines.append(f"| {r['model']} | {r['groups']} | {r['pair_accuracy']:.4f} | {r['robust_accuracy']:.4f} | {r['delta_robust_vs_P0']:.4f} | {r['ci95']} |")
    lines+=['','这些是单步候选探针指标，不是miniF2F证明成功率。']+['- '+x for x in payload['limits']]
    (out/'replicate_report.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'runs/latest-replicate-binding-analysis.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2))
    print(json.dumps(results[4]),flush=True)
if __name__=='__main__':main()
