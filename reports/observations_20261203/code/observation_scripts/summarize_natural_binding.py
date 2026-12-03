"""O1 dev B/S/N/I and O2 diagnostics, with explicit small-sample limits."""
import argparse,json,os,socket
from pathlib import Path
import numpy as np
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();out=a.run
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    models={};failures={}
    for n in [f'P{i}' for i in range(7)]:
        status=json.loads((out/n/'status.json').read_text())
        if status['status']!='NATURAL_BINDING_DEV_COMPLETE':failures[n]=status;continue
        grouped={}
        for r in map(json.loads,(out/n/'scores.jsonl').read_text().splitlines()):grouped.setdefault(r['group_id'],[]).append(r)
        values={}
        for gid,rs in grouped.items():
            assert len(rs)==4 and {(r['s'],r['n']) for r in rs}=={(1,1),(1,-1),(-1,1),(-1,-1)}
            s=np.array([r['s'] for r in rs]);display=np.array([r['n'] for r in rs]);d=np.array([r['margin'] for r in rs]);basis=np.column_stack([np.ones(4),s,display,s*display]);parts=basis.T@d/4
            assert np.allclose(basis@parts,d,atol=1e-9)
            b,semantic,order,interaction=parts;worst=float(np.min(s*d));formula=min(semantic+z*interaction-abs(b+z*order) for z in [-1,1]);assert abs(worst-formula)<1e-8
            values[gid]=dict(margins=d.tolist(),s=s.tolist(),n=display.tolist(),components=parts.tolist(),M=worst,pair_accuracy=float(np.mean(s*d>0)),robust_accuracy=float(worst>0),ties=int(np.count_nonzero(d==0)),reference_macro_nll=float(np.mean([r['scores']['plus' if r['s']==1 else 'minus']['nll'] for r in rs])))
        models[n]=values
    summary=[];controls=[]
    if 'P0' in models:
        base=models['P0'];keys=sorted(base)
        for n,vs in models.items():
            assert set(vs)==set(base)
            d0=np.array([base[k]['margins'] for k in keys]);dq=np.array([vs[k]['margins'] for k in keys]);c0=np.array([base[k]['components'] for k in keys]);cq=np.array([vs[k]['components'] for k in keys]);delta=cq-c0;err=dq-d0
            assert np.allclose((err**2).mean(1),(delta**2).sum(1),rtol=1e-8,atol=1e-8),'Parseval identity failed'
            scale=max(1e-6,float(np.sum(dq*d0)/np.sum(d0*d0))) if np.sum(d0*d0)>0 else None
            robust=np.array([vs[k]['robust_accuracy']-base[k]['robust_accuracy'] for k in keys]);rng=np.random.default_rng(1703);idx=rng.integers(0,len(keys),(10000,len(keys)))
            valid=[k for k in keys if base[k]['robust_accuracy']]
            summary.append(dict(model=n,groups=len(keys),B_S_N_I_mean=cq.mean(0).tolist(),delta_B_S_N_I_mean=delta.mean(0).tolist(),mean_abs_N_I=np.abs(cq[:,2:]).mean(0).tolist(),M_mean=float(np.mean([vs[k]['M'] for k in keys])),pair_accuracy=float(np.mean([vs[k]['pair_accuracy'] for k in keys])),robust_accuracy=float(np.mean([vs[k]['robust_accuracy'] for k in keys])),delta_robust=float(robust.mean()),delta_robust_ci95=np.quantile(robust[idx].mean(1),[.025,.975]).tolist(),P0_correct_retention=float(np.mean([vs[k]['robust_accuracy'] for k in valid])) if valid else None,P0_correct_groups=len(valid),ties=sum(vs[k]['ties'] for k in keys),positive_scale_fit_same_dev=scale,raw_mse=float(np.mean(err**2)),rescaled_mse=float(np.mean((dq-scale*d0)**2)) if scale else None,status='SMALL_DEV_AI_REVIEWED_ASSOCIATION_NOT_CONFIRM'))
            # All six mathematical directions; energy is identical per group.
            mu=err.mean(1);radius=np.sqrt(np.maximum(0,np.mean(err**2,axis=1)-mu**2));ss=np.array([base[k]['s'] for k in keys]);nn=np.array([base[k]['n'] for k in keys])
            for label,z in [('s',ss),('-s',-ss),('n',nn),('-n',-nn),('sn',ss*nn),('-sn',-ss*nn)]:
                fake_error=mu[:,None]+radius[:,None]*z
                assert np.allclose(np.mean(fake_error**2,axis=1),np.mean(err**2,axis=1),atol=1e-8)
                margins=d0+fake_error
                controls.append(dict(model=n,direction=label,status='MATHEMATICAL_CONTROL_NOT_MODEL_EVIDENCE',mse=float(np.mean(fake_error**2)),pair_accuracy=float(np.mean(ss*margins>0)),robust_accuracy=float(np.mean(np.min(ss*margins,axis=1)>0))))
    p0=next((r for r in summary if r['model']=='P0'),None)
    result=dict(status='NATURAL_O1_O2_DEV_DIAGNOSTIC_ONLY',probe_identifiability='PROBE_LOW_IDENTIFIABILITY' if p0 and p0['pair_accuracy']<.6 else 'P0_MEASURABLE_BUT_SMALL_DEV_ONLY' if p0 else 'NO_VALID_P0',models=summary,per_group=models,mathematical_controls=controls,failures=failures,limits=['Two independent AI reviewers replaced human review by explicit user authorization; no human or Lean certification','Small dev subset with strict transform/token gates; no new independent natural confirm','No matched capability-control probes: binding specificity is not identified','Positive scaling fitted and inspected on same dev only; no transfer/confirm claim','Walsh components are score decomposition, not internal attention circuits'])
    result['small_sample_warning']=bool(p0 and p0['groups']<30)
    result['CI_interpretation']='Empirical group-bootstrap intervals only; sparse dev groups cannot establish population precision, equivalence, or a confirmatory effect'
    result['source_quality_warnings']=[dict(sample_id=r['sample_id'],warnings=r['data_quality_warnings']) for r in map(json.loads,(out/'binding_quartets.jsonl').read_text().splitlines()) if r.get('data_quality_warnings')]
    (out/'binding_results.json').write_text(json.dumps(result,indent=2))
    lines=['# 自然 O1/O2 dev 观察（AI 双审替代人工的授权偏离）','', '| Model | Groups | PairAcc | RobustAcc | Mean B/S/N/I |','|---|---:|---:|---:|---|']
    for r in summary:lines.append(f"| {r['model']} | {r['groups']} | {r['pair_accuracy']:.4f} | {r['robust_accuracy']:.4f} | {r['B_S_N_I_mean']} |")
    lines.extend(['','## 限制','']+['- '+s for s in result['limits']]+['','数学六方向等能量对照单独标记MATHEMATICAL_CONTROL，不能作为真实量化方向的因果证据。'])
    (out/'binding_report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(models=len(summary),groups=summary[0]['groups'] if summary else 0,failures=failures)),flush=True)
if __name__=='__main__':main()
