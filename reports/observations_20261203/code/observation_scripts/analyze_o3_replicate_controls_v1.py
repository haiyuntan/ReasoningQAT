"""Frozen-plan paired O3 held-out evidence-response estimates."""
import json,math,os,socket
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    source=Path(os.environ['REALPROVER_RUN_DIR']);out=Path(os.environ['REALPROVER_RUN_DIR'])
    protocol=json.loads((source/'protocol.json').read_text());n=protocol['accepted_groups'];assert n>1
    variants=['Rplus','Rctrl','Rminus','Rperm'];models={};groups=None
    for name in [f'P{i}' for i in range(7)]:
        status=json.loads((source/name/'status.json').read_text());assert status['status']=='O3_REPLICATE_FOUR_CONDITION_COMPLETE'
        rows={}
        for line in (source/name/'scores.jsonl').open():
            r=json.loads(line);key=(r['group_id'],r['variant']);assert key not in rows;rows[key]=r
        ids=sorted({k[0] for k in rows});assert len(ids)==n and len(rows)==4*n
        if groups is None:groups=ids
        assert groups==ids
        models[name]={v:np.array([rows[(g,v)]['seq_logprob'] for g in ids]) for v in variants}
        models[name]['nll']={v:float(np.mean([rows[(g,v)]['nll'] for g in ids])) for v in variants}
    idx=np.random.default_rng(1703).integers(0,len(groups),(10000,len(groups)));results=[]
    g0=models['P0']['Rplus']-models['P0']['Rctrl']
    for name,m in models.items():
        gain=m['Rplus']-m['Rctrl'];delta=gain-g0;variance=float(delta.var(ddof=1))
        comparisons={}
        for variant in variants[1:]:
            change=(m['Rplus']-m[variant])-(models['P0']['Rplus']-models['P0'][variant])
            comparisons[variant]=dict(delta_vs_P0=float(change.mean()),ci95=np.quantile(change[idx].mean(1),[.025,.975]).tolist())
        results.append(dict(model=name,groups=len(groups),absolute_mean_seq_logprob={v:float(m[v].mean()) for v in variants},absolute_mean_nll=m['nll'],evidence_gain_mean=float(gain.mean()),P0_evidence_gain_mean=float(g0.mean()),evidence_gain_delta_vs_P0=float(delta.mean()),delta_ci95=np.quantile(delta[idx].mean(1),[.025,.975]).tolist(),paired_delta_variance=variance,approx_N_for_point2_nats_80pct=math.ceil((1.96+.8416)**2*variance/.2**2),comparisons=comparisons))
    payload=dict(status='O3_REPLICATE_ANALYSIS_COMPLETE',source=str(source),groups=len(groups),gain_definition='logp(reference|Rplus)-logp(reference|Rctrl), sequence nats',models=results,limits=['Held-out replicateation: primary P4 minus P0 evidence gain; other model/condition comparisons exploratory; no causal mechanism claim','Positive gain is not theorem accuracy; inspect both absolute conditions','Donor irrelevance is AI-audited judgment, no formal logical-independence certification','Fixed512 candidate budget, content-reviewed subset; precision limited, no power guarantee','Name-only control not included; name copying and type-information use not separated'])
    (out/'o3_results.json').write_text(json.dumps(payload,indent=2))
    lines=['# O3 四条件独立复核','','| 模型 | R+ NLL | Rctrl NLL | evidence gain | 相对P0 gain差 | 95% CI |','|---|---:|---:|---:|---:|---|']
    for r in results:lines.append(f"| {r['model']} | {r['absolute_mean_nll']['Rplus']:.4f} | {r['absolute_mean_nll']['Rctrl']:.4f} | {r['evidence_gain_mean']:.4f} | {r['evidence_gain_delta_vs_P0']:.4f} | {r['delta_ci95']} |")
    lines+=['','']+['- '+s for s in payload['limits']];(out/'o3_report.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'runs/latest-o3-replicate-controls-analysis.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2));print(json.dumps(results[4]),flush=True)
if __name__=='__main__':main()
