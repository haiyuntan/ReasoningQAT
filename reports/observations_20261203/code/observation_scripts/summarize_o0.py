"""Paired O0 statistics on compute nodes, with standalone figures."""
import argparse,collections,csv,json,os,socket
from pathlib import Path
import numpy as np
OBS=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--phase',required=True);a=ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    out=a.run/'summary';out.mkdir(exist_ok=True)
    protocol=json.loads((a.run/'protocol.json').read_text())
    data={}
    failures={}
    for name in protocol['models']:
        p=a.run/name/'reference.jsonl';s=json.loads((a.run/name/'status.json').read_text())
        accepted={a.phase.upper()+'_COMPLETE'}
        if a.phase=='dev':accepted.add('DEV_COMPLETE_NOT_CONFIRM')
        if s['status'] not in accepted:failures[name]=s;continue
        data[name]={r['sample_id']:r for r in map(json.loads,p.read_text().splitlines())}
    assert 'P0' in data and 'P4' in data,'Primary comparison incomplete'
    base=data['P0'];metrics={};strata=[]
    def paired(rows,ref,seed=1703):
        assert set(rows)==set(ref)
        grouped=collections.defaultdict(list);deltas=[]
        for k,r in rows.items():
            b=ref[k]
            for f in ['group_id','prompt_hash','target_hash','token_ids','target_mask','target_tokens']:assert r[f]==b[f],(k,f)
            assert np.isfinite(r['token_logprobs']).all()
            d=r['nll']-b['nll'];deltas.append(d);grouped[r['group_id']].append(d)
        sums=np.array([sum(v) for v in grouped.values()]);ns=np.array([len(v) for v in grouped.values()]);rng=np.random.default_rng(seed);boot=[]
        for _ in range(40):
            idx=rng.integers(0,len(sums),size=(250,len(sums)));boot.extend((sums[idx].sum(1)/ns[idx].sum(1)).tolist())
        mean=float(np.mean(deltas));boot=np.array(boot)
        p=float((1+np.count_nonzero(np.abs(boot-mean)>=abs(mean)))/(len(boot)+1))
        return dict(samples=len(rows),groups=len(grouped),delta_mean=mean,delta_median=float(np.median(deltas)),delta_p90=float(np.quantile(deltas,.9)),delta_p95=float(np.quantile(deltas,.95)),ci95=np.quantile(boot,[.025,.975]).tolist(),p_centered_bootstrap=p)
    for name,rows in data.items():
        m=paired(rows,base);m['macro_nll']=float(np.mean([r['nll'] for r in rows.values()]));m['token_micro_nll']=-sum(r['seq_logprob'] for r in rows.values())/sum(r['target_tokens'] for r in rows.values());metrics[name]=m
        for kind in ['family','prompt_format','target_length','P0_difficulty','input_length']:
            bins=collections.defaultdict(list)
            for k,r in rows.items():
                label=r[kind] if kind in {'family','prompt_format'} else str(int(np.digitize(r['target_tokens'] if kind=='target_length' else base[k]['nll'] if kind=='P0_difficulty' else r['input_tokens'],protocol['strata']['target_token_edges' if kind=='target_length' else 'P0_NLL_quartiles' if kind=='P0_difficulty' else 'input_token_quartiles'])))
                bins[label].append(r['nll']-base[k]['nll'])
            for label,vs in bins.items():strata.append(dict(model=name,stratum=kind,label=label,samples=len(vs),delta_mean=float(np.mean(vs))))
    secondary={n+'-P3':paired(data[n],data['P3']) for n in ['P4','P6'] if n in data and 'P3' in data}
    primary=dict(metrics['P4']);primary['p_conservative_planned_family5']=min(1.,primary['p_centered_bootstrap']*5)
    result=dict(phase=a.phase,primary=primary,models=metrics,secondary=secondary,failures=failures,limitations=protocol['limits'],status='O0_'+a.phase.upper()+'_SUMMARY_ONLY',other_hypotheses=protocol['other_hypotheses'])
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    for filename,records in [('models.csv',[dict(model=k,**v) for k,v in metrics.items()]),('strata.csv',strata)]:
        with (out/filename).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(metrics);means=[metrics[n]['delta_mean'] for n in names];lower=[metrics[n]['delta_mean']-metrics[n]['ci95'][0] for n in names];upper=[metrics[n]['ci95'][1]-metrics[n]['delta_mean'] for n in names]
    fig,ax=plt.subplots(figsize=(8,4));ax.errorbar(names,means,yerr=[lower,upper],fmt='o',capsize=4);ax.axhline(0,color='gray',lw=1);ax.set(ylabel='Reference NLL delta vs P0 (nats/token)',title='O0 '+a.phase+'; clustered 95% bootstrap CI');fig.tight_layout();fig.savefig(out/'nll_delta.png',dpi=180);plt.close(fig)
    qnames=[n for n in ['P3','P4','P5','P6'] if n in metrics]
    fig,ax=plt.subplots(figsize=(6,3));ax.errorbar(qnames,[metrics[n]['delta_mean'] for n in qnames],yerr=[[metrics[n]['delta_mean']-metrics[n]['ci95'][0] for n in qnames],[metrics[n]['ci95'][1]-metrics[n]['delta_mean'] for n in qnames]],fmt='o',capsize=4);ax.axhline(0,color='gray',lw=1);ax.set(ylabel='Reference NLL delta vs P0',title='QAT checkpoints only; '+a.phase);fig.tight_layout();fig.savefig(out/'qat_delta.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3));axes[0].hist([r['input_tokens'] for r in base.values()],bins=30);axes[0].set(xlabel='Input tokens',ylabel='Samples');axes[1].hist([r['target_tokens'] for r in base.values()],bins=30);axes[1].set(xlabel='Target tokens');fig.tight_layout();fig.savefig(out/'natural_lengths.png',dpi=180);plt.close(fig)
    families=[x for x in strata if x['model']=='P4' and x['stratum']=='family'];fig,ax=plt.subplots(figsize=(8,4));ax.bar([r['label'] for r in families],[r['delta_mean'] for r in families]);ax.tick_params(axis='x',rotation=30);ax.set(ylabel='P4-P0 reference NLL delta',title='Descriptive family strata (no mechanism claim)');fig.tight_layout();fig.savefig(out/'family_delta.png',dpi=180);plt.close(fig)
    md=['# O0 '+a.phase+' observation report','', 'Primary: P4-P0 paired macro reference NLL delta = '+str(primary['delta_mean'])+', 95% group-bootstrap CI '+str(primary['ci95'])+'.','', 'This measures teacher-forced reference prediction, not theorem correctness or semantic-binding ability.','', '| Model | Samples | Macro NLL | Delta vs P0 | 95% CI |','|---|---:|---:|---:|---|']
    for n,r in metrics.items():md.append(f"| {n} | {r['samples']} | {r['macro_nll']:.6f} | {r['delta_mean']:.6f} | {r['ci95']} |")
    md.extend(['','## Limits','']+['- '+s for s in protocol['limits']]+['','O1/O2 require independently reviewed natural counterfactuals; O3 requires entry/control QA; O4 requires AST QA. These are untested, not negative findings. Span-category attribution is pending parser QA; no span NA is treated as zero.'])
    (out/'observation_report.md').write_text('\n'.join(md)+'\n')
    print(json.dumps(result['primary']),flush=True)
if __name__=='__main__':main()
