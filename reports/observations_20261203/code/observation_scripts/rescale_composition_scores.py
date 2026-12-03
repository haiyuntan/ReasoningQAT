"""Post-hoc score-space confidence diagnostic; not natural O2 or new confirm."""
import json,os,socket
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    source=Path(json.loads((ROOT/'runs/latest-observation-followup.json').read_text())['run_directory'])
    out=ROOT/'runs'/('analysis_o4_confidence_'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=False)
    def load(name,phase):
        data={}
        for r in map(json.loads,(source/name/(phase+'.jsonl')).read_text().splitlines()):
            data[r['group_id']]=np.array([r['values'][s]['reference']['seq_logprob']-r['values'][s]['foil']['seq_logprob'] for s in ['balanced','comb']])
        return data
    base={s:load('P0',s) for s in ['dev','confirm','replicate']};results=[]
    for name in [f'P{i}' for i in range(7)]:
        dev=load(name,'dev');keys=sorted(dev);x=np.array([base['dev'][k] for k in keys]);y=np.array([dev[k] for k in keys]);scale=max(1e-6,float(np.sum(x*y)/np.sum(x*x)))
        for phase in ['dev','confirm','replicate']:
            rows=load(name,phase);keys=sorted(rows);x=np.array([base[phase][k] for k in keys]);y=np.array([rows[k] for k in keys]);raw=(y[:,1]-y[:,0])-(x[:,1]-x[:,0]);adjusted=(y[:,1]-y[:,0])-scale*(x[:,1]-x[:,0]);rng=np.random.default_rng(1703);idx=rng.integers(0,len(keys),(10000,len(keys)))
            results.append(dict(model=name,phase=phase,groups=len(keys),positive_scale_fit_dev=scale,P0_mean_margins=x.mean(0).tolist(),model_mean_margins=y.mean(0).tolist(),P0_pair_accuracy=(x>0).mean(0).tolist(),model_pair_accuracy=(y>0).mean(0).tolist(),raw_depth_DID=float(raw.mean()),raw_ci95=np.quantile(raw[idx].mean(1),[.025,.975]).tolist(),scale_adjusted_depth_DID=float(adjusted.mean()),adjusted_ci95=np.quantile(adjusted[idx].mean(1),[.025,.975]).tolist(),raw_margin_mse=float(np.mean((y-x)**2)),rescaled_margin_mse=float(np.mean((y-scale*x)**2)),status='EXPLORATORY_POSTHOC_SCORE_SPACE_CONTROL'))
    payload=dict(status='COMPLETE_POSTHOC_DIAGNOSTIC_NOT_NEW_CONFIRM',source_kind='synthetic-fixture',scale='positive no-intercept least squares on fixed dev margins, not model weight training',CI='group bootstrap conditional on fitted dev scale; fit uncertainty not included',interpretation='Positive raw depth DID alone does not mean stronger depth damage; inspect absolute margins, accuracy and scale-adjusted effects',limits=['Designed after observing raw synthetic depth DID; existing confirm/replicate are post-hoc diagnostics, not newly preregistered confirmation','Does not replace natural O1/O2 Walsh decomposition','Conjunction fixture display order and target structure remain possible shortcuts'],results=results)
    (out/'results.json').write_text(json.dumps(payload,indent=2))
    (ROOT/'runs/latest-o4-confidence-analysis.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2))
    for r in results:
        if r['model'] in {'P0','P4'} and r['phase']!='dev':print(json.dumps(r),flush=True)
if __name__=='__main__':main()
