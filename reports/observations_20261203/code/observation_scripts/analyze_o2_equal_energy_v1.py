"""Post-hoc mathematical equal-energy controls; never a model or mechanism claim."""
import hashlib,json,os,socket
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    out=Path(os.environ['REALPROVER_RUN_DIR']);results=[];hashes={}
    order=[(1,1),(1,-1),(-1,1),(-1,-1)];s=np.array([1,1,-1,-1]);n=np.array([1,-1,1,-1])
    for split,dirname,count in [('confirm','20261130-191301-783266_confirm_binding_score_v1',231),('replicate','20261201-181659-283147_replicate_binding_score_v1',108)]:
        source=ROOT/'runs'/dirname;models={};ids=None
        for name in ['P0','P1','P2','P3','P4','P5','P6']:
            f=source/name/'scores.jsonl';hashes[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest();rows={}
            for line in f.read_text().splitlines():
                row=json.loads(line);key=(row['group_id'],row['s'],row['n']);assert key not in rows;rows[key]=row['margin']
            groups=sorted({key[0] for key in rows});assert len(groups)==count and len(rows)==4*count
            if ids is None:ids=groups
            assert groups==ids
            models[name]=np.array([[rows[(g,a,b)] for a,b in order] for g in groups],dtype=float)
        base=models['P0'];assert np.isfinite(base).all()
        for name,margins in models.items():
            error=margins-base;mu=error.mean(1);centered=error-mu[:,None];radius=np.sqrt((centered**2).mean(1));energy=(error**2).mean(1);directions=[]
            assert np.allclose(energy,mu**2+radius**2)
            for label,z in [('s',s),('-s',-s),('n',n),('-n',-n),('s*n',s*n),('-s*n',-s*n)]:
                artificial=mu[:,None]+radius[:,None]*z;assert np.allclose((artificial**2).mean(1),energy,rtol=1e-10,atol=1e-10)
                assert np.allclose(artificial.mean(1),mu)
                correct=(base+artificial)*s>0
                directions.append(dict(direction=label,pair_accuracy=float(correct.mean()),robust_accuracy=float(correct.all(1).mean()),mean_error_mse=float((artificial**2).mean())))
            actual=margins*s>0
            results.append(dict(split=split,model=name,groups=count,observed_pair_accuracy=float(actual.mean()),observed_robust_accuracy=float(actual.all(1).mean()),observed_mse=float(energy.mean()),directions=directions))
    payload=dict(status='O2_EQUAL_ENERGY_MATH_CONTROL_COMPLETE',design='Post-hoc SOP O2 score-space illustration using existing observed per-group mu and error energy; all six directions reported',formula='e=mu+r*z; z in {s,-s,n,-n,s*n,-s*n}; mean=mu and MSE=mu^2+r^2 exactly per group',source_hashes=hashes,results=results,limits=['Artificial margin perturbations are not checkpoints or new empirical model evidence','Confirm/replicate scores reused post-hoc, not a newly preregistered confirmation','Equal-energy direction effects are mathematical possibilities, not causal explanation of actual W2 errors','No training, inference, Lean or benchmark evaluation'])
    (out/'o2_equal_energy_results.json').write_text(json.dumps(payload,indent=2))
    lines=['# O2 等误差能量方向对照','','事后数学分析：逐组固定误差均值与MSE，报告所有六种方向；不作为模型机制证据。','','| split | model | actual robust | +s | -s | +n | -n | +sn | -sn |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in results:lines.append('| '+ ' | '.join([row['split'],row['model'],f"{row['observed_robust_accuracy']:.4f}"]+[f"{d['robust_accuracy']:.4f}" for d in row['directions']])+' |')
    (out/'o2_equal_energy_report.md').write_text('\n'.join(lines)+'\n');(out/'status.json').write_text(json.dumps(dict(status=payload['status']),indent=2))
    (ROOT/'runs/latest-o2-equal-energy-analysis.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2))
    print(json.dumps(dict(status=payload['status'],rows=len(results))),flush=True)
if __name__=='__main__':main()
