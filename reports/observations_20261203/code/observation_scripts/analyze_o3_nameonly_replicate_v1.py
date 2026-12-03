import hashlib,json,os,socket
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];out=Path(os.environ['REALPROVER_RUN_DIR']);source=out;full=ROOT/'runs/20261202-220940-518474_o3_replicate_controls_score_v1'
assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
def read(p):return [json.loads(l) for l in p.read_text().splitlines()]
models=['P0','P1','P2','P3','P4','P5','P6'];gain={};results={};hashes={}
ids=[r['group_id'] for r in read(out/'o3_nameonly_replicate.jsonl')];assert len(ids)==len(set(ids))==104
for model in models:
 fp=full/model/'scores.jsonl';npth=out/model/'scores.jsonl'
 a={r['group_id']:r for r in read(fp) if r['variant']=='Rplus'};b={r['group_id']:r for r in read(npth) if r['variant']=='Rnameonly'};assert set(a)==set(b)==set(ids)
 for k in ids:assert a[k]['target_hash']==b[k]['target_hash'] and a[k]['target_tokens']==b[k]['target_tokens']
 gain[model]=np.array([a[k]['seq_logprob']-b[k]['seq_logprob'] for k in ids]);results[model]=dict(full_nll=np.mean([a[k]['nll'] for k in ids]).item(),nameonly_nll=np.mean([b[k]['nll'] for k in ids]).item(),gain=gain[model].mean().item())
 for p in [fp,npth]:hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
rng=np.random.default_rng(1703);indices=rng.integers(0,104,size=(10000,104))
for model in models:
 d=gain[model]-gain['P0'];results[model].update(delta_vs_p0=d.mean().item(),ci95=np.quantile(d[indices].mean(1),[.025,.975]).tolist())
report=dict(status='NAMEONLY_ALL_MODELS_REPLICATE_ANALYSIS_COMPLETE',groups=85,results=results,source_hashes=hashes,limits=['Prespecified secondary replicate sensitivity; not primary test','Length reduction confounds pure information attribution','Reference teacher-forced likelihood, not Lean proof accuracy','Other checkpoints exploratory; primary P4 versus P0'])
(out/'nameonly_results.json').write_text(json.dumps(report,indent=2));lines=['# O3 name-only replicate secondary results','', '|Model|Full NLL|Name-only NLL|Gain|Gain delta vs P0 (95% CI)|','|---|---:|---:|---:|---|']
for m,v in results.items():lines.append(f"|{m}|{v['full_nll']:.4f}|{v['nameonly_nll']:.4f}|{v['gain']:.4f}|{v['delta_vs_p0']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]|")
lines+=['','Secondary replicate sensitivity. Information removal also shortens input; these results do not isolate a pure causal type-information effect or measure proof success.']
(out/'nameonly_report.md').write_text('\n'.join(lines)+'\n');(ROOT/'runs/latest-o3-nameonly-replicate.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2));print(json.dumps(report),flush=True)
