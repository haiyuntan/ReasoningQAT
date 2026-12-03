import hashlib,json,os,socket
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];out=Path(os.environ['REALPROVER_RUN_DIR']);source=ROOT/'runs/20261202-184114-502210_o3_nameonly_dev_p0_v1';full=ROOT/'runs/20261201-212547-117323_o3_controls_score_v1'
assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
def read(p):return [json.loads(l) for l in p.read_text().splitlines()]
models=['P0','P1','P2','P3','P4','P5','P6'];gain={};results={};hashes={}
ids=[r['group_id'] for r in read(out/'o3_nameonly_dev.jsonl')];assert len(ids)==len(set(ids))==85
for model in models:
 fp=full/model/'scores.jsonl';npth=source/'P0/scores.jsonl' if model=='P0' else out/model/'scores.jsonl'
 a={r['group_id']:r for r in read(fp) if r['variant']=='Rplus'};b={r['group_id']:r for r in read(npth) if r['variant']=='Rnameonly'};assert set(a)==set(b)==set(ids)
 for k in ids:assert a[k]['target_hash']==b[k]['target_hash'] and a[k]['target_tokens']==b[k]['target_tokens']
 gain[model]=np.array([a[k]['seq_logprob']-b[k]['seq_logprob'] for k in ids]);results[model]=dict(full_nll=np.mean([a[k]['nll'] for k in ids]).item(),nameonly_nll=np.mean([b[k]['nll'] for k in ids]).item(),gain=gain[model].mean().item())
 for p in [fp,npth]:hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 # Check full evidence reuse against fresh P0 full scores with identical prompts and targets.
 if model=='P0':
  fresh={r['group_id']:r for r in read(source/'P0/scores.jsonl') if r['variant']=='Rplus'}
  for k in ids:assert a[k]['prompt_hash']==fresh[k]['prompt_hash'] and a[k]['target_hash']==fresh[k]['target_hash'] and abs(a[k]['seq_logprob']-fresh[k]['seq_logprob'])<1e-3
rng=np.random.default_rng(1703);indices=rng.integers(0,85,size=(10000,85))
for model in models:
 d=gain[model]-gain['P0'];results[model].update(delta_vs_p0=d.mean().item(),ci95=np.quantile(d[indices].mean(1),[.025,.975]).tolist())
report=dict(status='NAMEONLY_ALL_MODELS_DEV_ANALYSIS_COMPLETE',groups=85,results=results,source_hashes=hashes,limits=['Exploratory dev; not confirmation','Length reduction confounds pure information attribution','Reference teacher-forced likelihood, not Lean proof accuracy','Other checkpoints exploratory; primary P4 versus P0'])
(out/'nameonly_results.json').write_text(json.dumps(report,indent=2));lines=['# O3 name-only exploratory development results','', '|Model|Full NLL|Name-only NLL|Gain|Gain delta vs P0 (95% CI)|','|---|---:|---:|---:|---|']
for m,v in results.items():lines.append(f"|{m}|{v['full_nll']:.4f}|{v['nameonly_nll']:.4f}|{v['gain']:.4f}|{v['delta_vs_p0']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]|")
lines+=['','Exploratory dev only. Information removal also shortens input; these results do not isolate a pure causal type-information effect or measure proof success.']
(out/'nameonly_report.md').write_text('\n'.join(lines)+'\n');(ROOT/'runs/latest-o3-nameonly-models.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2));print(json.dumps(report),flush=True)
