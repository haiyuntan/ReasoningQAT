import hashlib,json,os,shutil,socket,subprocess,threading,time
from pathlib import Path
from memory_telemetry import append
ROOT=Path(__file__).resolve().parents[1];out=Path(os.environ['REALPROVER_RUN_DIR'])
assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
state={'status':'NAMEONLY_PREPARING'}
def save():(out/'status.json').write_text(json.dumps(state,indent=2))
def telemetry():
 while True:
  try:append(out/'memory-telemetry.jsonl',[os.getpid()],state['status'])
  except OSError:pass
  time.sleep(15)
save();threading.Thread(target=telemetry,daemon=True).start();(out/'sources').mkdir()
for p in [Path(__file__),ROOT/'observation_p0_p6/scripts/prepare_observation_remaining_v2.py',ROOT/'observation_p0_p6/scripts/score_o3_nameonly_dev_v1.py']:
 shutil.copy2(p,out/'sources'/p.name)
try:
 subprocess.run([str(ROOT/'env/train/bin/python'),'-u',str(ROOT/'observation_p0_p6/scripts/prepare_observation_remaining_v2.py')],check=True,cwd=ROOT,timeout=600)
 state['status']='NAMEONLY_P0_SCORING';save()
 subprocess.run([str(ROOT/'env/train/bin/python'),'-u',str(ROOT/'observation_p0_p6/scripts/score_o3_nameonly_dev_v1.py'),'--run',str(out),'--model','P0'],check=True,cwd=ROOT,timeout=1200)
 rows=[json.loads(l) for l in (out/'P0/scores.jsonl').read_text().splitlines()];groups={}
 for r in rows:groups.setdefault(r['group_id'],{})[r['variant']]=r
 assert len(groups)==85 and all(set(x)=={'Rplus','Rnameonly'} for x in groups.values())
 gains=[x['Rplus']['seq_logprob']-x['Rnameonly']['seq_logprob'] for x in groups.values()]
 report=dict(status='NAMEONLY_P0_DEV_COMPLETE',groups=len(groups),mean_full_minus_nameonly_seq_logprob=sum(gains)/len(gains),mean_input_tokens={v:sum(x[v]['input_tokens'] for x in groups.values())/len(groups) for v in ['Rplus','Rnameonly']},mean_nll={v:sum(x[v]['nll'] for x in groups.values())/len(groups) for v in ['Rplus','Rnameonly']},limits=['Exploratory dev, not confirmation','Information removal also changes length; no pure type-information causal inference','P0 only; W2 extension requires frozen next plan'])
 (out/'nameonly_p0_summary.json').write_text(json.dumps(report,indent=2));state.update(status=report['status'],groups=len(groups));save();print(json.dumps(report),flush=True)
 (ROOT/'runs/latest-o3-nameonly-dev-p0.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2))
except BaseException as e:state.update(status='FAILED',error=repr(e));save();raise
