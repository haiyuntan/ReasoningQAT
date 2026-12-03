import hashlib,json,os,socket,subprocess,shutil,threading,time
from pathlib import Path
from memory_telemetry import append
ROOT=Path(__file__).resolve().parents[1]
assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
out=Path(os.environ['REALPROVER_RUN_DIR']);gate=Path(os.environ['O3_REPLICATE_GATE_DIR'])
p=json.loads((gate/'protocol.json').read_text());assert p['status']=='O3_REPLICATE_REVIEW_AND_PROGRAMMATIC_GATE_COMPLETE_NO_FORWARD' and p['accepted_groups']>1
for name in ['protocol.json','o3_controls.jsonl','exclusions.json']:shutil.copy2(gate/name,out/name)
(out/'sources').mkdir();shutil.copy2(__file__,out/'sources/o3_replicate_controls_score_v1.py');shutil.copy2(ROOT/'observation_p0_p6/scripts/score_o3_replicate_controls_v1.py',out/'sources/score_o3_replicate_controls_v1.py')
for i,(path,digest) in enumerate(p['source_hashes'].items()):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest;shutil.copy2(path,out/'sources'/f'{i:02d}_{Path(path).name}')
state=dict(status='O3_REPLICATE_SCORING',groups=p['accepted_groups'],models={})
def save():(out/'status.json').write_text(json.dumps(state,indent=2))
def telemetry():
    while True:
        try:append(out/'memory-telemetry.jsonl',[os.getpid()],state['status'])
        except OSError:pass
        time.sleep(15)
save();threading.Thread(target=telemetry,daemon=True).start()
try:
    for model in ['P0','P4','P3','P6','P5','P1','P2']:
        state['current_model']=model;save()
        with (out/(model+'.log')).open('w') as log:
            r=subprocess.run([str(ROOT/'env'/('gptq' if model=='P1' else 'train')/'bin/python'),'-u',str(ROOT/'observation_p0_p6/scripts/score_o3_replicate_controls_v1.py'),'--run',str(out),'--model',model],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
        assert r.returncode==0,f'{model} failed {r.returncode}'
        state['models'][model]=json.loads((out/model/'status.json').read_text());save()
    state['status']='O3_REPLICATE_SCORES_COMPLETE_ANALYSIS_PENDING';save()
    subprocess.run([str(ROOT/'env/train/bin/python'),'-u',str(ROOT/'observation_p0_p6/scripts/analyze_o3_replicate_controls_v1.py')],cwd=ROOT,check=True)
    state['status']='O3_REPLICATE_ANALYSIS_COMPLETE';save()
except BaseException as e:state.update(status='FAILED',error=repr(e));save();raise
