"""Submit reviewed O3 gate and dependent scoring from an allocated compute node."""
import json,os,socket,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
review=ROOT/'runs/20261202-192933-592302_o3_replicate_preparation_v1'
for name in ['content_review_luna_high_replicate_v1.json','content_review_sol61_low_replicate_v1.json']:
    d=json.loads((review/name).read_text());assert d['review_complete'] is True and len(d['cases'])==314
submit=[str(ROOT/'env/bootstrap/bin/python'),str(ROOT/'cluster/submit.py')]
gate=json.loads(subprocess.check_output(submit+[str(ROOT/'cluster/o3_replicate_controls_gate_v1.sbatch')],cwd=ROOT,text=True))
score=json.loads(subprocess.check_output(submit+[str(ROOT/'cluster/o3_replicate_controls_score_v1.sbatch'),'--dependency','afterok:'+gate['job_id'],'--export','O3_REPLICATE_GATE_DIR='+gate['run_directory']],cwd=ROOT,text=True))
result=dict(gate=gate,score=score,bootstrap_job_id=os.environ['SLURM_JOB_ID'])
(ROOT/'runs/latest-o3-replicate-chain.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
