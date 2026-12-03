"""Link immutable scalar dev records for an end-to-end statistics dry run."""
import json,os,socket
from pathlib import Path
import numpy as np
OBS=Path(__file__).resolve().parents[1];ROOT=OBS.parent
assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
out=ROOT/'runs/analysis_observation_dev_20261127';out.mkdir(exist_ok=True)
base=ROOT/'runs/20261127-140404-147338_observation_dev'
paths={n:base/n for n in ['P0','P3','P4','P5','P6']};paths['P2']=ROOT/'runs/20261127-145823-014010_observation_dev/P2'
p1=Path(json.loads((ROOT/'runs/latest-observation-dev-p1.json').read_text())['run_directory'])/'P1'
if (p1/'status.json').exists():paths['P1']=p1
for n in [f'P{i}' for i in range(7)]:
    d=out/n;d.mkdir(exist_ok=True)
    if n not in paths:
        (d/'status.json').write_text(json.dumps({'status':'PENDING_DEV_GATE'}));continue
    for f in ['reference.jsonl','status.json']:
        target=d/f
        if not target.exists() and (paths[n]/f).exists():target.symlink_to(paths[n]/f)
rows=[json.loads(l) for l in (base/'P0/reference.jsonl').read_text().splitlines()]
protocol=dict(status='DEV_ANALYSIS_ONLY_NOT_CONFIRM_PROTOCOL',models=[f'P{i}' for i in range(7)],strata=dict(target_token_edges=[8,16,32],P0_NLL_quartiles=np.quantile([r['nll'] for r in rows],[.25,.5,.75]).tolist(),input_token_quartiles=np.quantile([r['input_tokens'] for r in rows],[.25,.5,.75]).tolist()),limits=['Development data; not confirm evidence','Teacher-forced reference prediction; not theorem correctness','P0 likely saw these SFT examples; group independence unproven','Span parser and specialized probe QA pending'],other_hypotheses=dict(O1='PENDING_DUAL_REVIEW',O2='PENDING_O1',O3='PENDING_ENTRY_QA',O4='PENDING_AST_QA'))
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
print(out)
