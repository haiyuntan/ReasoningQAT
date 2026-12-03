"""Freeze O0 only after dev and all numerical gates; no confirm scoring here."""
import datetime,hashlib,json,os,socket
from pathlib import Path
import numpy as np
OBS=Path(__file__).resolve().parents[1];ROOT=OBS.parent
assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
target=OBS/'manifests/observation_protocol.json'
assert not target.exists(),'Frozen protocol is immutable; use a new version for changes'
old=ROOT/'runs/20261127-140404-147338_observation_dev'
gates={n:old/n/'parity.json' for n in ['P0','P3','P4','P5','P6']}
gates['P2']=ROOT/'runs/20261127-145823-014010_observation_dev/P2/parity.json'
p1=json.loads((ROOT/'runs/latest-observation-dev-p1.json').read_text())
gates['P1']=Path(p1['run_directory'])/'P1/parity.json'
assert all(json.loads(p.read_text())['status']=='PASS' for p in gates.values())
assert json.loads((Path(p1['run_directory'])/'P1/status.json').read_text())['status']=='DEV_COMPLETE'
base=[json.loads(l) for l in (old/'P0/reference.jsonl').read_text().splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sources=[OBS/'scripts/observe_dev.py',OBS/'scripts/score_pilot.py',ROOT/'cluster/observation_dev.py',ROOT/'cluster/observation_confirm.py',OBS/'scripts/summarize_o0.py',Path(__file__)]
inputs=[OBS/'manifests/split_manifest.jsonl',OBS/'manifests/checkpoints.json',OBS/'manifests/data_audit.json',*gates.values()]
protocol=dict(status='FROZEN',version='O0-v1',frozen_at=datetime.datetime.now().astimezone().isoformat(),host=socket.gethostname(),job_id=os.environ['SLURM_JOB_ID'],models=[f'P{i}' for i in range(7)],scope='O0 natural-original reference NLL only; no training, online retrieval, Lean, search or benchmark',parity_gates={k:str(v) for k,v in gates.items()},code_hashes={str(p):sha(p) for p in sources},input_hashes={str(p):sha(p) for p in inputs},data_revision='91bb339e61ff045d3ebf97cd94d1df1d755dd745',partitions=dict(confirm_groups=1800,replicate_groups=750,replication_limit='same-source held-out clusters; independent-source replication unavailable'),scorer=dict(max_total_tokens=4096,batch_size=1,dtype='bfloat16',attention='eager',logsumexp='float32',eos=False,stop=False,truncation=False,template='unchanged P0 native tokenizer template; raw input preserved',P1='same quantized values; TorchQuantLinear BF16 matmul then bias add; verified against native'),primary=dict(comparison='P4-P0',metric='paired sample-macro reference token NLL difference',alternative='two-sided',practical_threshold=None),statistics=dict(cluster='frozen conservative group_id',bootstrap=10000,seed=1703,confidence=.95,p='two-sided centered cluster bootstrap, Monte Carlo +1; approximate',multiplicity='planned five-hypothesis family: Holm conservative first step p*5; O1-O4 untested/NA',checkpoint_seed_limit='conditional on existing checkpoint and sample distribution, not training-seed inference'),strata=dict(family='frozen existing manifest categories',target_token_edges=[8,16,32],P0_NLL_quartiles=np.quantile([r['nll'] for r in base],[.25,.5,.75]).tolist(),input_token_quartiles=np.quantile([r['input_tokens'] for r in base],[.25,.5,.75]).tolist(),common_support='report counts and missingness; no outcome-dependent exclusions'),eligibility='frozen split manifest; shared whole-input >4096 excluded without truncation; same exclusions across models',other_hypotheses=dict(O1='BLOCKED_DUAL_SEMANTIC_REVIEW',O2='BLOCKED_REQUIRES_O1',O3='DEFERRED_ENTRY_AND_CONTROL_QA',O4='DEFERRED_AST_PARSER_QA',O5='DEFERRED_REQUIRES_MAIN_REPORT_REVIEW',O6='DEFERRED_REQUIRES_MAIN_REPORT_REVIEW'),limits=['P0 likely saw official SFT source; not an unseen-theorem evaluation','Raw reference tactics are not uniquely correct; no new verifier correctness labels','Aggressive declaration-shape grouping can over-group; theorem independence unproven','No semantic-specific mechanism inference from NLL alone','No INT2 throughput claim','Future specialized exploratory hypotheses need independent pre-registered holdout, not selected using O0 confirm outcomes'])
target.write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
(OBS/'manifests/protocol.yaml').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
print(str(target),sha(target),flush=True)
