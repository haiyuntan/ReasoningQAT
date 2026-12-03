"""Materialize fixed, score-blind confirm review pool on an allocated node."""
import collections,hashlib,json,os,socket
from pathlib import Path
import pyarrow.parquet as pq
from expanded_census_v2 import rank,jsonl,dump,sha
from extension_rules import state_part,locals_in

def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    root=Path(__file__).resolve().parents[2];obs=root/'observation_p0_p6';cohort=obs/'expanded_v2'
    planpath=cohort/'manifests/replicate_plan_v1.json';plan=json.loads(planpath.read_text())
    destination=cohort/'replicate_v1';destination.mkdir(exist_ok=False);(destination/'data').mkdir();(destination/'reviews').mkdir()
    (destination/'plan.json').write_bytes(planpath.read_bytes())
    grouped=collections.defaultdict(list)
    for line in (cohort/'manifests/candidate_inventory.jsonl').open():
        r=json.loads(line)
        if r['new_role']=='expanded_replicate_sealed' and r['flags'][0]:grouped[r['group_id']].append(r)
    assert len(grouped)==plan['candidate_group_budget']
    selected=sorted([min(rs,key=lambda r:rank(r['sample_id'])) for rs in grouped.values()],key=lambda r:rank(r['group_id']))
    rawpath=obs/'data/raw/train-00000-of-00001.parquet';assert sha(rawpath)==json.loads((cohort/'manifests/census.json').read_text())['source_hashes']['raw']
    raw=pq.read_table(rawpath).to_pylist();os.environ['USE_TORCH']='0'
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(root/'models/REAL-Prover-v1-bf16',local_files_only=True)
    batches=[];exclusions=[]
    for start in range(0,len(selected),256):
        rows=[]
        for r in selected[start:start+256]:
            row=raw[r['row_index']];state=state_part(row['input'])
            prompt=tok.apply_chat_template([dict(role='user',content=row['input'])],tokenize=False,add_generation_prompt=True)
            prefix=tok.encode(prompt,add_special_tokens=False);joint=tok.encode(prompt+row['tactic'],add_special_tokens=False)
            if joint[:len(prefix)]!=prefix or len(joint)>4096:
                exclusions.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],reason='BOUNDARY_OR_4096_LIMIT'));continue
            rows.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],split='expanded_replicate',source_kind='natural-original',row_index=r['row_index'],raw_hash=r['raw_hash'],input=row['input'],state=state,tactic=row['tactic'],locals=locals_in(state),local_references=r['local_references'],family=r['O1_family'],input_tokens=len(prefix),target_tokens=len(joint)-len(prefix),review_status='PENDING_TWO_INDEPENDENT_AI_REVIEWS',accepted=False))
        name=f'batch{start//256+1:02d}.jsonl';p=destination/'data'/name;jsonl(p,rows)
        batches.append(dict(file=name,cases=len(rows),sha256=sha(p)))
    dump(destination/'token_exclusions.json',exclusions)
    result=dict(status='FIXED_REPLICATE_REVIEW_POOL_READY_NO_FORWARD',job_id=os.environ['SLURM_JOB_ID'],host=socket.gethostname(),candidate_groups=len(selected),review_cases=sum(b['cases'] for b in batches),batches=batches,plan_sha256=sha(planpath),script_sha256=sha(Path(__file__)),raw_sha256=sha(rawpath),rule='All fixed-pool batches reviewed before final eligible manifest and any model forward; other reserve stays sealed')
    dump(destination/'manifest.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
