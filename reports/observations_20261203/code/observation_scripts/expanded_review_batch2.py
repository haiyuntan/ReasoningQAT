"""Prepare a second score-blind dev review wave; leave frozen splits intact."""
import collections,json,os,socket
from pathlib import Path
import pyarrow.parquet as pq
from expanded_census_v2 import rank,jsonl,dump
from extension_rules import state_part,locals_in

def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    root=Path(__file__).resolve().parents[2]; cohort=root/'observation_p0_p6/expanded_v2'
    output=cohort/'data/O1_dev_review_batch2.jsonl'
    assert not output.exists(), 'Preserve existing review packets'
    previous=[json.loads(l) for l in (cohort/'data/O1_dev_review_batch1.jsonl').read_text().splitlines()]
    used={r['group_id'] for r in previous}
    groups=collections.defaultdict(list)
    for line in (cohort/'manifests/candidate_inventory.jsonl').open():
        r=json.loads(line)
        if r['new_role']=='expanded_dev' and r['flags'][0] and r['group_id'] not in used:
            groups[r['group_id']].append(r)
    families=collections.defaultdict(list)
    for rs in groups.values():
        r=min(rs,key=lambda r:rank(r['sample_id']));families[r['O1_family']].append(r)
    budget=min(256,len(groups));quota={k:int(budget*len(v)/len(groups)) for k,v in families.items()}
    for k in sorted(families,key=lambda k:(-(budget*len(families[k])/len(groups)-quota[k]),k))[:budget-sum(quota.values())]:quota[k]+=1
    selected=[r for k,rs in sorted(families.items()) for r in sorted(rs,key=lambda r:rank(r['group_id']))[:quota[k]]]
    raw=pq.read_table(root/'observation_p0_p6/data/raw/train-00000-of-00001.parquet').to_pylist()
    os.environ['USE_TORCH']='0'
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(root/'models/REAL-Prover-v1-bf16',local_files_only=True)
    packet=[];excluded=[]
    for r in selected:
        row=raw[r['row_index']];state=state_part(row['input'])
        prompt=tok.apply_chat_template([dict(role='user',content=row['input'])],tokenize=False,add_generation_prompt=True)
        prefix=tok.encode(prompt,add_special_tokens=False);joint=tok.encode(prompt+row['tactic'],add_special_tokens=False)
        if joint[:len(prefix)]!=prefix or len(joint)>4096:
            excluded.append(dict(sample_id=r['sample_id'],reason='BOUNDARY_OR_4096_LIMIT'));continue
        packet.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],split='expanded_dev',source_kind='natural-original',row_index=r['row_index'],raw_hash=r['raw_hash'],input=row['input'],state=state,tactic=row['tactic'],locals=locals_in(state),local_references=r['local_references'],family=r['O1_family'],input_tokens=len(prefix),target_tokens=len(joint)-len(prefix),review_status='PENDING_TWO_INDEPENDENT_AI_REVIEWS',accepted=False))
    jsonl(output,packet)
    dump(cohort/'manifests/review_batch2.json',dict(status='SECOND_DEV_REVIEW_WAVE_READY_NO_FORWARD',job_id=os.environ['SLURM_JOB_ID'],groups=len(packet),remaining_candidate_groups=len(groups),families=dict(collections.Counter(r['family'] for r in packet)),exclusions=excluded,policy='Same group-first score-blind proportional family sampling as batch1; no heldout access or relaxed labels. Preserve batch1 reviews and 38 gated groups.'))
    print(json.dumps(dict(packet=str(output),groups=len(packet))),flush=True)

if __name__=='__main__':main()
