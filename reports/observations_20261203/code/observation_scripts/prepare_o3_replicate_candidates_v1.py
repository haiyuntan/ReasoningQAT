"""Score-blind expanded-dev retrieval eligibility and AST common-support audit."""
import collections,json,os,socket
from pathlib import Path
import pyarrow.parquet as pq
from extension_rules import entries,LEX,state_part
from expanded_census_v2 import rank,sha
ROOT=Path(__file__).resolve().parents[2]
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    out=Path(os.environ['REALPROVER_RUN_DIR']);obs=ROOT/'observation_p0_p6';cohort=obs/'expanded_v2'
    inventory=[json.loads(l) for l in (cohort/'manifests/candidate_inventory.jsonl').open()]
    inventory=[r for r in inventory if r['new_role']=='expanded_replicate_sealed']
    grouped=collections.defaultdict(list)
    for item in inventory:
        if item['flags'][1]:grouped[item['group_id']].append(item)
    inventory=sorted([min(rs,key=lambda x:rank(x['sample_id'])) for rs in grouped.values()],key=lambda x:rank(x['group_id']))[:512]
    rawpath=obs/'data/raw/train-00000-of-00001.parquet';assert sha(rawpath)==json.loads((cohort/'manifests/census.json').read_text())['source_hashes']['raw']
    raw=pq.read_table(rawpath).to_pylist();os.environ['USE_TORCH']='0'
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True)
    asts=[];retrieval=[];rejects=collections.Counter()
    for r in inventory:
        row=raw[r['row_index']];target=row['tactic'];prompt=tok.apply_chat_template([dict(role='user',content=row['input'])],tokenize=False,add_generation_prompt=True)
        prefix=tok.encode(prompt,add_special_tokens=False);joint=tok.encode(prompt+target,add_special_tokens=False)
        if len(joint)>4096 or joint[:len(prefix)]!=prefix:rejects['TOKEN_LIMIT_OR_BOUNDARY']+=1;continue
        if False:asts.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],target_tokens=len(joint)-len(prefix),family=target.strip().split()[0],**r['AST']))
        if not r['flags'][1]:continue
        try:es=entries(row['input'])
        except ValueError:rejects['UNPARSEABLE_RETRIEVAL']+=1;continue
        words={m.group() for m in LEX.finditer(target)};hits=[e for e in es if e['name'] in words]
        if len(es)!=6 or len(hits)!=1:rejects['NOT_UNIQUE_TARGET_ENTRY']+=1;continue
        e=hits[0];outside=row['input'][:e['start']]+row['input'][e['end']:]
        if e['name'] in outside:rejects['TARGET_NAME_EXPOSED_OUTSIDE_ENTRY']+=1;continue
        retrieval.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],row_index=r['row_index'],source_kind='natural-original',input=row['input'],state=state_part(row['input']),tactic=target,target_entry=e,original_rank=es.index(e),entry_count=len(es),target_tokens=len(joint)-len(prefix),accepted=False,review_status='CANDIDATE_ONLY_NO_UNRELATED_CONTROL_AUDIT'))
    groups=collections.defaultdict(list)
    for r in retrieval:groups[r['group_id']].append(r)
    selected=sorted([min(rs,key=lambda r:rank(r['sample_id'])) for rs in groups.values()],key=lambda r:rank(r['group_id']))
    with (out/'retrieval_dev_candidates.jsonl').open('w') as f:
        for r in selected:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    with (out/'ast_dev_inventory.jsonl').open('w') as f:
        for r in asts:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    cells=collections.defaultdict(list)
    for r in asts:cells[(r['family'],r['target_tokens'],r['nodes'])].append(r)
    support=[rs for rs in cells.values() if len({r['depth'] for r in rs})>1 and len({r['group_id'] for r in rs})>1]
    report=dict(status='O3_REPLICATE_CAPACITY_AUDIT_COMPLETE_NO_FORWARD',O3_candidate_groups=len(selected),O3='Unrelated control not yet generated or semantically audited; no evidence gain claim',O4_AST_rows=len(asts),O4_exact_family_token_nodes_crossdepth_cells=len(support),O4_support_groups=len({r['group_id'] for rs in support for r in rs}),O4='P0 difficulty matching and other confounds not yet controlled; support is necessary not sufficient',rejections=dict(rejects),scope='Frozen O3 replicate512 candidates; no model scores inspected',job_id=os.environ['SLURM_JOB_ID'])
    (out/'capacity_report.json').write_text(json.dumps(report,indent=2));(ROOT/'runs/latest-o3-replicate-capacity.json').write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],run_directory=str(out)),indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
