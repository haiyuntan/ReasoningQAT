"""Group-first expanded natural cohort from explicitly reauthorized reserve."""
import collections,hashlib,json,os,re,socket
from pathlib import Path
import pyarrow.parquet as pq
from extension_rules import LEX,entries,locals_in,state_part,term_ast
ROOT=Path(__file__).resolve().parents[2];OBS=ROOT/'observation_p0_p6';OUT=OBS/'expanded_v2'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def rank(key):return hashlib.sha256(('expanded-v2:1702:'+key).encode()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def jsonl(p,rows):
    with p.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    OUT.mkdir(exist_ok=True);(OUT/'data').mkdir(exist_ok=True);(OUT/'manifests').mkdir(exist_ok=True)
    manifest=OUT/'manifests/group_partitions.jsonl'
    assert not manifest.exists(),'Expanded partition is immutable; create another version for changes'
    source_manifest=OBS/'manifests/split_manifest.jsonl';old=[json.loads(l) for l in source_manifest.read_text().splitlines()];reserve=[r for r in old if r['split']=='reserve'];old_used={r['group_id'] for r in old if r['split']!='reserve'}
    rawpath=OBS/'data/raw/train-00000-of-00001.parquet';assert sha(rawpath)==json.loads((OBS/'manifests/data_audit.json').read_text())['source_sha256']
    raw=pq.read_table(rawpath).to_pylist();candidates=[];group_flags=collections.defaultdict(lambda:[False,False,False]);counts=collections.Counter()
    for meta in reserve:
        row=raw[meta['row_index']];state=state_part(row['input']);local=locals_in(state);words=[m.group() for m in LEX.finditer(row['tactic'])];refs=sorted({w.split('.')[0] for w in words if w.split('.')[0] in local and w.split('.')[0]!='this'})
        o1=row['tactic'].lstrip().startswith('exact ') and bool(refs) and len(local)>=2
        if o1:
            if re.fullmatch(r'exact\s+\w+',row['tactic'].strip()):family='direct'
            elif '⟨' in row['tactic']:family='tuple'
            elif any(w in {'by','fun','have','let','match'} for w in words):family='complex_context'
            else:family='application_projection'
        else:family=None
        try:
            es=entries(row['input']);hits=[e for e in es if e['name'] in set(words)];o3=len(hits)==1 and sum(e['name']==hits[0]['name'] for e in es)==1
        except ValueError:es=[];hits=[];o3=False
        try:ast=term_ast(row['tactic']);o4=True
        except ValueError:ast=None;o4=False
        flags=[o1,o3,o4]
        for i,v in enumerate(flags):group_flags[meta['group_id']][i]|=v
        counts.update({label:int(v) for label,v in zip(['O1_candidate_rows','O3_candidate_rows','O4_AST_rows'],flags)})
        if any(flags):candidates.append(dict(**meta,original_split='reserve',flags=flags,O1_family=family,state_goals=state.count('⊢'),AST=ast,local_references=refs,global_retrieved_hits=[h['name'] for h in hits]))
    # Strata are syntax/field availability only, never model outputs or AI votes.
    strata=collections.defaultdict(list)
    for gid,flags in group_flags.items():
        if any(flags):strata[tuple(flags)].append(gid)
    total=sum(map(len,strata.values()));cap=min(9000,total);quota={k:int(cap*len(v)/total) for k,v in strata.items()} if total else {}
    remaining=cap-sum(quota.values())
    for k in sorted(strata,key=lambda k:(-(cap*len(strata[k])/max(1,total)-quota[k]),str(k)))[:remaining]:quota[k]+=1
    roles={};group_records=[]
    for flags,gs in sorted(strata.items()):
        selected=sorted(gs,key=rank)[:quota[flags]];n=len(selected)
        nd=max(1,round(.20*n)) if n>=3 else min(1,n);nr=max(1,round(.25*n)) if n>=3 else 0
        if nd+nr>=n and n>=3:nd=nr=1
        for i,gid in enumerate(selected):
            role='expanded_dev' if i<nd else 'expanded_replicate_sealed' if i<nd+nr else 'expanded_confirm_sealed'
            assert gid not in old_used;roles[gid]=role;group_records.append(dict(group_id=gid,old_split='reserve',new_role=role,availability_stratum=list(flags),selection_rank=rank(gid)))
    reserve_groups={r['group_id'] for r in reserve};retained=reserve_groups-set(roles)
    assert retained,'Do not silently exhaust future reserve'
    jsonl(manifest,group_records)
    rows_manifest=[dict(sample_id=r['sample_id'],group_id=r['group_id'],row_index=r['row_index'],raw_hash=r['raw_hash'],old_split='reserve',new_role=roles.get(r['group_id'],'reserve_retained')) for r in reserve]
    jsonl(OUT/'manifests/row_partitions.jsonl',rows_manifest)
    for r in candidates:r['new_role']=roles.get(r['group_id'],'reserve_retained')
    jsonl(OUT/'manifests/candidate_inventory.jsonl',candidates)
    # One independently selected row per group, then proportional family sampling.
    dev_groups=collections.defaultdict(list)
    for r in candidates:
        if r['flags'][0] and r['new_role']=='expanded_dev':dev_groups[r['group_id']].append(r)
    cohort=[sorted(rs,key=lambda x:rank(x['sample_id']))[0] for rs in dev_groups.values()];families=collections.defaultdict(list)
    for r in cohort:families[r['O1_family']].append(r)
    budget=min(256,len(cohort));fq={k:int(budget*len(v)/max(1,len(cohort))) for k,v in families.items()}
    for k in sorted(families,key=lambda k:(-(budget*len(families[k])/max(1,len(cohort))-fq[k]),k))[:budget-sum(fq.values())]:fq[k]+=1
    selected=[r for k,rs in sorted(families.items()) for r in sorted(rs,key=lambda x:rank(x['group_id']))[:fq[k]]]
    # Tokenizer only: no Torch/model import or forward for census eligibility.
    os.environ['USE_TORCH']='0'
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True)
    packet=[];token_exclusions=[]
    for r in selected:
        row=raw[r['row_index']];state=state_part(row['input'])
        prompt=tokenizer.apply_chat_template([dict(role='user',content=row['input'])],tokenize=False,add_generation_prompt=True);prefix=tokenizer.encode(prompt,add_special_tokens=False);joint=tokenizer.encode(prompt+row['tactic'],add_special_tokens=False)
        if joint[:len(prefix)]!=prefix or len(joint)>4096:
            token_exclusions.append(dict(sample_id=r['sample_id'],reason='BOUNDARY_OR_4096_LIMIT',tokens=len(joint)));continue
        packet.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],split='expanded_dev',source_kind='natural-original',row_index=r['row_index'],raw_hash=r['raw_hash'],input=row['input'],state=state,tactic=row['tactic'],locals=locals_in(state),local_references=r['local_references'],family=r['O1_family'],input_tokens=len(prefix),target_tokens=len(joint)-len(prefix),review_status='PENDING_TWO_INDEPENDENT_AI_REVIEWS',accepted=False))
    jsonl(OUT/'data/O1_dev_review_batch1.jsonl',packet)
    jsonl(OUT/'manifests/review_token_exclusions.jsonl',token_exclusions)
    # Held-out contents are not materialized for reviewers; only inventory counts.
    roles_count=collections.Counter(roles.values());row_counts=collections.Counter(r['new_role'] for r in rows_manifest)
    byrole={role:{label:sum(r['new_role']==role and r['flags'][i] for r in candidates) for i,label in enumerate(['O1','O3','O4'])} for role in roles_count}
    byrole_groups={role:{label:sum(roles.get(g)==role and flags[i] for g,flags in group_flags.items()) for i,label in enumerate(['O1','O3','O4'])} for role in roles_count}
    result=dict(status='EXPANDED_CENSUS_AND_SEALED_GROUP_SPLITS_COMPLETE_NO_FORWARD',job_id=os.environ['SLURM_JOB_ID'],host=socket.gethostname(),raw_reserve_rows=len(reserve),raw_reserve_groups=len(reserve_groups),candidate_groups=total,selected_groups=len(roles),group_counts=dict(roles_count),row_counts=dict(row_counts),reserve_retained_groups=len(retained),candidate_rows_by_role=byrole,dev_O1_candidate_groups=len(dev_groups),review_batch1_groups=len(packet),review_batch1_families=dict(collections.Counter(r['family'] for r in packet)),source_hashes=dict(raw=sha(rawpath),original_split=sha(source_manifest),script=sha(Path(__file__))),limits=['Syntax candidates are not accepted semantic probes','Conservative old group IDs retained; theorem independence unproven','Selection enriched by candidate fields and syntax; report coverage, not representative natural accuracy','Confirm/replicate content sealed until dev rules frozen; no model forward performed'])
    result['candidate_groups_by_role']=byrole_groups
    dump(OUT/'manifests/census.json',result)
    draft=dict(status='DESIGN_DRAFT_NO_FORWARD',version='expanded-v2',authority='User explicitly authorized stopping small jobs, expanding samples and continuing; authorizes new observational subsets from old reserve',original_reserve_policy_change='Only selected groups reclassified; unselected remain sealed. New observation groups and variants permanently excluded from future training',old_O0='Immutable, not rerun or retroactively changed',partition='group-first availability strata; max9000 groups; ~20% dev,55% confirm,25% replicate; rank SHA256(expanded-v2:1702:group_id)',models='P0-P6 existing checkpoints only',review='Two independent AI reviewers, user-authorized deviation from human review; strict intersection and full context transform QA',candidate_budget='Start with256 stratified dev candidate groups; expand review waves as eligibility/power dictates without using confirm results',name_control='Plan one collision-free canonical nonce pair per source group; same BPE lengths, scope-safe alpha rename; keep group identity and source_kind natural-derived',sample_size='Use expanded dev discordance/variance and acceptance rate; target hundreds of eligible groups if feasible, do not fabricate or relax labels',forward='Only after semantic/scorer/protocol gates; no training, Lean, online retrieval or theorem benchmark',heldout='No confirm/replicate inspection for method tuning; no model-score selection',STOP_SMALL_COHORT='Remains active; do not resume jobs325307/325315',O5_O6='DEFERRED')
    dump(OUT/'manifests/protocol_draft.json',draft);dump(ROOT/'runs/latest-expanded-observation.json',dict(workspace=str(OUT),job_id=os.environ['SLURM_JOB_ID'],status=result['status']))
    print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
