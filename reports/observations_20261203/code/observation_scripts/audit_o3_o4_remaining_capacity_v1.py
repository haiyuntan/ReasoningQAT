"""Score-blind remaining capacity within existing authorized expanded partitions."""
import collections,json,os,socket
from pathlib import Path
import pyarrow.parquet as pq
from extension_rules import entries,LEX
from expanded_census_v2 import rank,sha
ROOT=Path(__file__).resolve().parents[2];OBS=ROOT/'observation_p0_p6'
def main():
 assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
 out=Path(os.environ['REALPROVER_RUN_DIR']);cohort=OBS/'expanded_v2';inventory=cohort/'manifests/candidate_inventory.jsonl';rows=[json.loads(l) for l in inventory.read_text().splitlines() if l.strip()];roles=['expanded_dev','expanded_confirm_sealed','expanded_replicate_sealed'];rows=[r for r in rows if r['new_role'] in roles]
 rawpath=OBS/'data/raw/train-00000-of-00001.parquet';assert sha(rawpath)==json.loads((cohort/'manifests/census.json').read_text())['source_hashes']['raw'];raw=pq.read_table(rawpath).to_pylist()
 os.environ['USE_TORCH']='0'
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True)
 selected={};used={};asts=collections.defaultdict(list)
 for role in roles:
  grouped=collections.defaultdict(list)
  for r in rows:
   if r['new_role']==role and r['flags'][1]:grouped[r['group_id']].append(r)
  ordered=sorted([min(rs,key=lambda x:rank(x['sample_id'])) for rs in grouped.values()],key=lambda r:rank(r['group_id']))
  used[role]={r['group_id'] for r in (ordered if role=='expanded_dev' else ordered[:512])}
  selected[role]=ordered
 report={};remaining=[]
 def lengths(row):
  prompt=tok.apply_chat_template([dict(role='user',content=row['input'])],tokenize=False,add_generation_prompt=True);a=tok.encode(prompt,add_special_tokens=False);b=tok.encode(prompt+row['tactic'],add_special_tokens=False)
  assert b[:len(a)]==a and len(b)<=4096;return len(a),len(b)-len(a)
 for role in roles:
  counts=collections.Counter();eligible=[]
  for r in selected[role]:
   if r['group_id'] in used[role]:continue
   row=raw[r['row_index']]
   try:
    ni,nt=lengths(row);es=entries(row['input']);words={m.group() for m in LEX.finditer(row['tactic'])};hits=[e for e in es if e['name'] in words]
    if len(hits)!=1:counts['NOT_UNIQUE_TARGET_ENTRY']+=1;continue
    e=hits[0]
    if e['name'] in row['input'][:e['start']]+row['input'][e['end']:]:counts['TARGET_NAME_EXPOSED']+=1;continue
    rec=dict(sample_id=r['sample_id'],group_id=r['group_id'],row_index=r['row_index'],role=role,input_tokens=ni,target_tokens=nt,target_lemma=e['name'],family=row['tactic'].split()[0]);eligible.append(rec);remaining.append(rec)
   except (ValueError,AssertionError):counts['TOKEN_OR_SCHEMA_GATE']+=1
  report[role]=dict(O3_total_syntax_groups=len(selected[role]),O3_original_rank_budget_groups=len(used[role]),O3_remaining_syntax_groups=len(selected[role])-len(used[role]),O3_remaining_name_token_eligible_groups=len(eligible),O3_exclusions=dict(counts))
 # O4 structural capacity only; never interpret as P0 difficulty-matched evidence.
 for r in rows:
  if not r['flags'][2]:continue
  try:ni,nt=lengths(raw[r['row_index']])
  except (ValueError,AssertionError):continue
  a=dict(sample_id=r['sample_id'],group_id=r['group_id'],role=r['new_role'],family=raw[r['row_index']]['tactic'].strip().split()[0],input_tokens=ni,target_tokens=nt,**r['AST']);asts[r['new_role']].append(a)
 allasts=[]
 for role in roles:
  ar=asts[role];allasts+=ar;cells=collections.defaultdict(list)
  for a in ar:cells[(a['family'],a['target_tokens'],a['nodes'])].append(a)
  supported=[]
  for rs in cells.values():
   if any(x['group_id']!=y['group_id'] and x['depth']!=y['depth'] for i,x in enumerate(rs) for y in rs[i+1:]):supported.append(rs)
  report[role].update(O4_AST_rows=len(ar),O4_exact_family_tokens_nodes_crossdepth_cells=len(supported),O4_structural_support_groups=len({x['group_id'] for rs in supported for x in rs}),O4_note='Necessary structural support only; P0 difficulty, local references and other confounds still uncontrolled')
 (out/'o3_remaining_candidate_inventory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in remaining));(out/'o4_structural_inventory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in allasts))
 result=dict(status='O3_O4_REMAINING_CAPACITY_COMPLETE_NO_FORWARD',partitions=report,source_hashes={str(p):sha(p) for p in [inventory,rawpath,Path(__file__)]},limits=['Only existing expanded partitions; reserve_retained untouched','No new AI review or model outcomes used','Remaining O3 eligibility is before exact-token donor construction and full source/donor review','Capacity on sealed partitions is descriptive only; new confirm budget must freeze before content review/forward','No relaxation of exclusions or AST matching; no training/Lean/O5/O6'])
 (out/'capacity_report.json').write_text(json.dumps(result,indent=2));(out/'status.json').write_text(json.dumps(dict(status=result['status']),indent=2));(ROOT/'runs/latest-o3-o4-remaining-capacity.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
