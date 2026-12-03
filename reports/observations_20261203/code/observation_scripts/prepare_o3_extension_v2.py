"""Prepare complete frozen O3 extension pool and authentic donor packets, no scores."""
import collections,hashlib,json,os,re,socket
from pathlib import Path
import pyarrow.parquet as pq
from extension_rules import entries,state_part
from expanded_census_v2 import rank,sha
from prepare_o3_control_packet_v2 import formatting
ROOT=Path(__file__).resolve().parents[2];OBS=ROOT/'observation_p0_p6'
def main():
 assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
 out=Path(os.environ['REALPROVER_RUN_DIR']);source=ROOT/'runs/20261203-092425-847270_o3_o4_remaining_capacity_v1/o3_remaining_candidate_inventory.jsonl';plan=OBS/'expanded_v2/manifests/o3_extension_v2_plan.json'
 rows=[json.loads(l) for l in source.read_text().splitlines()];rawpath=OBS/'data/raw/train-00000-of-00001.parquet';assert sha(rawpath)==json.loads((OBS/'expanded_v2/manifests/census.json').read_text())['source_hashes']['raw'];raw=pq.read_table(rawpath).to_pylist()
 assert collections.Counter(r['role'] for r in rows)=={'expanded_confirm_sealed':1837,'expanded_replicate_sealed':645}
 os.environ['USE_TORCH']='0'
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True)
 def ids(text):return tok.encode(text,add_special_tokens=False)
 def full(text,target):
  prompt=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True);a=ids(prompt);b=ids(prompt+target);assert b[:len(a)]==a and len(b)<=4096;return b,b[len(a):]
 donorpath=ROOT/'runs/20261201-192122-095716_expanded_o3_o4_dev_audit_v1/retrieval_dev_candidates.jsonl';donors={}
 for row in map(json.loads,donorpath.read_text().splitlines()):
  for e in entries(row['input']):donors.setdefault(e['name'],dict(group_id=row['group_id'],**e))
 bucket=collections.defaultdict(list)
 for e in donors.values():bucket[len(ids(e['raw']))].append(e)
 for v in bucket.values():v.sort(key=lambda e:rank(e['name']))
 packets=collections.defaultdict(list);excluded=[]
 for i,r in enumerate(sorted(rows,key=lambda r:(r['role'],rank(r['group_id'])))):
  row=raw[r['row_index']];text=row['input'];target=row['tactic'];es=entries(text);e=next(e for e in es if e['name']==r['target_lemma']);original,tid=full(text,target);choices=[]
  assert e['name'] not in text[:e['start']]+text[e['end']:]
  for d in bucket[len(ids(e['raw']))]:
   if d['group_id']==r['group_id'] or d['name']==e['name'] or d['name'] in target:continue
   replacement=re.sub(r'(?m)^(\s*ID:\s*)\d+',lambda m:m.group(1)+str(e['id']),d['raw'],count=1)
   if formatting(replacement)!=formatting(e['raw']) or len(ids(replacement))!=len(ids(e['raw'])):continue
   control=text[:e['start']]+replacement+text[e['end']:]
   try:new,nt=full(control,target)
   except AssertionError:continue
   if len(new)!=len(original) or nt!=tid:continue
   assert len(entries(control))==6 and state_part(control)==state_part(text)
   choices.append(dict(donor_name=d['name'],donor_group=d['group_id'],original_entry=e['raw'],candidate_entry=replacement,Rctrl_input=control,semantic_irrelevance_verified=False,format_verified=False))
   if len(choices)==3:break
  if not choices:excluded.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],role=r['role'],reason='NO_EXACT_TOKEN_AUTHENTIC_DONOR'));continue
  packets[r['role']].append(dict(sample_id=r['sample_id'],group_id=r['group_id'],row_index=r['row_index'],role=r['role'],source_kind='natural-original',input=text,state=state_part(text),tactic=target,target_entry=e,target_tokens=len(tid),original_rank=es.index(e),control_candidates=choices,accepted=False,review_status='FULL_CONTENT_AND_FORMAT_REVIEW_REQUIRED'))
  if (i+1)%100==0:print('PREPARED',i+1,len(rows),flush=True)
 report={}
 for role,packet in packets.items():
  dest=out/role;dest.mkdir();f=dest/'O3_control_review_packet.jsonl';f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in packet));report[role]=dict(groups=len(packet),packet=str(f),sha256=sha(f))
 (out/'exclusions.json').write_text(json.dumps(excluded,indent=2));result=dict(status='O3_EXTENSION_V2_PACKETS_READY_NO_FORWARD',candidate_groups=len(rows),packets=report,excluded_no_donor=len(excluded),source_hashes={str(p):sha(p) for p in [source,plan,donorpath,Path(__file__)]});(out/'status.json').write_text(json.dumps(result,indent=2));(ROOT/'runs/latest-o3-extension-v2-packets.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
