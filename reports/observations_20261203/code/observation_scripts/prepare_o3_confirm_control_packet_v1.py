"""Dev-only exact-token donor candidates; never certify semantic irrelevance."""
import collections,json,os,re,socket
from pathlib import Path
from extension_rules import entries
from expanded_census_v2 import rank
ROOT=Path(__file__).resolve().parents[2]
def formatting(raw):
    return (raw[:raw.index('ID:')],tuple(re.search(r'(?m)^([ \t]*)'+label+r':',raw).group(1) for label in ['Formal name','Informal name','Formal statement']),re.search(r'\s*$',raw).group())
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    out=Path(os.environ['REALPROVER_RUN_DIR']);source=Path(json.loads((ROOT/'runs/latest-o3-confirm-capacity.json').read_text())['run_directory'])
    rows=[json.loads(l) for l in (source/'retrieval_dev_candidates.jsonl').read_text().splitlines()]
    os.environ['USE_TORCH']='0'
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True)
    def ids(text):return tok.encode(text,add_special_tokens=False)
    def full(text,target):
        prompt=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True);a=ids(prompt);b=ids(prompt+target)
        assert b[:len(a)]==a;return b,b[len(a):]
    devsource=Path(json.loads((ROOT/'runs/latest-expanded-o3-o4-dev-audit.json').read_text())['run_directory'])
    donorrows=[json.loads(l) for l in (devsource/'retrieval_dev_candidates.jsonl').read_text().splitlines()]
    donors={}
    for row in donorrows:
        for e in entries(row['input']):donors.setdefault(e['name'],dict(group_id=row['group_id'],**e))
    bucket=collections.defaultdict(list)
    for e in donors.values():bucket[len(ids(e['raw']))].append(e)
    packet=[];missing=[]
    for row in sorted(rows,key=lambda r:rank(r['group_id'])):
        target=row['target_entry'];original,target_ids=full(row['input'],row['tactic']);choices=[]
        for e in sorted(bucket[len(ids(target['raw']))],key=lambda e:rank(e['name'])):
            if e['group_id']==row['group_id'] or e['name']==target['name'] or e['name'] in row['tactic']:continue
            # Preserve original entry ID; no theorem statement is fabricated.
            replacement=re.sub(r'(?m)^(\s*ID:\s*)\d+',lambda m:m.group(1)+str(target['id']),e['raw'],count=1)
            if formatting(replacement)!=formatting(target['raw']):continue
            if len(ids(replacement))!=len(ids(target['raw'])):continue
            text=row['input'][:target['start']]+replacement+row['input'][target['end']:]
            try:encoded,newtarget=full(text,row['tactic'])
            except AssertionError:continue
            if len(encoded)!=len(original) or newtarget!=target_ids:continue
            if len(entries(text))!=6:continue
            choices.append(dict(donor_name=e['name'],donor_group=e['group_id'],original_entry=target['raw'],candidate_entry=replacement,Rctrl_input=text,semantic_irrelevance_verified=False,format_verified=False))
            if len(choices)==3:break
        if choices:packet.append({**row,'control_candidates':choices,'accepted':False,'review_status':'FULL_CONTENT_AND_FORMAT_REVIEW_REQUIRED'})
        else:missing.append(row['sample_id'])
    with (out/'O3_control_review_packet.jsonl').open('w') as f:
        for r in packet:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    report=dict(status='CONTROL_CANDIDATES_READY_NO_FORWARD',source=str(source),dev_candidate_pool=len(rows),fixed_candidate_budget=512,with_exact_token_donors=len(packet),without_donor=len(missing),missing_ids=missing,limits=['Different theorem names/groups do not prove irrelevance','Entry field formatting/whitespace requires verification','No donor fabricated; no model scores used to select rows','Frozen confirm pool; authentic donors from frozen expanded dev only; no forward'])
    (out/'status.json').write_text(json.dumps(report,indent=2));(ROOT/'runs/latest-o3-confirm-control-packet.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
