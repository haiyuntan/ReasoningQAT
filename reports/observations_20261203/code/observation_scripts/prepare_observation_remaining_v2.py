"""Close comparator feasibility and prepare exploratory name-only information ablation."""
import hashlib,json,os,re,runpy,socket
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
 out=Path(os.environ['REALPROVER_RUN_DIR'])
 controls=[ROOT/'runs/20261202-152113-513965_lemma_selection_dev_score_v1',ROOT/'runs/20261202-160102-710081_lemma_selection_expanded_dev_score_v1']
 for name in ['accepted_controls.jsonl','P0_scores.jsonl']:
  data=''.join((p/name).read_text() for p in controls);(out/name).write_text(data)
 rows=[json.loads(l) for l in (out/'accepted_controls.jsonl').read_text().splitlines()];assert len(rows)==55 and len({r['group_id'] for r in rows})==55
 runpy.run_path(str(ROOT/'observation_p0_p6/scripts/analyze_lemma_expanded_common_support_v1.py'),run_name='__main__')
 os.environ['USE_TORCH']='0'
 from transformers import AutoTokenizer
 from extension_rules import entries,state_part
 tok=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True)
 source=ROOT/'runs/20261201-212324-986167_o3_controls_gate_v1/o3_controls.jsonl';data=[json.loads(l) for l in source.read_text().splitlines()];result=[]
 def encode(text,tactic):
  prompt=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True);a=tok.encode(prompt,add_special_tokens=False);b=tok.encode(prompt+tactic,add_special_tokens=False);assert b[:len(a)]==a and len(b)<=4096;return len(a),b[len(a):]
 for r in data:
  text=r['variants']['Rplus'];es=entries(text);e=next(e for e in es if e['name']==r['lemma']);lines=e['raw'].splitlines(keepends=True);new=[];removing=False
  for line in lines:
   if re.match(r'^\s*(Informal name|Formal statement):',line):
    new.append(line[:line.index(':')+1]+'\n');removing=True
   elif re.match(r'^\s*(ID:|Formal name:)',line):new.append(line);removing=False
   elif removing:new.append(re.match(r'^\s*',line.rstrip('\r\n')).group()+ ('\n' if line.endswith('\n') else ''))
   else:new.append(line)
  raw=''.join(new);nameonly=text[:e['start']]+raw+text[e['end']:]
  assert state_part(nameonly)==state_part(text)
  assert nameonly[:e['start']]==text[:e['start']] and nameonly[e['start']+len(raw):]==text[e['end']:]
  assert re.findall(r'(?m)^[ \t]*Formal name:[ \t]*(.+)$',nameonly)==[x['name'] for x in es]
  assert re.findall(r'(?m)^[ \t]*(ID:.*|Formal name:.*)$',raw)==re.findall(r'(?m)^[ \t]*(ID:.*|Formal name:.*)$',e['raw'])
  assert len(raw.splitlines())==len(e['raw'].splitlines())
  assert not re.search(r'(?m)^[ \t]*(Informal name|Formal statement):[ \t]*\S',raw)
  assert len(re.findall(r'(?m)^[ \t]*ID:',nameonly))==6
  a,t=encode(text,r['tactic']);b,u=encode(nameonly,r['tactic']);assert t==u
  result.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],tactic=r['tactic'],lemma=r['lemma'],variants={'Rplus':text,'Rnameonly':nameonly},input_tokens={'Rplus':a,'Rnameonly':b},target_tokens=len(t)))
 f=out/'o3_nameonly_dev.jsonl';f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result))
 report=dict(status='O3_NAMEONLY_DEV_PREPARED_NO_FORWARD',groups=len(result),source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),data_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),intervention='Only target retrieval entry informal-name and formal-statement content removed; original ID/formal-name, label order and newline layout retained. Other entries and proof state unchanged.',limits=['Exploratory dev after O3 confirmation; not a new preregistered confirm test','Input token length decreases: information removal and length are confounded; no pure causal type-information claim','Original same reference target IDs; no name fabrication or Lean certification','P0-only feasibility must precede any all-model extension'])
 (out/'nameonly_preparation_status.json').write_text(json.dumps(dict(status='O3_NAMEONLY_DEV_PREPARED_NO_FORWARD',groups=len(result)),indent=2))
 (out/'nameonly_protocol.json').write_text(json.dumps(report,indent=2));(ROOT/'runs/latest-observation-remaining-preparation.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
