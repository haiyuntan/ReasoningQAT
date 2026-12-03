"""Strict dual-consensus gate followed by P0-only exploratory development scoring."""
import collections,hashlib,json,os,re,shutil,socket,sys,threading,time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from extension_rules import entries,state_part
from observe_dev import dense_model
from score_pilot import encode,score,write
ROOT=Path(__file__).resolve().parents[2];OBS=ROOT/'observation_p0_p6'
SOURCE=ROOT/'runs/20261202-153711-177313_lemma_expanded_review_packet_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login') and torch.cuda.device_count()==1
 out=Path(os.environ['REALPROVER_RUN_DIR']);state={'status':'DUAL_REVIEW_GATE_RUNNING'}
 def save():write(out/'status.json',state)
 sys.path.insert(0,str(ROOT/'cluster'));from memory_telemetry import append
 def telemetry():
  while True:
   try:append(out/'memory-telemetry.jsonl',[os.getpid()],state['status'])
   except OSError:pass
   time.sleep(15)
 save();threading.Thread(target=telemetry,daemon=True).start()
 try:
  names=['lemma_selection_review_packet.jsonl','content_review_luna_high_expanded_v1.json','content_review_sol61_low_expanded_v1.json']
  (out/'sources').mkdir()
  hashes={}
  for name in names:
   f=SOURCE/name;hashes[str(f)]=sha(f);shutil.copy2(f,out/'sources'/name)
  for f in [Path(__file__),OBS/'expanded_v2/manifests/lemma_selection_expanded_dev_plan_v1.json']:
   hashes[str(f)]=sha(f);shutil.copy2(f,out/'sources'/f.name)
  rows=[json.loads(l) for l in (out/'sources'/names[0]).read_text().splitlines()]
  reviews=[json.loads((out/'sources'/n).read_text()) for n in names[1:]]
  ids=[r['sample_id'] for r in rows];assert len(ids)==96 and len(set(ids))==96
  for d in reviews:
   assert d['review_complete'] is True and [x['sample_id'] for x in d['cases']]==ids
   assert all(x['full_context_reviewed'] is True and x['rationale'] for x in d['cases'])
  original=json.loads((OBS/'manifests/observation_protocol.json').read_text())
  for p,digest in original['code_hashes'].items():assert sha(Path(p))==digest,p
  assert json.loads(Path(original['parity_gates']['P0']).read_text())['status']=='PASS'
  checkpoints=json.loads((OBS/'manifests/checkpoints.json').read_text());tok=AutoTokenizer.from_pretrained(checkpoints['P0']['path'],local_files_only=True)
  accepted=[];excluded=[]
  for row,a,b in zip(rows,reviews[0]['cases'],reviews[1]['cases']):
   if not(a['decision']==b['decision']=='ELIGIBLE_CONTROL_CANDIDATE'):
    excluded.append(dict(sample_id=row['sample_id'],reason='NO_DUAL_ELIGIBILITY'));continue
   if any(a.get(k)!=b.get(k) for k in ['chosen_foil_index','chosen_lemma','foil']):
    excluded.append(dict(sample_id=row['sample_id'],reason='DIFFERENT_FOIL_SELECTION'));continue
   index=a['chosen_foil_index'];assert isinstance(index,int) and 0<=index<len(row['foil_candidates'])
   c=row['foil_candidates'][index];assert c['lemma']==a['chosen_lemma'] and c['foil']==a['foil']
   text=row['input'];es=entries(text);assert len(es)==6 and row['variants']['original']==text
   assert c['entry'] in es and row['target_entry'] in es and state_part(text)==row['state']
   pat=re.compile(r'(?<![\w.])'+re.escape(row['target_lemma'])+r'(?![\w.])')
   assert len(pat.findall(row['reference_tactic']))==1
   assert pat.sub(lambda _:c['lemma'],row['reference_tactic'])==c['foil']
   enc={}
   for variant,prompt in row['variants'].items():
    assert state_part(prompt)==row['state']
    assert sorted(x['name'] for x in entries(prompt))==sorted(x['name'] for x in es)
    enc[variant]=[encode(tok,dict(input=prompt,tactic=t)) for t in [row['reference_tactic'],c['foil']]]
    assert all(len(e['ids'])<=4096 for e in enc[variant])
    assert len(enc[variant][0]['ids'])-enc[variant][0]['start']==len(enc[variant][1]['ids'])-enc[variant][1]['start']==row['target_tokens']
   for i in [0,1]:assert enc['original'][i]['ids'][enc['original'][i]['start']:]==enc['permuted'][i]['ids'][enc['permuted'][i]['start']:]
   accepted.append(dict(row,foil=c['foil'],foil_lemma=c['lemma'],chosen_foil_index=index,accepted=True,review_status='DUAL_AI_SAME_FOIL_PROGRAMMATIC_GATE_PASS_NOT_LEAN'))
  assert len({r['group_id'] for r in accepted})==len(accepted)>1
  data=out/'accepted_controls.jsonl';data.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in accepted))
  write(out/'exclusions.json',excluded)
  write(out/'protocol.json',dict(status='DEV_DUAL_AI_SAME_FOIL_GATE_COMPLETE',groups=len(accepted),family_counts=dict(collections.Counter(r['family'] for r in accepted)),source_hashes=hashes,data_sha256=sha(data),model='P0',checkpoint=checkpoints['P0'],estimand='Per-presentation reference versus foil sequence logprob margin; equal candidate target lengths',limits=['Exploratory dev only; no binding specificity claim','No Lean certification','Common-support matching still pending; do not compare robust accuracy across different condition counts']))
  state.update(status='P0_DEV_SCORING',groups=len(accepted),completed_groups=0);save()
  model=dense_model('P0',checkpoints['P0']);model.requires_grad_(False)
  with (out/'P0_scores.jsonl').open('w') as f:
   for i,row in enumerate(accepted):
    for variant,text in row['variants'].items():
     records=[]
     for tactic in [row['reference_tactic'],row['foil']]:
      e=encode(tok,dict(input=text,tactic=tactic));lp=score(model,e,check=i==0)
      records.append(dict(seq_logprob=sum(lp),nll=-sum(lp)/len(lp),input_tokens=e['start'],target_tokens=len(lp),target_hash=hashlib.sha256(tactic.encode()).hexdigest(),prompt_hash=hashlib.sha256(e['prompt'].encode()).hexdigest()))
     result=dict(sample_id=row['sample_id'],group_id=row['group_id'],family=row['family'],variant=variant,reference=records[0],foil=records[1],margin=records[0]['seq_logprob']-records[1]['seq_logprob'])
     f.write(json.dumps(result)+'\n');f.flush()
    state['completed_groups']=i+1;save();print('P0_GROUP_COMPLETE',i+1,len(accepted),flush=True)
  state['status']='P0_DEV_SCORES_COMPLETE_COMMON_SUPPORT_PENDING';save()
  write(ROOT/'runs/latest-lemma-selection-expanded-dev-score.json',dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID'],status=state['status']))
 except BaseException as e:
  state.update(status='FAILED',error=repr(e));save();raise
if __name__=='__main__':main()
