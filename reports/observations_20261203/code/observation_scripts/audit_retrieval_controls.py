"""Content-review packet with strict formatting/whole-prompt token matching."""
import hashlib,json,os,re,socket,subprocess,sys
from pathlib import Path
from transformers import AutoTokenizer
from extension_rules import entries,state_part
from score_pilot import encode,write
ROOT=Path(__file__).resolve().parents[2];OBS=ROOT/'observation_p0_p6'
def format_signature(raw):
    return [raw[:raw.index('ID:')],*[re.search(r'(?m)^([ \t]*)'+label+r':',raw).group(1) for label in ['Formal name','Informal name','Formal statement']],re.search(r'\s*$',raw).group()]
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    run=ROOT/'runs'/('analysis_o3_control_audit_'+os.environ['SLURM_JOB_ID']);run.mkdir(exist_ok=False)
    follow=Path(json.loads((ROOT/'runs/latest-observation-followup.json').read_text())['run_directory']);old=Path(json.loads((ROOT/'runs/latest-observation-extensions.json').read_text())['run_directory'])
    controls=[json.loads(l) for l in (follow/'O3_control_review.jsonl').read_text().splitlines()];original={r['sample_id']:r for r in map(json.loads,(old/'retrieval_dev.jsonl').read_text().splitlines())}
    tok=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True);packet=[]
    for r in controls:
        row=original[r['sample_id']];reasons=[]
        if r['candidate_entry'] is None:reasons.append('NO_DONOR')
        else:
            if r['candidate_tokens']!=r['original_entry_tokens']:reasons.append('ENTRY_TOKEN_LENGTH_MISMATCH')
            if format_signature(r['target_entry'])!=format_signature(r['candidate_entry']):reasons.append('WHITESPACE_FIELD_FORMAT_MISMATCH')
            olde=encode(tok,dict(input=row['original_input'],tactic=row['tactic']));newe=encode(tok,dict(input=r['Rctrl_candidate'],tactic=row['tactic']))
            if len(olde['ids'])!=len(newe['ids']):reasons.append('WHOLE_PROMPT_TOKEN_LENGTH_MISMATCH')
            if olde['ids'][olde['start']:]!=newe['ids'][newe['start']:]:reasons.append('TARGET_TOKEN_MISMATCH')
            if state_part(row['original_input'])!=state_part(r['Rctrl_candidate']):reasons.append('STATE_MISMATCH')
            assert len(entries(r['Rctrl_candidate']))==6
        case=dict(**r,structural_reasons=reasons,structural_pass=not reasons,state=state_part(row['original_input']),tactic=row['tactic'],original_input=row['original_input'])
        packet.append(case)
    with (run/'review_packet.jsonl').open('w') as f:
        for r in packet:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    write(run/'status.json',dict(status='STRUCTURAL_AUDIT_COMPLETE_CONTENT_REVIEW_PENDING',cases=len(packet),strict_pass=sum(r['structural_pass'] for r in packet),job_id=os.environ['SLURM_JOB_ID'],host=socket.gethostname(),accepted=0))
    write(ROOT/'runs/latest-o3-control-audit.json',dict(run_directory=str(run),job_id=os.environ['SLURM_JOB_ID']))
    print('REVIEW_DIRECTORY',run,flush=True)
    for r in packet:
        if r['structural_pass']:print(json.dumps({k:r[k] for k in ['sample_id','lemma','tactic','state','target_entry','candidate_entry']},ensure_ascii=False),flush=True)
    # Explicitly inspect signs/accuracy before calling a positive DID a depth loss.
    d=json.loads((follow/'composition_results.json').read_text())
    print('O4_ABSOLUTE_MARGINS_AND_ACCURACY',flush=True)
    for r in d['results']:
        if r['model'] in {'P0','P4'} and r['phase'] in {'confirm','replicate'}:print(json.dumps(r),flush=True)
    subprocess.run([sys.executable,str(OBS/'scripts/rescale_composition_scores.py')],check=True,timeout=300)
    subprocess.run([str(ROOT/'env/bootstrap/bin/python'),str(ROOT/'cluster/continue_natural_from_audit.py')],check=True,timeout=360)
if __name__=='__main__':main()
