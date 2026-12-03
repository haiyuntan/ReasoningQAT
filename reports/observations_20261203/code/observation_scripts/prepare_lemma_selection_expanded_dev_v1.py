"""Expanded development census from unused frozen O3 development sources; no scoring."""
import collections,hashlib,json,os,re,socket
from pathlib import Path
from extension_rules import entries,state_part
ROOT=Path(__file__).resolve().parents[2]
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    os.environ['USE_TORCH']='0'
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True)
    out=Path(os.environ['REALPROVER_RUN_DIR']);source=ROOT/'runs/20261201-192122-095716_expanded_o3_o4_dev_audit_v1/retrieval_dev_candidates.jsonl'
    rows=[json.loads(l) for l in source.read_text().splitlines()]
    old=ROOT/'runs/20261201-212324-986167_o3_controls_gate_v1/o3_controls.jsonl'
    excluded_groups={json.loads(l)['group_id'] for l in old.read_text().splitlines()}
    rows=[r for r in rows if r['group_id'] not in excluded_groups]
    assert len(rows)==726
    for r in rows:
        es=entries(r['input']);text=r['input']
        r['variants']={'Rplus':text,'Rperm':text[:es[0]['start']]+''.join(e['raw'] for e in reversed(es))+text[es[-1]['end']:]}
        r['lemma']=r['target_entry']['name']
    packets=[];excluded=[]
    def encode(text,tactic):
        prompt=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True)
        a=tok.encode(prompt,add_special_tokens=False);b=tok.encode(prompt+tactic,add_special_tokens=False)
        assert b[:len(a)]==a and len(b)<=4096
        return len(a),b[len(a):]
    for row in rows:
        text=row['variants']['Rplus'];target=row['tactic'];lemma=row['lemma'];es=entries(text)
        pattern=re.compile(r'(?<![\w.])'+re.escape(lemma)+r'(?![\w.])')
        if len(pattern.findall(target))!=1:
            excluded.append(dict(sample_id=row['sample_id'],reason='NOT_SINGLE_EXPLICIT_LEMMA_REFERENCE'));continue
        try:nt,tid=encode(text,target)
        except AssertionError:
            excluded.append(dict(sample_id=row['sample_id'],reason='TARGET_TOKEN_GATE'));continue
        candidates=[]
        for e in es:
            name=e['name']
            if name==lemma:continue
            foil=pattern.sub(lambda _:name,target)
            if foil==target:continue
            try:
                _,fid=encode(text,foil)
                _,ptid=encode(row['variants']['Rperm'],target)
                _,pfid=encode(row['variants']['Rperm'],foil)
            except AssertionError:continue
            if len(tid)!=len(fid) or tid!=ptid or fid!=pfid:continue
            candidates.append(dict(lemma=name,entry=e,foil=foil,target_tokens=len(fid)))
        if not candidates:
            excluded.append(dict(sample_id=row['sample_id'],reason='NO_PRESENT_EXACT_TOKEN_LENGTH_FOIL'));continue
        packets.append(dict(sample_id=row['sample_id'],group_id=row['group_id'],split='expanded_dev',source_kind='natural-derived',input=text,state=state_part(text),reference_tactic=target,target_lemma=lemma,target_entry=next(e for e in es if e['name']==lemma),foil_candidates=candidates,input_tokens=nt,target_tokens=len(tid),family=target.split()[0],variants={'original':text,'permuted':row['variants']['Rperm']},review_status='PENDING_TWO_AI_FULL_CONTEXT_REVIEW',accepted=False))
    with (out/'lemma_selection_review_packet.jsonl').open('w') as f:
        for row in packets:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    report=dict(status='EXPANDED_DEV_LEMMA_SELECTION_CENSUS_ONLY_NO_SCORING',source_groups=len(rows),candidate_groups=len(packets),exclusion_counts=dict(collections.Counter(r['reason'] for r in excluded)),family_counts=dict(collections.Counter(r['family'] for r in packets)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),design='Both candidate names already occur in authentic original retrieval entries; same tactic except one lemma identifier; exact full target token count; original/permuted entry order. AI must reject foils with plausible applicable proof evidence.',limits=['Not yet an accepted capability control','No P0 difficulty common-support test until content review and P0-only dev scoring','Pair accuracy across two formatting variants is comparable only to an explicitly defined O1 pair estimand, not four-condition robust accuracy','Confirm/replicate untouched; no W2 outcome-based selection','No new training, Lean, online retrieval or model loading'])
    (out/'status.json').write_text(json.dumps(report,indent=2));(out/'exclusions.json').write_text(json.dumps(excluded,indent=2))
    (ROOT/'runs/latest-lemma-selection-expanded-dev-preparation.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
