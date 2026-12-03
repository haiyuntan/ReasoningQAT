"""Freeze independently reviewed O3 confirm controls and verify all text/token invariants."""
import hashlib,json,os,socket
from pathlib import Path
from extension_rules import entries,state_part
from prepare_o3_control_packet_v2 import formatting
ROOT=Path(__file__).resolve().parents[2]
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    source=ROOT/'runs/20261202-192933-592302_o3_replicate_preparation_v1';out=Path(os.environ['REALPROVER_RUN_DIR'])
    out.mkdir(parents=True,exist_ok=True)
    paths=[source/n for n in ['O3_control_review_packet.jsonl','content_review_luna_high_replicate_v1.json','content_review_sol61_low_replicate_v1.json']]
    paths.append(ROOT/'observation_p0_p6/expanded_v2/manifests/o3_replicate_plan_v1.json')
    packet=[json.loads(l) for l in paths[0].read_text().splitlines()];maps={r['sample_id']:r for r in packet};assert len(maps)==len(packet)==314
    first=json.loads(paths[1].read_text());second=json.loads(paths[2].read_text())
    assert first['review_complete'] is True and second['review_complete'] is True
    for doc in [first,second]:
        assert len(doc['cases'])==314
        assert [r['sample_id'] for r in doc['cases']]==[r['sample_id'] for r in packet]
        assert all(r.get('full_context_reviewed') is True for r in doc['cases'])
    partition=ROOT/'observation_p0_p6/expanded_v2/manifests/group_partitions.jsonl'
    paths.append(partition)
    roles={r['group_id']:r['new_role'] for r in map(json.loads,partition.read_text().splitlines())}
    assert all(roles[r['group_id']]=='expanded_replicate_sealed' for r in packet)
    donor_source=ROOT/'runs/20261201-192122-095716_expanded_o3_o4_dev_audit_v1/retrieval_dev_candidates.jsonl'
    paths.append(donor_source)
    authentic={}
    for row in map(json.loads,donor_source.read_text().splitlines()):
        assert roles[row['group_id']]=='expanded_dev'
        for e in entries(row['input']):authentic.setdefault(e['name'],dict(group_id=row['group_id'],**e))
    initial={r['sample_id']:r for r in first['cases']}
    reviews=second['cases']
    os.environ['USE_TORCH']='0'
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True)
    def encode(text,target):
        prompt=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True);a=tok.encode(prompt,add_special_tokens=False);b=tok.encode(prompt+target,add_special_tokens=False)
        assert b[:len(a)]==a and len(b)<=4096;return b,b[len(a):]
    accepted=[];excluded=[]
    for review in reviews:
        sid=review['sample_id'];row=maps[sid]
        primary=initial[sid]
        if primary['decision']!='ELIGIBLE_CONTROL_CANDIDATE' or review['decision']!='ELIGIBLE_CONTROL_CANDIDATE':
            excluded.append(dict(sample_id=sid,reason='CONTENT_REVIEW_NOT_ACCEPTED',decision=review['decision']));continue
        try:
            assert review.get('full_context_reviewed') is True
            assert primary.get('semantic_irrelevance_verified') is True
            assert review.get('semantic_irrelevance_verified') is True
            assert review['chosen_control_index']==primary['chosen_control_index'], 'Reviewers selected different controls'
            assert review['chosen_donor']==primary['chosen_donor'], 'Reviewers selected different donors'
            c=row['control_candidates'][review['chosen_control_index']];assert c['donor_name']==review['chosen_donor'],'Donor index/name mismatch'
            donor=authentic[c['donor_name']]
            import re
            expected=re.sub(r'(?m)^(\s*ID:\s*)\d+',lambda m:m.group(1)+str(row['target_entry']['id']),donor['raw'],count=1)
            assert expected==c['candidate_entry'] and donor['group_id']==c['donor_group'],'Donor not bound to original dev source'
            e=row['target_entry'];text=row['input'];target=row['tactic'];assert text[e['start']:e['end']]==e['raw']
            assert formatting(e['raw'])==formatting(c['candidate_entry'])
            replacement=text[:e['start']]+c['candidate_entry']+text[e['end']:];assert replacement==c['Rctrl_input']
            assert state_part(text)==state_part(replacement)
            original,tid=encode(text,target);ctrl,ctid=encode(replacement,target);assert tid==ctid and len(original)==len(ctrl)
            es=entries(text);cs=entries(replacement);assert len(es)==len(cs)==6
            assert [x['id'] for x in es]==[x['id'] for x in cs]
            minus=text[:e['start']]+text[e['end']:]
            perm=text[:es[0]['start']]+''.join(x['raw'] for x in reversed(es))+text[es[-1]['end']:]
            variants={'Rplus':text,'Rctrl':replacement,'Rminus':minus,'Rperm':perm}
            for v in variants.values():assert encode(v,target)[1]==tid and state_part(v)==state_part(text)
            accepted.append(dict(sample_id=sid,group_id=row['group_id'],split='expanded_replicate',tactic=target,lemma=e['name'],chosen_donor=c['donor_name'],variants=variants,review_rationale=review['rationale'],quality_warning=review.get('source_quality_warning',review.get('data_quality_warning')),source_kind='natural-derived'))
        except (AssertionError,KeyError,ValueError,IndexError) as ex:excluded.append(dict(sample_id=sid,reason='PROGRAMMATIC_GATE',detail=str(ex)))
    assert len({r['group_id'] for r in accepted})==len(accepted)
    with (out/'o3_controls.jsonl').open('w') as f:
        for r in accepted:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    (out/'exclusions.json').write_text(json.dumps(excluded,indent=2))
    report=dict(status='O3_REPLICATE_REVIEW_AND_PROGRAMMATIC_GATE_COMPLETE_NO_FORWARD',source_cases=314,accepted_groups=len(accepted),excluded=len(excluded),source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},data_sha256=hashlib.sha256((out/'o3_controls.jsonl').read_bytes()).hexdigest(),scope='Held-out O3 replication under frozen o3_replicate_plan_v1; AI content judgments not logical-independence proofs; no Lean',variants=['Rplus','Rctrl','Rminus','Rperm'],format_gate_policy='AI format_verified flags are retained as review metadata only; exact entry fields, whitespace, token equality and target identity are independently checked here')
    (out/'protocol.json').write_text(json.dumps(report,indent=2));(ROOT/'runs/latest-o3-replicate-controls-gate.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
