"""Expanded dev dual-AI intersection with capture-free canonical proof names."""
import argparse,hashlib,json,os,re,socket
from pathlib import Path
from transformers import AutoTokenizer
from extension_rules import LEX,IDENT,state_part,locals_in
from build_natural_binding import rename,reorder
from score_pilot import encode,write
ROOT=Path(__file__).resolve().parents[2];OBS=ROOT/'observation_p0_p6';COHORT=OBS/'expanded_v2'
def mapped(text,mapping):
    out=[];pos=0
    for m in LEX.finditer(text):
        word=m.group();root=word.split('.')[0]
        if word.startswith('"') and any(re.search(r'(?<!\w)'+re.escape(n)+r'(?!\w)',word) for n in mapping):raise ValueError('Quoted proof-name reference unsupported')
        out.extend([text[pos:m.start()],mapping.get(root,root)+word[len(root):] if root in mapping else word]);pos=m.end()
    out.append(text[pos:]);return ''.join(out)
def scoped(text,mapping):
    marker="And here're some theorems that may be helpful:";start=text.find(marker)
    if start<0:return mapped(text,mapping)
    end=text.find('\nSTATE:\n',start)
    if end<0:end=len(text)
    return mapped(text[:start],mapping)+text[start:end]+mapped(text[end:],mapping)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--confirm',action='store_true');a=ap.parse_args();out=a.run
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    sourcepaths=[COHORT/'data/O1_dev_review_batch1.jsonl']
    if (COHORT/'data/O1_dev_review_batch2.jsonl').exists():sourcepaths.append(COHORT/'data/O1_dev_review_batch2.jsonl')
    if a.confirm:sourcepaths=sorted((COHORT/'confirm_v1/data').glob('batch*.jsonl'));assert len(sourcepaths)==10
    rows={};reviews=[{},{}];rpaths=[]
    for batch,sourcepath in enumerate(sourcepaths,1):
        batchrows={r['sample_id']:r for r in map(json.loads,sourcepath.read_text().splitlines())}
        assert not set(rows)&set(batchrows),'Overlapping review batches'
        rows.update(batchrows)
        for i,who in enumerate(['a','b']):
            p=COHORT/'reviews'/('reviewer_'+who+('' if batch==1 else '_batch'+str(batch))+'.json')
            if a.confirm:p=COHORT/'confirm_v1'/f'{who}_consistency_audit_v1'/f'reviewer_{who}_batch{batch:02d}.json'
            if a.confirm and who=='a' and 3<=batch<=9:
                p=COHORT/'confirm_v1/a_schema_clean_v1'/f'reviewer_a_batch{batch:02d}.json'
                assert json.loads(p.read_text()).get('schema_completion_complete') is True,'Clean A schema repair incomplete'
            rpaths.append(p)
            d=json.loads(p.read_text());assert d['independent_review'] is True and str(d['reviewer_kind']).startswith('AI')
            if not a.confirm:assert d.get('review_complete') is True
            else:
                assert d.get('model')=='gpt-6-luna' and d.get('reasoning_effort')=='high'
                assert all(c.get('full_context_reviewed') is True and c.get('standard_consistency_reviewed') is True and (c.get('semantic_intervention_reviewed') is True or c['decision']=='UNCERTAIN') for c in d['cases'])
            cases={r['sample_id']:r for r in d['cases']};assert set(cases)==set(batchrows) and len(cases)==len(d['cases']),'Incomplete expanded review';reviews[i].update(cases)
    assert len(rows)>52
    tok=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True);accepted=[];excluded=[];dual=0
    for sid,row in rows.items():
        ra,rb=[r[sid] for r in reviews]
        if ra['decision']!='ELIGIBLE' or rb['decision']!='ELIGIBLE':excluded.append(dict(sample_id=sid,reason='NO_DUAL_ELIGIBLE',decisions=[ra['decision'],rb['decision']]));continue
        dual+=1
        try:
            old=ra['swap_names'];assert len(set(old))==2 and set(old)==set(rb['swap_names']),'Name pair disagreement'
            assert all(re.fullmatch(IDENT,n) and '.' not in n and '✝' not in n and n!='this' for n in old)
            assert ra['candidate_plus']==rb['candidate_plus']==row['tactic'],'Reference mismatch'
            minus=rename(row['tactic'],old);assert ra['candidate_minus']==rb['candidate_minus']==minus and minus!=row['tactic'],'Foil mismatch'
            assert ra.get('retrieval_scope_ok') is True and rb.get('retrieval_scope_ok') is True,'Retrieval scope unverified'
            lines=ra['state_lines'];assert len(lines)==2 and set(lines)==set(rb['state_lines']) and all('\n' not in x for x in lines)
            assert row['state'].count('⊢')==1
            for line in lines:
                assert line.split(':',1)[0].strip() in old
                assert not any(t.group().split('.')[0] in old for t in LEX.finditer(line.split(':',1)[1])),'Dependent proof declarations'
            sl=row['state'].splitlines();assert all(sl.count(x)==1 for x in lines)
            first=min(sl.index(x) for x in lines);declared=set(locals_in(row['state']));before=set(locals_in('\n'.join(sl[:first])))
            for line in lines:
                deps={m.group().split('.')[0] for m in LEX.finditer(line.split(':',1)[1])}&declared
                assert deps<=before,'Display swap would move a declaration before a prerequisite'
            goal=row['state'].split('⊢',1)[1];assert rename(goal,old)==goal,'Dependent goal'
            base=100000+int(hashlib.sha256(row['group_id'].encode()).hexdigest()[:12],16)%800000;occupied={m.group().split('.')[0] for m in LEX.finditer(row['input'])}
            names=[f'qv{base}001',f'qv{base}002'];assert not set(names)&occupied,'Nonce collision'
            alpha=dict(zip(old,names));canonical=scoped(row['input'],alpha);plus=mapped(row['tactic'],alpha);foil=mapped(minus,alpha);decls=[mapped(x,alpha) for x in lines]
            assert scoped(canonical,dict(zip(names,old)))==row['input'],'Alpha inverse failed'
            variants=[];target_n=[];total_n=[]
            for s in [1,-1]:
                inp=canonical if s==1 else scoped(canonical,dict(zip(names,reversed(names))))
                ds=decls if s==1 else [mapped(x,dict(zip(names,reversed(names)))) for x in decls]
                for n in [1,-1]:
                    text=inp if n==1 else reorder(inp,ds);encs=[encode(tok,dict(input=text,tactic=t)) for t in [plus,foil]]
                    target_n.extend(len(e['ids'])-e['start'] for e in encs);total_n.extend(len(e['ids']) for e in encs)
                    variants.append(dict(s=s,n=n,input=text,correct_candidate='plus' if s==1 else 'minus'))
            assert len(set(target_n))==1,'Candidate target-token mismatch'
            assert len(set(total_n))==1 and max(total_n)<=4096,'Whole-context token mismatch or limit'
            accepted.append(dict(sample_id=sid,group_id=row['group_id'],split='expanded_confirm' if a.confirm else 'expanded_dev',source_kind='natural-derived',original_names=old,names=names,alpha_policy='Main proof/state related text renamed; independent quoted retrieval section remains byte-identical',candidates=dict(plus=plus,minus=foil),variants=variants,data_quality_warnings=[r['data_quality_warning'] for r in [ra,rb] if r.get('data_quality_warning')],review_kind='two independent AI reviewers, explicit user-authorized deviation'))
        except (AssertionError,ValueError,KeyError) as ex:excluded.append(dict(sample_id=sid,reason='TRANSFORM_OR_TOKEN_GATE',detail=str(ex)))
    assert len({r['group_id'] for r in accepted})==len(accepted),'Review source must have one case per group'
    with (out/'binding_quartets.jsonl').open('w') as f:
        for r in accepted:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    write(out/'binding_exclusions.json',excluded)
    original=json.loads((OBS/'manifests/observation_protocol.json').read_text())
    paths=[Path(__file__),OBS/'scripts/build_natural_binding.py',OBS/'scripts/extension_rules.py',OBS/'scripts/score_natural_binding.py',OBS/'scripts/summarize_natural_binding.py',ROOT/'cluster/expanded_binding_v2.py']
    protocol=dict(status='EXPANDED_DEV_REGISTERED_BEFORE_FORWARD',kind='EXPANDED_NATURAL_O1_O2_DEV_AI_REVIEW',cases=len(accepted),source_cases=len(rows),dual_eligible=dual,review_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in rpaths},amendment=json.loads((OBS/'manifests/expansion_authorization_v2.json').read_text()),code_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},original_code_hashes=original['code_hashes'],data_sha256=hashlib.sha256((out/'binding_quartets.jsonl').read_bytes()).hexdigest(),scope='Expanded dev only; new confirm/replicate stay sealed until criteria and power frozen',canonical_names='One collision-free fixed equal-format pair per source group, no extra independent samples',minimum_groups_for_forward=40)
    write(out/'binding_protocol.json',protocol);print(json.dumps(dict(source=len(rows),dual=dual,accepted_groups=len(accepted),excluded=len(excluded))),flush=True)
    if a.confirm:
        protocol.update(kind='EXPANDED_NATURAL_O1_O2_CONFIRM_AI_REVIEW',scope='Frozen confirm pool only; replicate remains sealed',status='CONFIRM_TRANSFORM_GATE_COMPLETE_NO_FORWARD',confirm_plan=json.loads((COHORT/'confirm_v1/plan.json').read_text()))
        write(out/'binding_protocol.json',protocol)
if __name__=='__main__':main()
