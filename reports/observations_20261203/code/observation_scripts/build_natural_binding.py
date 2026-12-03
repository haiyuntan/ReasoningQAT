"""Intersect explicitly authorized independent AI reviews; validate full quartet."""
import argparse,hashlib,json,os,re,socket
from pathlib import Path
from transformers import AutoTokenizer
from extension_rules import LEX,IDENT,state_part
from score_pilot import encode,write
ROOT=Path(__file__).resolve().parents[2];OBS=ROOT/'observation_p0_p6'
def rename(text,names):
    mapping={names[0]:names[1],names[1]:names[0]};pieces=[];pos=0
    for m in LEX.finditer(text):
        word=m.group();root=word.split('.')[0]
        if word.startswith('"') and any(re.search(r'(?<!\w)'+re.escape(n)+r'(?!\w)',word) for n in names):raise ValueError('QUOTED_NAME_SCOPE_UNSUPPORTED')
        replacement=mapping[root]+word[len(root):] if root in mapping else word
        pieces.extend([text[pos:m.start()],replacement]);pos=m.end()
    pieces.append(text[pos:]);return ''.join(pieces)
def reorder(text,lines):
    state=state_part(text);assert text.count(state)==1,'State substring not unique'
    xs=state.splitlines()
    assert all(xs.count(line)==1 for line in lines),'Declaration display line not unique'
    a,b=[xs.index(line) for line in lines];xs[a],xs[b]=xs[b],xs[a];new='\n'.join(xs);start=text.index(state)
    return text[:start]+new+text[start+len(state):]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();out=a.run
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    amendment=json.loads((OBS/'manifests/o1_review_amendment_v1.json').read_text());assert '两名独立 AI' in amendment['user_authorization_verbatim']
    follow=Path(json.loads((ROOT/'runs/latest-observation-followup.json').read_text())['run_directory']);source={r['sample_id']:r for r in map(json.loads,(follow/'O1_dual_review.jsonl').read_text().splitlines())}
    reviews=[];paths=[OBS/'reviews'/f'o1_ai_reviewer_{x}.json' for x in ['a','b']]
    for p in paths:
        d=json.loads(p.read_text());cases={r['sample_id']:r for r in d['cases']};assert set(cases)==set(source) and len(d['cases'])==52,'Incomplete independent review';reviews.append(cases)
    tok=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True);accepted=[];excluded=[]
    for sid,row in source.items():
        ra,rb=[r[sid] for r in reviews]
        if ra['decision']!='ELIGIBLE' or rb['decision']!='ELIGIBLE':excluded.append(dict(sample_id=sid,reason='NO_DUAL_ELIGIBLE',decisions=[ra['decision'],rb['decision']]));continue
        try:
            names=ra['swap_names'];assert len(names)==2 and len(set(names))==2 and set(names)==set(rb['swap_names']),'Reviewers chose different name pairs'
            assert all(re.fullmatch(IDENT,n) and '.' not in n and '✝' not in n for n in names)
            assert ra['candidate_plus']==rb['candidate_plus']==row['tactic'],'Reference text disagreement'
            minus=rename(row['tactic'],names);assert ra['candidate_minus']==rb['candidate_minus']==minus and minus!=row['tactic'],'Foil or simultaneous rename disagreement'
            lines=ra['state_lines'];assert set(lines)==set(rb['state_lines']) and len(lines)==2 and all('\n' not in line for line in lines)
            for line in lines:
                assert line.split(':',1)[0].strip() in names
                assert not any(t.group().split('.')[0] in names for t in LEX.finditer(line.split(':',1)[1])),'Dependent declarations'
            assert row['state'].count('⊢')==1
            goal=row['state'].split('⊢',1)[1];assert rename(goal,names)==goal,'Goal depends on swapped proof names'
            swapped=rename(row['input'],names);assert rename(swapped,names)==row['input']
            variants=[];target_lengths=[];total_lengths=[]
            for s in [1,-1]:
                inp=row['input'] if s==1 else swapped;decls=lines if s==1 else [rename(line,names) for line in lines]
                for n in [1,-1]:
                    prompt=inp if n==1 else reorder(inp,decls)
                    assert reorder(reorder(inp,decls),list(reversed(decls)))==inp
                    encoded={label:encode(tok,dict(input=prompt,tactic=tactic)) for label,tactic in [('plus',row['tactic']),('minus',minus)]}
                    target_lengths.extend(len(e['ids'])-e['start'] for e in encoded.values());total_lengths.extend(len(e['ids']) for e in encoded.values())
                    variants.append(dict(s=s,n=n,input=prompt,correct_candidate='plus' if s==1 else 'minus'))
            assert len(set(target_lengths))==1,'Candidate BPE target lengths differ'
            assert len(set(total_lengths))==1 and max(total_lengths)<=4096,'Whole prompt BPE length mismatch'
            accepted.append(dict(sample_id=sid,group_id=row['group_id'],split='dev',source_kind='natural-derived',names=names,candidates=dict(plus=row['tactic'],minus=minus),variants=variants,data_quality_warnings=[r['data_quality_warning'] for r in [ra,rb] if r.get('data_quality_warning')],review_kind='two independent AI reviewers, user-authorized deviation; not human or Lean certification'))
        except (ValueError,AssertionError,KeyError) as ex:excluded.append(dict(sample_id=sid,reason='TRANSFORM_OR_AGREEMENT_GATE',detail=str(ex)))
    # At most one case per existing group, selected by ID without model scores.
    groups={}
    for r in sorted(accepted,key=lambda x:x['sample_id']):
        if r['group_id'] in groups:excluded.append(dict(sample_id=r['sample_id'],reason='DUPLICATE_GROUP_PRESERVE_GROUP_UNIT',retained_sample_id=groups[r['group_id']]['sample_id']))
        else:groups[r['group_id']]=r
    accepted=list(groups.values())
    with (out/'binding_quartets.jsonl').open('w') as f:
        for r in accepted:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    write(out/'binding_exclusions.json',excluded)
    original=json.loads((OBS/'manifests/observation_protocol.json').read_text())
    protocol=dict(status='REGISTERED_DEV_BEFORE_FORWARD',kind='NATURAL_O1_O2_DEV_ONLY_AI_REVIEW_AMENDED',cases=len(accepted),source_cases=52,review_files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},amendment=amendment,source_kind='natural-derived',inference='Small dev diagnostic only; no natural confirm or semantic-binding-specificity claim',scoring='fixed candidates, four s/n variants; EOS excluded; native Qwen template; original model profiles; batch1',order='display-order intervention only; no claim about kernel context reorder',max_tokens=4096,target_lengths='exact joint-tokenization match across all eight conditions',code_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),OBS/'scripts/score_natural_binding.py',OBS/'scripts/summarize_natural_binding.py',ROOT/'cluster/natural_binding.py']},original_code_hashes=original['code_hashes'],data_sha256=hashlib.sha256((out/'binding_quartets.jsonl').read_bytes()).hexdigest())
    write(out/'binding_protocol.json',protocol);print(json.dumps(dict(accepted=len(accepted),excluded=len(excluded))),flush=True)
if __name__=='__main__':main()
