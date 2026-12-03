"""Dev matched span contrasts and concrete natural review packets (CPU only)."""
import argparse,collections,csv,json,os,re,socket
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from extension_rules import entries
OBS=Path(__file__).resolve().parents[1];ROOT=OBS.parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();out=a.run
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    source=Path(json.loads((ROOT/'runs/latest-observation-extensions.json').read_text())['run_directory'])
    records=[json.loads(l) for l in (source/'dev_span_records.jsonl').read_text().splitlines()]
    cuts=np.quantile([r['P0_nll'] for r in records],[.25,.5,.75]);allgroups=sorted({r['group_id'] for r in records});gindex={g:i for i,g in enumerate(allgroups)};results=[]
    def key(r):return (int(np.digitize(r['P0_nll'],cuts)),r['token_count'],int(np.digitize(r['position'],[1/3,2/3])),int(np.digitize(r['frequency'],[5,20])))
    for category in ['retrieved_global_name','keyword','syntax']:
        grouped=collections.defaultdict(lambda:collections.defaultdict(list))
        for r in records:
            if r['category'] in {'local_reference',category}:grouped[key(r)][r['category']].append(r)
        cells=[v for v in grouped.values() if v['local_reference'] and v[category]]
        if not cells:results.append(dict(comparator=category,status='NO_COMMON_SUPPORT'));continue
        nc=len(cells);count=[np.zeros((len(allgroups),nc)) for _ in range(2)];sums={n:[np.zeros_like(count[0]),np.zeros_like(count[0])] for n in [f'P{i}' for i in range(7)]}
        for j,cell in enumerate(cells):
            for side,label in enumerate(['local_reference',category]):
                for r in cell[label]:
                    gi=gindex[r['group_id']];count[side][gi,j]+=1
                    for n in sums:sums[n][side][gi,j]+=r['model_delta'][n]
        orig=[c.sum(0) for c in count];w=np.minimum(*orig);effects={n:float(np.sum(w*(ss[0].sum(0)/orig[0]-ss[1].sum(0)/orig[1]))/w.sum()) for n,ss in sums.items()};boot={n:[] for n in sums};rng=np.random.default_rng(1703);empty=0
        for _ in range(40):
            b=rng.multinomial(len(allgroups),np.full(len(allgroups),1/len(allgroups)),size=250)
            counts=[b@c for c in count];weights=np.minimum(*counts);den=weights.sum(1);valid=den>0;empty+=int((~valid).sum())
            for n,ss in sums.items():
                means=[np.divide(b@s,c,out=np.zeros_like(c),where=c>0) for s,c in zip(ss,counts)]
                values=(weights*(means[0]-means[1])).sum(1)
                boot[n].extend((values[valid]/den[valid]).tolist())
        for n in sums:
            results.append(dict(model=n,comparator=category,status='EXPLORATORY_DEV_MATCHED_ASSOCIATION',contrast='local reference delta minus comparator delta',matched_cells=nc,local_spans=int(orig[0].sum()),comparator_spans=int(orig[1].sum()),matching_weight=float(w.sum()),effect=effects[n],ci95=np.quantile(boot[n],[.025,.975]).tolist(),bootstrap_empty_support=empty))
    (out/'matched_span_results.json').write_text(json.dumps(dict(covariates='P0 span NLL quartile, exact token count, relative position thirds, dev lexical frequency bins 5/20',bootstrap='10000 paired group multinomial resamples, recompute cell counts and min-frequency weights',inference='Dev association only; lexical/parser errors and unmatched examples remain limitations',results=results),indent=2))
    if results:
        keys=sorted(set().union(*(r.keys() for r in results)))
        with (out/'matched_span_results.csv').open('w') as f:
            wri=csv.DictWriter(f,fieldnames=keys);wri.writeheader();wri.writerows(results)
    binding=[json.loads(l) for l in (source/'binding_review_packet.jsonl').read_text().splitlines()]
    reviews=[]
    for r in binding:
        goal=r['state'].split('⊢')[-1].strip() if r['state'].count('⊢')==1 else None
        simple=re.fullmatch(r'exact\s+([A-Za-z][A-Za-z0-9_]*)',r['tactic'])
        candidates=[]
        if simple and goal and r['locals'].get(goal)=='Prop' and r['locals'].get(simple.group(1))==goal:
            candidates=[name for name,typ in r['locals'].items() if typ!=goal and r['locals'].get(typ)=='Prop']
        reviews.append(dict(**r,proposed_simple_atomic_foils=['exact '+x for x in candidates],reviewer1=None,reviewer2=None,accepted=False,scope_check='PENDING full context and simultaneous rename/reorder audit'))
    with (out/'O1_dual_review.jsonl').open('w') as f:
        for r in reviews:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    retrieval=[json.loads(l) for l in (source/'retrieval_dev.jsonl').read_text().splitlines()];pool=[];tok=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True)
    for r in retrieval:
        for e in entries(r['original_input']):pool.append((r['group_id'],e))
    controls=[]
    for r in retrieval:
        target=next(e for e in entries(r['original_input']) if e['name']==r['lemma']);target_len=len(tok.encode(target['raw'],add_special_tokens=False));choices=[]
        for group,e in pool:
            if group==r['group_id'] or e['name'] in r['original_input'] or e['name'] in r['tactic'] or r['lemma'] in e['raw']:continue
            replacement=re.sub(r'(ID:\s*)\d+',lambda m:m.group(1)+str(target['id']),e['raw'],count=1)
            length=len(tok.encode(replacement,add_special_tokens=False));diff=abs(length-target_len)
            if diff>max(1,int(.05*target_len)):continue
            text=r['original_input'][:target['start']]+replacement+r['original_input'][target['end']:]
            try:es=entries(text)
            except ValueError:continue
            if len(es)!=6:continue
            choices.append((diff,e['name'],group,replacement,length,text))
        choices.sort(key=lambda x:(x[0],x[1],x[2]));chosen=choices[0] if choices else None
        controls.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],lemma=r['lemma'],target_entry=target['raw'],original_entry_tokens=target_len,candidate_entry=chosen[3] if chosen else None,candidate_name=chosen[1] if chosen else None,candidate_tokens=chosen[4] if chosen else None,Rctrl_candidate=chosen[5] if chosen else None,review_status='PENDING_LOGICAL_IRRELEVANCE_REVIEW' if chosen else 'NO_LENGTH_MATCHED_DONOR',accepted=False,warning='Different name/group and matched length do NOT prove logical irrelevance; not forwarded'))
    with (out/'O3_control_review.jsonl').open('w') as f:
        for r in controls:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    audit=dict(binding_cases=len(reviews),simple_atomic_foil_proposals=sum(bool(r['proposed_simple_atomic_foils']) for r in reviews),binding_accepted=0,retrieval_cases=len(controls),length_matched_donor_candidates=sum(r['candidate_entry'] is not None for r in controls),retrieval_accepted=0,status='REVIEW_MATERIALS_ONLY_NO_HUMAN_PASS_CLAIM')
    (out/'review_audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
