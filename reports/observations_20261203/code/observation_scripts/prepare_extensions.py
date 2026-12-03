"""Dev-only exploratory spans/AST and deterministic O3 deletion/reorder packet."""
import argparse,collections,hashlib,json,os,random,socket
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from score_pilot import encode,template,write
from extension_rules import IDENT,LEX,entries,locals_in,spans,state_part,term_ast,self_test
OBS=Path(__file__).resolve().parents[1];ROOT=OBS.parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    self_test()
    old=ROOT/'runs/20261127-140404-147338_observation_dev'
    dirs={n:old/n for n in ['P0','P3','P4','P5','P6']}
    for n in ['P1','P2']:
        pointer=json.loads((ROOT/f'runs/latest-observation-dev-{n.lower()}.json').read_text());dirs[n]=Path(pointer['run_directory'])/n
    data={n:{r['sample_id']:r for r in map(json.loads,(p/'reference.jsonl').read_text().splitlines())} for n,p in dirs.items()}
    base=data['P0'];manifest={r['sample_id']:r for r in map(json.loads,(OBS/'manifests/split_manifest.jsonl').read_text().splitlines()) if r['split']=='dev'}
    rawpath=OBS/'data/raw/train-00000-of-00001.parquet'
    assert hashlib.sha256(rawpath.read_bytes()).hexdigest()==json.loads((OBS/'manifests/data_audit.json').read_text())['source_sha256']
    raw=pq.read_table(rawpath).to_pylist();models=json.loads((OBS/'manifests/checkpoints.json').read_text());tok=AutoTokenizer.from_pretrained(models['P0']['path'],local_files_only=True)
    records=[];asts=[];binding=[];retrieval=[];counts=collections.Counter();freq=collections.Counter()
    for sid,r in base.items():
        row=raw[manifest[sid]['row_index']]
        freq.update(s['text'] for s in spans(row['tactic'],{},set()))
    for sid,r in base.items():
        meta=manifest[sid];row=raw[meta['row_index']];state=state_part(row['input']);local=locals_in(state)
        try:es=entries(row['input'])
        except ValueError as ex:es=[];counts[str(ex)]+=1
        lex=spans(row['tactic'],local,{e['name'] for e in es});prefix_len=len(template(tok,row['input']));offsets=[(x-prefix_len,y-prefix_len) for x,y in r['target_offsets']]
        assignment=[]
        for x,y in offsets:
            hit=[i for i,s in enumerate(lex) if max(x,s['start'])<min(y,s['end'])]
            assignment.append(hit[0] if len(hit)==1 else None)
        counts['target_tokens']+=len(offsets)
        counts['lexically_assigned_tokens']+=sum(x is not None for x in assignment)
        for i,s in enumerate(lex):
            ids=[j for j,k in enumerate(assignment) if k==i]
            boundary=any(max(x,s['start'])<min(y,s['end']) and assignment[j] is None for j,(x,y) in enumerate(offsets))
            if not ids or boundary:counts['span_boundary_excluded']+=1;continue
            counts['retained_span_tokens']+=len(ids)
            nll0=-float(np.mean([r['token_logprobs'][j] for j in ids]))
            record=dict(sample_id=sid,group_id=r['group_id'],family=r['family'],source_kind='natural-original',category=s['category'],text=s['text'],char_span=[s['start'],s['end']],token_indices=ids,token_count=len(ids),position=min(ids)/len(offsets),frequency=freq[s['text']],P0_nll=nll0,model_delta={})
            for n,vs in data.items():
                assert vs[sid]['token_ids']==r['token_ids'] and vs[sid]['target_mask']==r['target_mask']
                record['model_delta'][n]=-float(np.mean([vs[sid]['token_logprobs'][j] for j in ids]))-nll0
            records.append(record)
        try:
            ast=term_ast(row['tactic']);asts.append(dict(sample_id=sid,group_id=r['group_id'],family=r['family'],target_tokens=r['target_tokens'],P0_nll=r['nll'],**ast,model_delta={n:vs[sid]['nll']-r['nll'] for n,vs in data.items()}))
        except ValueError as ex:counts[str(ex)]+=1
        # Review packet only, no truth/foil labels or automatic semantic PASS.
        refs=[s['text'] for s in lex if s['category']=='local_reference']
        if refs and row['tactic'].startswith('exact '):binding.append(dict(sample_id=sid,group_id=r['group_id'],input=row['input'],tactic=row['tactic'],state=state,locals=local,local_references=refs,status='PENDING_INDEPENDENT_DUAL_REVIEW',foil=None))
        words={m.group() for m in LEX.finditer(row['tactic'])};matched=[e for e in es if e['name'] in words]
        if len(matched)!=1:counts['O3_NOT_EXACTLY_ONE_DIRECT_RETRIEVED_NAME']+=1;continue
        target=matched[0]
        if sum(e['name']==target['name'] for e in es)!=1:counts['O3_DUPLICATE_NAME']+=1;continue
        if row['input'].count(target['name'])!=1:counts['O3_NAME_ALSO_IN_CONTEXT']+=1;continue
        minus=row['input'][:target['start']]+row['input'][target['end']:]
        order=list(range(len(es)));random.Random(1704+int(sid[:8],16)).shuffle(order)
        if order==list(range(len(es))):order=order[1:]+order[:1]
        perm=row['input'][:es[0]['start']]+''.join(es[i]['raw'] for i in order)+row['input'][es[-1]['end']:]
        assert state_part(minus)==state and state_part(perm)==state
        assert minus==row['input'][:target['start']]+row['input'][target['end']:]
        try:assert sorted(e['name'] for e in entries(perm))==sorted(e['name'] for e in es)
        except (ValueError,AssertionError):counts['O3_PERM_ENTRY_BOUNDARY']+=1;continue
        variants={'Rminus':minus,'Rperm':perm};eligible=True
        for v,text in variants.items():
            enc=encode(tok,dict(input=text,tactic=row['tactic']))
            if len(enc['ids'])>4096 or enc['ids'][enc['start']:]!=r['token_ids'][r['input_tokens']:]:eligible=False
        if not eligible:counts['O3_SHARED_LENGTH_OR_TARGET_BOUNDARY']+=1;continue
        retrieval.append(dict(sample_id=sid,group_id=r['group_id'],source_kind='natural-derived',original_input=row['input'],tactic=row['tactic'],lemma=target['name'],original_rank=es.index(target),entry_span=[target['start'],target['end']],name_exposures_before=1,name_exposures_after=minus.count(target['name']),permutation=order,variants=variants,reference={n:vs[sid] for n,vs in data.items()}))
    def lines(p,xs):
        with p.open('w') as f:
            for x in xs:f.write(json.dumps(x,ensure_ascii=False)+'\n')
    lines(out/'dev_span_records.jsonl',records);lines(out/'dev_ast_records.jsonl',asts);lines(out/'binding_review_packet.jsonl',binding)
    grouped=collections.defaultdict(list)
    for x in retrieval:grouped[x['group_id']].append(x)
    groups=sorted(grouped);random.Random(1704).shuffle(groups)
    chosen=[sorted(grouped[g],key=lambda x:x['sample_id'])[0] for g in groups[:64]]
    lines(out/'retrieval_dev.jsonl',chosen)
    span_summary={}
    for cat in sorted({r['category'] for r in records}):
        subset=[r for r in records if r['category']==cat];entry=dict(spans=len(subset),samples=len({r['sample_id'] for r in subset}),groups=len({r['group_id'] for r in subset}),models={})
        for n in data:
            gs=collections.defaultdict(list)
            for r in subset:gs[r['group_id']].append(r['model_delta'][n])
            sums=np.array([sum(x) for x in gs.values()]);ns=np.array([len(x) for x in gs.values()]);rng=np.random.default_rng(1703);boot=[]
            for _ in range(40):
                idx=rng.integers(0,len(gs),(250,len(gs)));boot.extend((sums[idx].sum(1)/ns[idx].sum(1)).tolist())
            entry['models'][n]=dict(span_macro_delta=float(np.mean([r['model_delta'][n] for r in subset])),ci95=np.quantile(boot,[.025,.975]).tolist())
        span_summary[cat]=entry
    # Exact token/node/family strata; bins fixed on dev P0 covariate, no model deltas used.
    cuts=np.quantile([r['nll'] for r in base.values()],[.25,.5,.75]);cells=collections.defaultdict(list)
    for r in asts:cells[(r['family'],r['target_tokens'],r['nodes'],int(np.digitize(r['P0_nll'],cuts)))].append(r)
    support=[rs for rs in cells.values() if len({r['depth'] for r in rs})>1 and len({r['group_id'] for r in rs})>1]
    # Match span classes on four nuisance covariates. Sparse cells remain explicit.
    pcuts=np.quantile([r['P0_nll'] for r in records],[.25,.5,.75]);mcells=collections.defaultdict(set)
    for r in records:
        key=(int(np.digitize(r['P0_nll'],pcuts)),r['token_count'],int(np.digitize(r['position'],[1/3,2/3])),int(np.digitize(r['frequency'],[5,20])))
        mcells[key].add(r['category'])
    matching={cat:sum(r['category']==cat and {'local_reference',cat}<=mcells[(int(np.digitize(r['P0_nll'],pcuts)),r['token_count'],int(np.digitize(r['position'],[1/3,2/3])),int(np.digitize(r['frequency'],[5,20])))] for r in records) for cat in ['retrieved_global_name','keyword','syntax']}
    summary=dict(status='EXPLORATORY_DEV_ONLY',samples=len(base),spans=span_summary,span_matching_support=matching,matched_inference='NOT_RUN; raw category differences do not establish binding specificity',AST=dict(parsed=len(asts),eligible_fraction=len(asts)/len(base),matched_cells=len(support),matched_samples=sum(map(len,support)),primary='NOT_IDENTIFIABLE' if not support else 'DESCRIPTIVE_SUPPORT_ONLY_NOT_CONFIRMED',grammar='exact/apply; identifiers, numerals, parentheses and curried application only'),binding_review_cases=len(binding),O1='BLOCKED_DUAL_SEMANTIC_REVIEW',O2='BLOCKED_REQUIRES_O1',O3=dict(eligible_rows=len(retrieval),eligible_groups=len(grouped),scoring_groups=len(chosen),variants=['Rminus','Rperm'],Rctrl='NOT_RUN_UNRELATED_CONTROL_NOT_AUDITED',G='NA_NO_RCTRL',type='dev diagnostic, not main O3 confirm'),counts=dict(counts),confirmation='No new confirm test; existing O0 confirm/replicate token-level records not used in parser selection',source_separation='natural-original spans/AST; natural-derived retrieval; no synthetic mixing')
    write(out/'extension_audit.json',summary)
    config=dict(status='REGISTERED_BEFORE_NEW_FORWARD',phase='DEV_ONLY',seed=1704,group_budget=64,source='frozen official SFT dev only',model_order=['P0','P4','P3','P6','P5','P1','P2'],variants=['Rminus','Rperm'],target_score='FP32 reference-only, unchanged target token IDs; no EOS; no truncation',hypotheses='deletion/reorder sensitivity only; evidence gain G untested without audited Rctrl',O1='REVIEW_PACKET_ONLY_NO_LABELS_OR_FORWARD',code_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),OBS/'scripts/extension_rules.py',OBS/'scripts/score_extensions.py']},data_sha256=hashlib.sha256((out/'retrieval_dev.jsonl').read_bytes()).hexdigest())
    write(out/'extension_protocol.json',config)
    print(json.dumps({k:v for k,v in summary.items() if k!='spans'},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
