"""Independent synthetic O4 control; structural Prop DSL, no Lean/verifier."""
import argparse,hashlib,json,os,random,socket
from pathlib import Path
from transformers import AutoTokenizer
from extension_rules import term_ast,self_test
from score_pilot import encode,write
OBS=Path(__file__).resolve().parents[1];ROOT=OBS.parent
def balanced(xs):
    if len(xs)==1:return xs[0]
    m=len(xs)//2;return (balanced(xs[:m]),balanced(xs[m:]))
def comb(xs):
    t=xs[0]
    for x in xs[1:]:t=(t,x)
    return t
def render(t,leaf,op):
    if isinstance(t,int):return leaf(t)
    return '( '+op(render(t[0],leaf,op),render(t[1],leaf,op))+' )'
def leaves(t):
    return [t] if isinstance(t,int) else leaves(t[0])+leaves(t[1])
def typed(t,perm):
    return perm[t] if isinstance(t,int) else (typed(t[0],perm),typed(t[1],perm))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();out=a.run
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    self_test();tok=AutoTokenizer.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',local_files_only=True)
    budgets={'pilot':32,'dev':64,'confirm':500,'replicate':250};splits=[k for k,n in budgets.items() for _ in range(n)];random.Random(1702).shuffle(splits)
    fixtures=[];excluded=[];nonce_ids=list(range(len(splits)));random.Random(1701).shuffle(nonce_ids)
    for g,split in enumerate(splits):
        k=4 if g%2==0 else 8;base=700000+nonce_ids[g]*10
        order=list(range(k));random.Random(1704+g).shuffle(order)
        pn=lambda i:f'P{base+order[i]}';hn=lambda i:f'h{base+order[i]}'
        trees={'balanced':balanced(list(range(k))),'comb':comb(list(range(k)))}
        context='\n'.join([f'{pn(i)} : Prop' for i in range(k)]+[f'{hn(i)} : {pn(i)}' for i in range(k)])
        props=' '.join(f'({pn(i)} : Prop)' for i in range(k));hyps=' '.join(f'({hn(i)} : {pn(i)})' for i in range(k))
        perm=list(range(k));perm[0],perm[-1]=perm[-1],perm[0];variants={};sizes=[];lengths=[]
        for shape,tree in trees.items():
            assert leaves(tree)==list(range(k)) and typed(tree,list(range(k)))==tree and typed(tree,perm)!=tree
            # Swapped endpoints have root LCA in both balanced and left-comb trees.
            assert 0 in leaves(tree[0]) and k-1 in leaves(tree[1])
            goal=render(tree,pn,lambda l,r:l+' ∧ '+r)
            proof=f'example {props} {hyps} : {goal} := by'
            text='Generate one Lean4 tactic for the following proof state.\n\nHere is the FORMAL PROOF before the current state:\n'+proof+'\n\nHere is the current STATE:\n'+context+'\n⊢ '+goal+'\n\n**Please generate a TACTIC in lean4 to solve the state.**'
            targets={'reference':'exact '+render(tree,hn,lambda l,r:'And.intro '+l+' '+r),'foil':'exact '+render(tree,lambda i:hn(perm[i]),lambda l,r:'And.intro '+l+' '+r)}
            encoded={key:encode(tok,dict(input=text,tactic=t)) for key,t in targets.items()}
            lengths.extend(len(e['ids'])-e['start'] for e in encoded.values())
            ast=term_ast(targets['reference']);sizes.append(ast)
            variants[shape]=dict(input=text,targets=targets,target_tokens={key:len(e['ids'])-e['start'] for key,e in encoded.items()},total_tokens={key:len(e['ids']) for key,e in encoded.items()},ast=ast,goal=goal)
        total_lengths=[t for v in variants.values() for t in v['total_tokens'].values()]
        if len(set(lengths))!=1 or len(set(total_lengths))!=1 or max(total_lengths)>4096:
            excluded.append(dict(group=g,split=split,reason='TOKEN_LENGTH_MATCH_OR_LIMIT',target_lengths=lengths));continue
        assert sizes[0]['nodes']==sizes[1]['nodes'] and sizes[0]['leaves']==sizes[1]['leaves'] and sizes[0]['depth']<sizes[1]['depth']
        fixtures.append(dict(group_id=hashlib.sha256(f'composition-v1:{g}'.encode()).hexdigest(),split=split,source_kind='synthetic-fixture',K=k,constructors=k-1,foil_swap_leaf_indices=[0,k-1],foil_LCA_depth=0,type_check='STRUCTURAL_PROP_DSL_PASS_NOT_LEAN_CERTIFIED',variants=variants))
    assert len([r for r in fixtures if r['split']=='pilot'])==32,'Pilot token matching failed; do not start model forwards'
    assert not excluded,'Do not silently change preregistered synthetic budgets'
    with (out/'composition_fixtures.jsonl').open('w') as f:
        for r in fixtures:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    write(out/'composition_excluded.json',excluded)
    original=json.loads((OBS/'manifests/observation_protocol.json').read_text())
    protocol=dict(status='PREREGISTERED_BEFORE_FORWARD',kind='O4_SYNTHETIC_CONTROL_ONLY',budgets=budgets,seeds=dict(data=1701,split=1702,bootstrap=1703,intervention=1704),source_kind='synthetic-fixture',primary='P4 versus P0: (margin_comb-margin_balanced)_P4 - (margin_comb-margin_balanced)_P0',margin='sum reference target logprob minus sum foil target logprob; EOS excluded',threshold=.2,tail='two-sided',bootstrap=10000,paired_unit='fixture group_id',stopping='fixed budgets, no stopping or task selection by p-value',models=[f'P{i}' for i in range(7)],profile='same O0 eager BF16; P1 native unfused bias; batch1',max_total_tokens=4096,parity=dict(pilot_groups=32,two_shapes=True,token_absdiff_p95=.02,margin_sign_agreement=.99,near_zero=1e-4),constraints='same K leaves, K-1 And.intro, exact target token count, endpoint foil swap and root LCA, independent nonce groups across splits',limits=['Synthetic logical conjunction control, not natural REAL-Prover findings or full theorem success','Structural type checking only; no Lean correctness certification','No semantic-binding specificity claim, no attention-circuit claim','Does not repair missing common support in natural AST data','Existing O0 confirm results not used to select these cases'],data_sha256=hashlib.sha256((out/'composition_fixtures.jsonl').read_bytes()).hexdigest(),code_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),OBS/'scripts/extension_rules.py',OBS/'scripts/score_composition_control.py']},original_code_hashes=original['code_hashes'])
    write(out/'composition_protocol.json',protocol)
    print(json.dumps(dict(budgets=budgets,groups=len(fixtures),matched_token_lengths=True)),flush=True)
if __name__=='__main__':main()
