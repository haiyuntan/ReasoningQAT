"""G1: immutable source audit and conservative pre-score grouping (compute only)."""
import collections, hashlib, json, os, random, re, socket
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
REV = '91bb339e61ff045d3ebf97cd94d1df1d755dd745'
def digest(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()
def dump(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2))
def lines(p, xs):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w') as f:
        for x in xs: f.write(json.dumps(x, ensure_ascii=False)+'\n')
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    raw=ROOT/'data/raw/train-00000-of-00001.parquet'
    table=pq.read_table(raw)
    assert set(table.column_names)=={'input','tactic'}
    rows=table.to_pylist(); records=[]; counts=collections.Counter(); parents={}
    def find(k):
        parents.setdefault(k,k)
        if parents[k]!=k: parents[k]=find(parents[k])
        return parents[k]
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parents[max(a,b)]=min(a,b)
    for i,row in enumerate(rows):
        x,a=row['input'],row['tactic']; reasons=[]
        if not isinstance(x,str) or not isinstance(a,str) or not x.strip() or not a.strip():
            counts['INVALID_STRING']+=1; continue
        before,sep,after=x.partition('Here is the current STATE:\n')
        state,sep2,tail=after.partition('**Please generate a TACTIC in lean4 to solve the state.**')
        prompt_format='long-incontext'
        if not sep and '\nSTATE:\n' in x and '\nTACTIC:' in x:
            before,sep,after=x.partition('\nSTATE:\n')
            state,sep2,_=after.partition('\nTACTIC:')
            tail=before.partition("And here're some theorems that may be helpful:")[2]
            prompt_format='legacy-user-assistant-literal'
        proof=before.partition('Here is the FORMAL PROOF before the current state:\n')[2]
        clean=re.sub(r'/\-.*?\-/',' ',proof,flags=re.S)
        decls=list(re.finditer(r'\b(?:theorem|lemma)\s+([^\s({:]+)(.*?)(?::=\s*by)',clean,re.S))
        decl=decls[0] if decls else None
        name=decl.group(1) if decl else None
        signature=decl.group(2) if decl else None
        if not sep or not sep2: reasons.append('BLOCKED_FIELD_STATE_BOUNDARY')
        if not decl: reasons.append('GROUP_ID_UNAVAILABLE')
        if name and re.search(r'(?:mini[fF]2[fF]|proofnet|fate.?m|mathd_|amc12|aime_|imo_|imosl_|algebra_|numbertheory_|induction_)',name,re.I):
            reasons.append('POTENTIAL_BENCHMARK_ORIGIN_NAME')
        # Lexical alpha normalization is conservative clustering, not a Lean parser.
        # Collapse *all* identifiers (including constants) to preserve duplicate
        # separation conservatively; this can over-group unrelated declarations.
        norm=re.sub(r'[^\W\d]\w*(?:\.[^\W\d]\w*)*','ID',signature or '',flags=re.U)
        norm=re.sub(r'\s+','',norm)
        cluster='shape:'+digest(norm) if decl else 'row:'+str(i)
        if name: union('name:'+name,cluster)
        else: find(cluster)
        retrieved=re.findall(r'Formal name:\s*([^\n]+)',tail)
        family=a.strip().split()[0] if a.strip() else 'other'
        if family not in {'exact','apply','rw','simp','intro','constructor'}:
            family='automation' if family in {'aesop','omega','linarith','nlinarith','norm_num','ring','ring_nf','decide','tauto'} else 'other'
        counts.update(['rows', 'has_state' if sep and sep2 else 'missing_state', 'has_declaration' if decl else 'missing_declaration', 'has_retrieval' if retrieved else 'missing_retrieval'])
        for r in reasons: counts[r]+=1
        rawhash=digest(json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':')))
        records.append(dict(row_index=i,sample_id=digest(f'{REV},{raw.name},{i},{rawhash}'),raw_hash=rawhash,normalized_hash=digest(norm),cluster_key=cluster,theorem_name=name,input=x,tactic=a,state=state.strip(),retrieval_names=retrieved,prompt_format=prompt_format,family=family,source_kind='natural-original',eligibility=not reasons,reason=reasons))
    groups=collections.defaultdict(list)
    for r in records:
        r['group_id']=digest(find(r.pop('cluster_key')))
        groups[r['group_id']].append(r)
    eligible=[g for g,rs in groups.items() if all(r['eligibility'] for r in rs)]
    random.Random(1702).shuffle(eligible)
    budgets=[('pilot',64),('dev',400),('confirm',1800),('replicate',750)]
    assignment={}; start=0
    for split,n in budgets:
        for g in eligible[start:start+n]: assignment[g]=split
        start+=n
    for r in records:
        r['split']=assignment.get(r['group_id'],'reserve' if all(t['eligibility'] for t in groups[r['group_id']]) else 'excluded')
    manifest=[{k:v for k,v in r.items() if k not in {'input','tactic','state','retrieval_names'}} for r in records]
    lines(ROOT/'manifests/split_manifest.jsonl',manifest)
    # Only pilot is materialized for forward now. No reserve prompt scoring.
    pilot=[]
    for g in eligible[:64]:
        pilot.append(random.Random(1701+int(g[:8],16)).choice(groups[g]))
    lines(ROOT/'data/pilot/samples.jsonl',pilot)
    sample=random.Random(1701).sample(records,min(100,len(records)))
    lines(ROOT/'reports/schema_samples_100.jsonl',sample)
    summary=dict(status='G1_AUDITED_PILOT_ONLY',revision=REV,source_sha256=digest(raw.read_bytes()),bytes=raw.stat().st_size,schema=str(table.schema),rows=len(rows),counts=dict(counts),groups=len(groups),eligible_groups=len(eligible),split_groups=dict(collections.Counter(assignment.values())),split_rows=dict(collections.Counter(r['split'] for r in records)),pilot_samples=len(pilot),grouping='union theorem name with aggressive identifier-collapsed declaration shape; may over-group; not verified theorem-independent',replicate='same-source structure holdout; independent-source replication unavailable',manual_double_review='PENDING; no natural-derived probes authorized by automated audit',blocked=['O1 until dual semantic review','O4 AST until parser QA'],seeds=dict(data=1701,split=1702,bootstrap=1703,intervention=1704),job_id=os.environ['SLURM_JOB_ID'],host=socket.gethostname())
    dump(ROOT/'manifests/data_audit.json',summary)
    (ROOT/'reports/data_audit.md').write_text('# G1 数据审计\n\n'+json.dumps(summary,ensure_ascii=False,indent=2)+'\n\n仅原始 input 作为 user 消息，保留全部原始上下文和检索文本。没有在线检索、Lean、测试证明轨迹读取。自动 schema 检查不代替 100 条人工抽检或专项双审。confirm 尚未 forward，协议待 pilot 后冻结。\n')
    print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__': main()
