"""Resolve tokenizer serialization differences using immutable semantic evidence."""
import hashlib,json,os,socket,time
from pathlib import Path
os.environ['USE_TORCH']='0'
from transformers import AutoTokenizer
OBS=Path(__file__).resolve().parents[1]
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    manifest=OBS/'manifests/checkpoints.json'
    # Must not rewrite the manifest while the asset auditor is still writing it.
    while True:
        m=json.loads(manifest.read_text())
        if 'P6' in m:break
        time.sleep(10)
    rows=[json.loads(x) for x in (OBS/'data/pilot/samples.jsonl').read_text().splitlines()]
    base=AutoTokenizer.from_pretrained(m['P0']['path'],local_files_only=True)
    results={}
    for name,entry in m.items():
        tok=AutoTokenizer.from_pretrained(entry['path'],local_files_only=True)
        tests=[]
        for r in rows:
            messages=[{'role':'user','content':r['input']}]
            prompt=base.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            other=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            tests.append(prompt==other and base.encode(prompt+r['tactic'],add_special_tokens=False)==tok.encode(prompt+r['tactic'],add_special_tokens=False))
        status='PASS' if all(tests) else 'BLOCKED'
        results[name]=dict(status=status,samples=len(tests),same_vocab=base.get_vocab()==tok.get_vocab(),same_special_tokens=base.special_tokens_map==tok.special_tokens_map,template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest())
        if status=='PASS' and results[name]['same_vocab'] and results[name]['same_special_tokens']:
            if 'TOKENIZER_MISMATCH:tokenizer_config.json' in entry['failures']:
                entry['resolved_serialization_differences']=['TOKENIZER_MISMATCH:tokenizer_config.json']
                entry['failures'].remove('TOKENIZER_MISMATCH:tokenizer_config.json')
                entry['status']='PASS_ASSET_AUDIT_NUMERICAL_PARITY_PENDING' if not entry['failures'] else 'BLOCKED'
        else:
            entry['status']='BLOCKED';entry['failures'].append('TOKENIZER_SEMANTIC_PARITY_FAILED')
    sample=rows[0];p=base.apply_chat_template([{'role':'user','content':sample['input']}],tokenize=False,add_generation_prompt=True)
    boundary=[];lengths=[]
    for r in rows:
        p=base.apply_chat_template([{'role':'user','content':r['input']}],tokenize=False,add_generation_prompt=True)
        prefix=base.encode(p,add_special_tokens=False);joint=base.encode(p+r['tactic'],add_special_tokens=False)
        boundary.append(joint[:len(prefix)]==prefix and len(joint)>len(prefix));lengths.append(len(joint))
    result=dict(models=results,pilot_boundary_pass=sum(boundary),pilot_total=len(rows),eligible_4096=sum(b and n<=4096 for b,n in zip(boundary,lengths)),min_tokens=min(lengths),max_tokens=max(lengths),prompt_start_repr=repr(p[:220]),prompt_end_repr=repr(p[-100:]),template_note='P0 native tokenizer template, retained without repair; differs from evaluation adapter manual template if escapes/default system differ')
    for f in ['checkpoints.json','checkpoints.yaml']:
        (OBS/'manifests'/f).write_text(json.dumps(m,indent=2))
    (OBS/'manifests/tokenizer_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
