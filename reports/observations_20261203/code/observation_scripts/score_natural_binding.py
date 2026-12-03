"""Natural O1 quartet scores after dual-AI + complete transform gates."""
import argparse,hashlib,json,os,socket
from pathlib import Path
import torch
from transformers import AutoTokenizer
from score_pilot import encode,score,write
from observe_dev import dense_model
ROOT=Path(__file__).resolve().parents[2];OBS=ROOT/'observation_p0_p6'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--model',required=True);a=ap.parse_args();out=a.run/a.model;out.mkdir()
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login') and torch.cuda.device_count()==1
    p=json.loads((a.run/'binding_protocol.json').read_text())
    for path,digest in {**p['code_hashes'],**p['original_code_hashes']}.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    assert hashlib.sha256((a.run/'binding_quartets.jsonl').read_bytes()).hexdigest()==p['data_sha256']
    rows=[json.loads(l) for l in (a.run/'binding_quartets.jsonl').read_text().splitlines()]
    if not rows:write(out/'status.json',dict(status='BLOCKED_NO_DUAL_REVIEWED_MATCHED_CASES'));return
    models=json.loads((OBS/'manifests/checkpoints.json').read_text());tok=AutoTokenizer.from_pretrained(models['P0']['path'],local_files_only=True);model=dense_model(a.model,models[a.model])
    original=json.loads((OBS/'manifests/observation_protocol.json').read_text());assert json.loads(Path(original['parity_gates'][a.model]).read_text())['status']=='PASS'
    with (out/'scores.jsonl').open('w') as f:
        for row in rows:
            for v in row['variants']:
                scores={}
                for label,target in row['candidates'].items():
                    e=encode(tok,dict(input=v['input'],tactic=target));lp=score(model,e,check=True)
                    scores[label]=dict(seq_logprob=sum(lp),nll=-sum(lp)/len(lp),token_logprobs=lp,token_ids=e['ids'],mask=[0]*e['start']+[1]*len(lp),target_offsets=e['offsets'],target_hash=hashlib.sha256(target.encode()).hexdigest(),prompt_hash=hashlib.sha256(e['prompt'].encode()).hexdigest())
                record=dict(sample_id=row['sample_id'],group_id=row['group_id'],split=row.get('split','dev'),source_kind='natural-derived',model_id=a.model,checkpoint_hash=models[a.model]['checkpoint_hash'],s=v['s'],n=v['n'],scores=scores,margin=scores['plus']['seq_logprob']-scores['minus']['seq_logprob'],status='SCORED')
                f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush()
            print(a.model,'QUARTET_COMPLETE',row['sample_id'],flush=True)
    write(out/'status.json',dict(status='NATURAL_BINDING_DEV_COMPLETE',groups=len(rows),review_kind=p['kind'],torch=torch.__version__))
if __name__=='__main__':main()
