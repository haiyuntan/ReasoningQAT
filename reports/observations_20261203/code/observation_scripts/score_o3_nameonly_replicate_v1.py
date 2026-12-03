"""Four-condition O3 held-out confirm reference scoring under existing runtime/parity gates."""
import argparse,hashlib,json,os,socket
from pathlib import Path
import torch
from transformers import AutoTokenizer
from observe_dev import dense_model
from score_pilot import encode,score,write
ROOT=Path(__file__).resolve().parents[2];OBS=ROOT/'observation_p0_p6'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--model',required=True);a=ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login') and torch.cuda.device_count()==1
    out=a.run/a.model;out.mkdir();protocol=json.loads((a.run/'nameonly_protocol.json').read_text())
    assert hashlib.sha256((a.run/'o3_nameonly_replicate.jsonl').read_bytes()).hexdigest()==protocol['data_sha256']
    original=json.loads((OBS/'manifests/observation_protocol.json').read_text())
    for p,digest in original['code_hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest,p
    assert json.loads(Path(original['parity_gates'][a.model]).read_text())['status']=='PASS'
    checkpoints=json.loads((OBS/'manifests/checkpoints.json').read_text());tok=AutoTokenizer.from_pretrained(checkpoints['P0']['path'],local_files_only=True);model=dense_model(a.model,checkpoints[a.model]);model.requires_grad_(False)
    rows=[json.loads(l) for l in (a.run/'o3_nameonly_replicate.jsonl').read_text().splitlines()]
    fullsource=ROOT/'runs/20261202-220940-518474_o3_replicate_controls_score_v1'/a.model/'scores.jsonl'
    frozen={r['group_id']:r for r in map(json.loads,fullsource.read_text().splitlines()) if r['variant']=='Rplus'}
    with (out/'scores.jsonl').open('w') as f:
        for i,row in enumerate(rows):
            ref=encode(tok,dict(input=row['variants']['Rplus'],tactic=row['tactic']));targetids=ref['ids'][ref['start']:]
            assert frozen[row['group_id']]['prompt_hash']==hashlib.sha256(ref['prompt'].encode()).hexdigest()
            assert frozen[row['group_id']]['target_hash']==hashlib.sha256(row['tactic'].encode()).hexdigest()
            for variant,text in row['variants'].items():
                if variant!='Rnameonly':continue
                e=encode(tok,dict(input=text,tactic=row['tactic']));assert e['ids'][e['start']:]==targetids and len(e['ids'])<=4096
                lp=score(model,e,check=i==0);result=dict(sample_id=row['sample_id'],group_id=row['group_id'],model=a.model,split='expanded_replicate',variant=variant,seq_logprob=sum(lp),nll=-sum(lp)/len(lp),input_tokens=e['start'],target_tokens=len(lp),target_hash=hashlib.sha256(row['tactic'].encode()).hexdigest(),prompt_hash=hashlib.sha256(e['prompt'].encode()).hexdigest())
                f.write(json.dumps(result)+'\n');f.flush()
            print(a.model,'O3_GROUP_COMPLETE',i+1,len(rows),flush=True)
    write(out/'status.json',dict(status='O3_NAMEONLY_REPLICATE_SCORE_COMPLETE',groups=len(rows),variants=1))
if __name__=='__main__':main()
