"""Fresh synthetic pilot native/dense QA, then fixed forward-only O4 splits."""
import argparse,gc,hashlib,json,os,socket
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from observe_dev import native_model,dense_model
from score_pilot import encode,score,write
OBS=Path(__file__).resolve().parents[1];ROOT=OBS.parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--model',required=True);a=ap.parse_args();out=a.run/a.model;out.mkdir()
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login') and torch.cuda.device_count()==1
    p=json.loads((a.run/'composition_protocol.json').read_text())
    for source,digest in dict(p['original_code_hashes'],**p['code_hashes']).items():assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest,source
    assert hashlib.sha256((a.run/'composition_fixtures.jsonl').read_bytes()).hexdigest()==p['data_sha256']
    rows=[json.loads(l) for l in (a.run/'composition_fixtures.jsonl').read_text().splitlines()];models=json.loads((OBS/'manifests/checkpoints.json').read_text());tok=AutoTokenizer.from_pretrained(models['P0']['path'],local_files_only=True)
    def evaluate(model,row):
        values={}
        for shape,v in row['variants'].items():
            values[shape]={}
            for candidate,target in v['targets'].items():
                e=encode(tok,dict(input=v['input'],tactic=target));assert len(e['ids'])<=4096
                lp=score(model,e)
                values[shape][candidate]=dict(seq_logprob=sum(lp),nll=-sum(lp)/len(lp),token_logprobs=lp,token_ids=e['ids'],mask=[0]*e['start']+[1]*len(lp),target_offsets=e['offsets'],prompt_hash=hashlib.sha256(e['prompt'].encode()).hexdigest(),target_hash=hashlib.sha256(target.encode()).hexdigest(),target_tokens=len(lp))
        return values
    pilot=[r for r in rows if r['split']=='pilot'];assert len(pilot)==32
    model=native_model(a.model,models[a.model]);model.requires_grad_(False);reference={}
    for i,r in enumerate(pilot):reference[r['group_id']]=evaluate(model,r);print('NATIVE_PILOT',a.model,i+1,flush=True)
    del model;gc.collect();torch.cuda.empty_cache();model=dense_model(a.model,models[a.model]);errors=[];signs=[];all_signs=[];near=0;pilot_rows=[]
    for r in pilot:
        values=evaluate(model,r);native=reference[r['group_id']]
        for shape in values:
            for c in values[shape]:errors.extend(abs(x-y) for x,y in zip(values[shape][c]['token_logprobs'],native[shape][c]['token_logprobs']))
            m=values[shape]['reference']['seq_logprob']-values[shape]['foil']['seq_logprob'];mn=native[shape]['reference']['seq_logprob']-native[shape]['foil']['seq_logprob']
            all_signs.append(bool(np.sign(m)==np.sign(mn)))
            if abs(m)<=1e-4 or abs(mn)<=1e-4:near+=1
            else:signs.append(bool(np.sign(m)==np.sign(mn)))
        pilot_rows.append(dict(group_id=r['group_id'],dense=values,native=native))
    agreement=float(np.mean(signs if signs else all_signs))
    parity=dict(token_absdiff_p95=float(np.quantile(errors,.95)),margin_sign_agreement=agreement,near_zero=near,non_near_pairs=len(signs),all_pair_sign_agreement=float(np.mean(all_signs)))
    parity['status']='PASS' if parity['token_absdiff_p95']<=.02 and agreement>=.99 else 'BLOCKED'
    write(out/'parity.json',parity)
    with (out/'pilot.jsonl').open('w') as f:
        for r in pilot_rows:f.write(json.dumps(r)+'\n')
    if parity['status']!='PASS':write(out/'status.json',dict(status='BLOCKED_PILOT_PARITY'));return
    for split in ['dev','confirm','replicate']:
        selected=[r for r in rows if r['split']==split]
        with (out/(split+'.jsonl')).open('w') as f:
            for i,r in enumerate(selected):
                result=dict(group_id=r['group_id'],split=split,model_id=a.model,checkpoint_hash=models[a.model]['checkpoint_hash'],source_kind='synthetic-fixture',K=r['K'],status='SCORED',values=evaluate(model,r))
                f.write(json.dumps(result)+'\n');f.flush()
                if i%25==0:print(a.model,split,i+1,'/',len(selected),flush=True)
        write(out/'status.json',dict(status='SCORING',completed_split=split,groups=len(selected)))
    write(out/'status.json',dict(status='SYNTHETIC_CONTROL_COMPLETE',budgets=p['budgets'],torch=torch.__version__,profile=p['profile']))
if __name__=='__main__':main()
