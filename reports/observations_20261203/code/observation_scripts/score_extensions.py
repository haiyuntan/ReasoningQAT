"""Forward-only O3 dev deletion/order diagnostic, reusing original scores."""
import argparse,hashlib,json,os,socket
from pathlib import Path
import torch
from transformers import AutoTokenizer
from score_pilot import encode,score,write
from observe_dev import dense_model
OBS=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--run',type=Path,required=True);args=ap.parse_args();out=args.run/args.model;out.mkdir()
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login') and torch.cuda.is_available() and torch.cuda.device_count()==1
    protocol=json.loads((args.run/'extension_protocol.json').read_text())
    for path,digest in protocol['code_hashes'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    assert hashlib.sha256((args.run/'retrieval_dev.jsonl').read_bytes()).hexdigest()==protocol['data_sha256']
    original=json.loads((OBS/'manifests/observation_protocol.json').read_text())
    for path,digest in original['code_hashes'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    gate=json.loads(Path(original['parity_gates'][args.model]).read_text());assert gate['status']=='PASS'
    rows=[json.loads(l) for l in (args.run/'retrieval_dev.jsonl').read_text().splitlines()]
    if not rows:write(out/'status.json',dict(status='BLOCKED_FIELD_NO_ELIGIBLE_ROWS'));return
    models=json.loads((OBS/'manifests/checkpoints.json').read_text());tok=AutoTokenizer.from_pretrained(models['P0']['path'],local_files_only=True)
    model=dense_model(args.model,models[args.model]);model.requires_grad_(False)
    with (out/'scores.jsonl').open('w') as f:
        for i,row in enumerate(rows):
            reference=row['reference'][args.model]
            encoded=encode(tok,dict(input=row['original_input'],tactic=row['tactic']))
            assert encoded['ids']==reference['token_ids']
            for variant,text in row['variants'].items():
                e=encode(tok,dict(input=text,tactic=row['tactic']))
                assert len(e['ids'])<=4096 and e['ids'][e['start']:]==reference['token_ids'][reference['input_tokens']:]
                lp=score(model,e,check=i==0 and variant=='Rminus')
                result=dict(model_id=args.model,checkpoint_hash=models[args.model]['checkpoint_hash'],sample_id=row['sample_id'],group_id=row['group_id'],split='dev',source_kind='natural-derived',probe='O3_dev_deletion_reorder_only',variant=variant,lemma=row['lemma'],original_rank=row['original_rank'],target_hash=reference['target_hash'],prompt_hash=hashlib.sha256(e['prompt'].encode()).hexdigest(),input_tokens=e['start'],target_tokens=len(lp),token_ids=e['ids'],target_mask=[0]*e['start']+[1]*len(lp),target_offsets=e['offsets'],token_logprobs=lp,seq_logprob=sum(lp),nll=-sum(lp)/len(lp),original_seq_logprob=reference['seq_logprob'],original_nll=reference['nll'],gain_original_minus_variant=reference['seq_logprob']-sum(lp),status='SCORED',failure_type=None)
                f.write(json.dumps(result,ensure_ascii=False)+'\n');f.flush()
            print(args.model,'O3_DEV',i+1,'/',len(rows),flush=True)
    write(out/'status.json',dict(status='DEV_DIAGNOSTIC_COMPLETE',groups=len(rows),variants=2,torch=torch.__version__,dtype='bfloat16',attention='eager',G=None,G_status='NA_NO_AUDITED_RCTRL',runtime_profile='gptq_torch_unfused_bias' if args.model=='P1' else 'hf_linear'))
if __name__=='__main__':main()
