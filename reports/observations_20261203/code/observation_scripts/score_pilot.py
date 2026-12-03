"""Forward-only P0/P4 pilot. No verifier, retrieval, generation, or training."""
import argparse, gc, hashlib, json, os, platform, socket, sys, threading, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OBS=Path(__file__).resolve().parents[1]; ROOT=OBS.parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(p)
def template(tok,text):
    prompt=tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True)
    assert text in prompt,'Native chat template altered raw user content'
    return prompt
def encode(tok,row):
    prompt=template(tok,row['input']); target=row['tactic']
    prefix=tok(prompt,add_special_tokens=False)['input_ids']
    encoded=tok(prompt+target,add_special_tokens=False,return_offsets_mapping=True)
    ids=encoded['input_ids']; start=len(prefix)
    assert ids[:start]==prefix and len(ids)>start,'Unstable joint target boundary'
    assert all(a>=len(prompt) and b>len(prompt) for a,b in encoded['offset_mapping'][start:]),'Target boundary overlap'
    return dict(ids=ids,start=start,offsets=encoded['offset_mapping'][start:],prompt=prompt,target=target)
@torch.inference_mode()
def score(model,e,check=False):
    ids=torch.tensor([e['ids']],device='cuda'); start=e['start']
    output=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
    logits=output.logits[0,start-1:-1].float()
    gold=ids[0,start:]
    logp=logits.gather(-1,gold[:,None]).squeeze(-1)-torch.logsumexp(logits,dim=-1)
    assert torch.isfinite(logp).all()
    if check:
        expected=-torch.nn.functional.cross_entropy(logits,gold,reduction='none')
        assert torch.allclose(logp,expected,atol=1e-5,rtol=1e-5),'Shift/gather/logsumexp QA failed'
        # Independent whole-sequence CE with explicit -100 mask verifies shift.
        labels=ids.clone(); labels[:,:start]=-100
        loss=torch.nn.functional.cross_entropy(output.logits[:,:-1].float().reshape(-1,output.logits.shape[-1]),labels[:,1:].reshape(-1),ignore_index=-100)
        assert abs(float(loss)+float(logp.mean()))<2e-5,'Masked whole sequence loss disagrees'
    result=logp.cpu().tolist()
    del output,logits,ids,logp
    return result
def load_model(path):
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='eager',local_files_only=True).cuda().eval()
    model.requires_grad_(False)
    return model
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.manual_seed(1701)
    models=json.loads((OBS/'manifests/checkpoints.json').read_text())
    for name in ['P0','P4']: assert models[name]['status']=='PASS_ASSET_AUDIT_NUMERICAL_PARITY_PENDING',name
    rows=[json.loads(l) for l in (OBS/'data/pilot/samples.jsonl').read_text().splitlines()]
    tok=AutoTokenizer.from_pretrained(models['P0']['path'],local_files_only=True)
    config=dict(stage='G2_P0_P4_PILOT_ONLY',models=['P0','P4'],max_total_tokens=4096,batch_size=1,target_eos=False,target_stop=False,prompt='raw input as unchanged user content; native Qwen chat template',dtype='bfloat16',attention='eager',sum_normalization='float32 logsumexp; reference target only',job_id=os.environ['SLURM_JOB_ID'],host=socket.gethostname(),device=torch.cuda.get_device_name(0),torch=torch.__version__,python=platform.python_version(),data_sha256=sha(OBS/'data/pilot/samples.jsonl'),checkpoint_manifest_sha256=sha(OBS/'manifests/checkpoints.json'),script_sha256=sha(Path(__file__)),sop_sha256=sha(ROOT/'REALProver_P0-P6_Observation_Only_SOP.md'),started=time.time())
    write(out/'config.json',config)
    sys.path.insert(0,str(ROOT/'cluster'))
    from memory_telemetry import append
    def telemetry():
        while True:
            try: append(out/'memory-telemetry.jsonl',[os.getpid()],'observation-pilot')
            except OSError: pass
            time.sleep(15)
    threading.Thread(target=telemetry,daemon=True).start()
    enc=[];excluded=[]
    for row in rows:
        try:
            e=encode(tok,row)
            if len(e['ids'])>4096: excluded.append(dict(sample_id=row['sample_id'],status='EXCLUDED_COMMON_LENGTH',tokens=len(e['ids'])));continue
            enc.append((row,e))
        except AssertionError as exc:
            excluded.append(dict(sample_id=row['sample_id'],status='BLOCKED_BOUNDARY',reason=str(exc)))
    write(out/'excluded.json',excluded)
    assert len(enc)>=32,'Need 32 eligible pilot prompts; no fallback truncation'
    ordered=sorted(range(len(enc)),key=lambda i:len(enc[i][1]['ids']))
    parity_ids=ordered[:16]+ordered[-16:]
    write(out/'parity_selection.json',dict(short=[enc[i][0]['sample_id'] for i in parity_ids[:16]],long=[enc[i][0]['sample_id'] for i in parity_ids[16:]],candidate_note='reference vs next pilot reference tactic; no semantic correctness label'))
    scores={}; noise=[]; candidate_dense={}
    for name in ['P0','P4']:
        print('LOAD',name,flush=True);model=load_model(models[name]['path']);scores[name]={}
        with (out/f'{name}-reference.jsonl').open('w') as f:
            for i,(row,e) in enumerate(enc):
                lp=score(model,e,check=i==0);scores[name][row['sample_id']]=lp
                record={k:row[k] for k in ['sample_id','group_id','family','source_kind','split','prompt_format']}
                record.update(model_id=name,checkpoint_hash=models[name]['checkpoint_hash'],probe='O0-pilot',variant='original',target_hash=hashlib.sha256(e['target'].encode()).hexdigest(),prompt_hash=hashlib.sha256(e['prompt'].encode()).hexdigest(),input_tokens=e['start'],target_tokens=len(lp),seq_logprob=sum(lp),nll=-sum(lp)/len(lp),span_scores=None,span_status='PENDING_SPAN_QA',status='SCORED',failure_type=None,token_ids=e['ids'],target_mask=[0]*e['start']+[1]*len(lp),target_offsets=e['offsets'],token_logprobs=lp)
                f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush()
                if name=='P0' and i in parity_ids:
                    again=score(model,e);noise.extend(abs(a-b) for a,b in zip(lp,again))
                if name=='P4' and i in parity_ids:
                    foil=dict(row,tactic=enc[(i+1)%len(enc)][0]['tactic'])
                    fe=encode(tok,foil)
                    assert len(fe['ids'])<=4096,'foil length exceeds shared cutoff'
                    candidate_dense[i]=score(model,fe)
                print('SCORED',name,i+1,'/',len(enc),flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    # Native fake-quant model and dense model are never resident together.
    sys.path.insert(0,str(ROOT/'research/adapters'))
    from common import install_vendor
    install_vendor()
    from quantize.int_linear_fake import load_quantized_model,cast_qat_dtype
    from quantize.utils import set_quant_state
    model,_=load_quantized_model(models['P4']['native'],2,128,replace=True,strict=True,use_flash_attn=False,device='cpu')
    set_quant_state(model,True);model=cast_qat_dtype(model,torch.bfloat16).cuda().eval();model.requires_grad_(False)
    diffs=[];near=[];matches=[];parity=[]
    for i in parity_ids:
        row,e=enc[i];native=score(model,e)
        foil=dict(row,tactic=enc[(i+1)%len(enc)][0]['tactic']);nf=score(model,encode(tok,foil))
        dense=scores['P4'][row['sample_id']];df=candidate_dense[i]
        errors=[abs(a-b) for a,b in zip(native,dense)]+[abs(a-b) for a,b in zip(nf,df)]
        margin_native=sum(native)-sum(nf);margin_dense=sum(dense)-sum(df)
        is_near=abs(margin_native)<=1e-4 or abs(margin_dense)<=1e-4
        same=np.sign(margin_native)==np.sign(margin_dense)
        if is_near:near.append(row['sample_id'])
        else: matches.append(bool(same))
        diffs.extend(errors)
        parity.append(dict(model_id='P4',sample_id=row['sample_id'],total_tokens=len(e['ids']),token_absdiff_p95=float(np.quantile(errors,.95)),margin_native=margin_native,margin_dense=margin_dense,sign_match=bool(same),near_zero=is_near))
    with (out/'parity.jsonl').open('w') as f:
        for r in parity:f.write(json.dumps(r)+'\n')
    result=dict(stage='PILOT_COMPLETE_NOT_CONFIRM',eligible=len(enc),excluded=len(excluded),P0_repeat_absdiff_p95=float(np.quantile(noise,.95)),P4_native_dense_token_absdiff_p95=float(np.quantile(diffs,.95)),P4_pair_margin_sign_agreement=float(np.mean(matches)) if matches else None,near_zero_groups=len(near),two_length_strata=16,thresholds=dict(token_absdiff_p95=.02,margin_sign_agreement=.99,near_zero_margin=1e-4),next='Review G1 sample QA, then freeze dev/confirm protocol; O1 dual semantic review pending',elapsed_seconds=time.time()-config['started'])
    result['parity_status']='PASS' if result['P4_native_dense_token_absdiff_p95']<=.02 and matches and min(matches) else 'BLOCKED'
    result['pilot_macro_nll']={k:float(np.mean([-np.mean(v) for v in vs.values()])) for k,vs in scores.items()}
    write(out/'pilot_summary.json',result)
    print(json.dumps(result),flush=True)
    assert result['parity_status']=='PASS','P4 parity failed: no confirm scoring authorized'
if __name__=='__main__':main()
