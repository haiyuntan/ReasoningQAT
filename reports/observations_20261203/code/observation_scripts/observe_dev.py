"""Gated, forward-only O0 dev scoring, one model per subprocess."""
import argparse,gc,hashlib,json,os,socket,sys,time,types
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from score_pilot import encode,score,load_model,write
OBS=Path(__file__).resolve().parents[1];ROOT=OBS.parent
def release(model):
    # Caller deletes its own reference; cached allocations freed after collection.
    del model;gc.collect();torch.cuda.empty_cache()
def native_model(name,entry):
    if name in {'P0','P2'}:return load_model(entry['path'])
    sys.path.insert(0,str(ROOT/'research/adapters'))
    from common import install_vendor
    install_vendor()
    if name=='P1':
        from gptqmodel import GPTQModel,BACKEND
        return GPTQModel.load(entry['native'],backend=BACKEND.TORCH,attn_implementation='eager').model.cuda().eval()
    if name=='P5':
        from baseline_ops import portable_packed_class
        from quantize.utils import set_op_by_name
        model=AutoModelForCausalLM.from_pretrained(ROOT/'models/REAL-Prover-v1-bf16',torch_dtype=torch.bfloat16,attn_implementation='eager',local_files_only=True)
        Packed=portable_packed_class()
        for n,mod in list(model.named_modules()):
            if isinstance(mod,torch.nn.Linear) and n.startswith('model.layers.'):
                packed=Packed(2,128,mod.in_features,mod.out_features,mod.bias is not None)
                packed.scales.data=packed.scales.data.float();set_op_by_name(model,n,packed)
        model.load_state_dict(torch.load(Path(entry['native'])/'efficientqat_state.pt',map_location='cpu',weights_only=True),strict=True)
        return model.cuda().eval()
    from quantize.int_linear_fake import load_quantized_model,cast_qat_dtype
    from quantize.utils import set_quant_state
    model,_=load_quantized_model(entry['native'],2,128,replace=True,strict=True,use_flash_attn=False,device='cpu')
    set_quant_state(model,True)
    return cast_qat_dtype(model,torch.bfloat16).cuda().eval()
def dense_model(name,entry):
    model=load_model(entry['path'])
    if name=='P1':
        # Preserve GPTQ TorchQuantLinear's BF16 matmul then in-place bias add.
        # Same audited dequantized weight values; no weight update or save.
        def forward(self,x):
            shape=x.shape[:-1]+(self.out_features,)
            y=torch.matmul(x.reshape(-1,x.shape[-1]),self.weight.t().contiguous()).reshape(shape)
            if self.bias is not None:y.add_(self.bias)
            return y
        count=0
        for n,mod in model.named_modules():
            if isinstance(mod,torch.nn.Linear) and n.startswith('model.layers.'):
                mod.forward=types.MethodType(forward,mod);count+=1
        assert count==196
    return model
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--phase',choices=['dev','confirm','replicate'],default='dev');a=ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    out=a.output;out.mkdir(parents=True,exist_ok=True);name=a.model
    m=json.loads((OBS/'manifests/checkpoints.json').read_text());entry=m[name]
    assert entry['status']=='PASS_ASSET_AUDIT_NUMERICAL_PARITY_PENDING'
    tok=AutoTokenizer.from_pretrained(m['P0']['path'],local_files_only=True)
    pilot=[json.loads(x) for x in (OBS/'data/pilot/samples.jsonl').read_text().splitlines()]
    pe=[(r,encode(tok,r)) for r in pilot]
    pe=[(r,e) for r,e in pe if len(e['ids'])<=4096]
    ordered=sorted(range(len(pe)),key=lambda i:len(pe[i][1]['ids']))
    chosen=ordered[:16]+ordered[-16:];assert len(set(chosen))==32
    natives={};native_foils={}
    if a.phase!='dev':
        protocol=json.loads((OBS/'manifests/observation_protocol.json').read_text())
        assert protocol['status']=='FROZEN'
        assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==protocol['code_hashes'][str(Path(__file__))]
        reference=Path(protocol['parity_gates'][name]);assert json.loads(reference.read_text())['status']=='PASS'
        model=dense_model(name,entry)
        return score_partition(a,model,tok,entry,out,OBS)
    print('NATIVE_PARITY',name,flush=True)
    model=native_model(name,entry);model.requires_grad_(False)
    for j,i in enumerate(chosen):
        r,e=pe[i];natives[i]=score(model,e,check=j==0)
        f=dict(r,tactic=pe[(i+1)%len(pe)][0]['tactic']);fe=encode(tok,f)
        assert len(fe['ids'])<=4096
        native_foils[i]=score(model,fe)
    del model;gc.collect();torch.cuda.empty_cache()
    print('DENSE_PARITY',name,flush=True);model=dense_model(name,entry)
    if name=='P2':
        # AWQ in this experiment is pseudo-quantized nn.Linear, not packed INT2.
        audited=0
        for n,mod in model.named_modules():
            if isinstance(mod,torch.nn.Linear) and n.startswith('model.layers.'):
                groups=mod.weight.detach().reshape(-1,128)
                for idx in torch.linspace(0,len(groups)-1,32).long().tolist():
                    # BF16 -> FP32 is exact and preserves distinct values;
                    # torch 2.2 CUDA unique does not implement BF16.
                    assert groups[idx].float().unique().numel()<=4,'AWQ sampled group exceeds W2 levels'
                audited+=1
        assert audited==196
    errors=[];signs=[];near=0;details=[]
    for i in chosen:
        r,e=pe[i];dense=score(model,e)
        foil=score(model,encode(tok,dict(r,tactic=pe[(i+1)%len(pe)][0]['tactic'])))
        ds=[abs(x-y) for x,y in zip(dense,natives[i])]+[abs(x-y) for x,y in zip(foil,native_foils[i])]
        mn=sum(natives[i])-sum(native_foils[i]);md=sum(dense)-sum(foil)
        nz=abs(mn)<=1e-4 or abs(md)<=1e-4
        if nz:near+=1
        else:signs.append(bool(np.sign(mn)==np.sign(md)))
        errors.extend(ds);details.append(dict(sample_id=r['sample_id'],tokens=len(e['ids']),margin_native=mn,margin_dense=md,near_zero=nz,token_absdiff_p95=float(np.quantile(ds,.95))))
    parity=dict(model_id=name,status='PASS' if float(np.quantile(errors,.95))<=.02 and signs and float(np.mean(signs))>=.99 else 'BLOCKED',token_absdiff_p95=float(np.quantile(errors,.95)),margin_sign_agreement=float(np.mean(signs)) if signs else None,near_zero=near,groups=32,details=details,native_note='AWQ native implementation is already BF16 pseudo-quantized nn.Linear; same checkpoint with W2 level audit, no separate packed conversion' if name=='P2' else 'original native arithmetic versus existing dense export')
    write(out/'parity.json',parity)
    if parity['status']!='PASS':
        write(out/'status.json',dict(status='BLOCKED_NUMERICAL_PARITY',model_id=name));return
    score_partition(a,model,tok,entry,out,OBS)
def score_partition(a,model,tok,entry,out,OBS):
    name=a.model
    manifest=[json.loads(l) for l in (OBS/'manifests/split_manifest.jsonl').read_text().splitlines()]
    selected=[r for r in manifest if r['split']==a.phase]
    rawpath=OBS/'data/raw/train-00000-of-00001.parquet'
    expected=json.loads((OBS/'manifests/data_audit.json').read_text())['source_sha256']
    assert hashlib.sha256(rawpath.read_bytes()).hexdigest()==expected
    raw=pq.read_table(rawpath).to_pylist()
    stats=[];excluded=[]
    with (out/'reference.jsonl').open('w') as f:
        for n,r in enumerate(selected):
            row=dict(r,**raw[r['row_index']]);e=encode(tok,row)
            if len(e['ids'])>4096:
                excluded.append(dict(sample_id=r['sample_id'],reason='COMMON_LENGTH_OVER_4096',tokens=len(e['ids'])));continue
            lp=score(model,e)
            result={k:row[k] for k in ['sample_id','group_id','split','family','prompt_format','source_kind','raw_hash']}
            result.update(model_id=name,checkpoint_hash=entry['checkpoint_hash'],probe='O0-'+a.phase,variant='original',target_hash=hashlib.sha256(e['target'].encode()).hexdigest(),prompt_hash=hashlib.sha256(e['prompt'].encode()).hexdigest(),input_tokens=e['start'],target_tokens=len(lp),seq_logprob=sum(lp),nll=-sum(lp)/len(lp),span_scores=None,span_status='PENDING_SPAN_PARSER_QA',eligibility=True,status='SCORED',failure_type=None,token_logprobs=lp,token_ids=e['ids'],target_mask=[0]*e['start']+[1]*len(lp),target_offsets=e['offsets'])
            f.write(json.dumps(result,ensure_ascii=False)+'\n');f.flush();stats.append(result['nll'])
            if n%50==0:print(a.phase.upper(),name,n+1,'/',len(selected),flush=True)
    write(out/'excluded.json',excluded)
    write(out/'status.json',dict(status=a.phase.upper()+'_COMPLETE',model_id=name,samples=len(stats),excluded=len(excluded),macro_nll=float(np.mean(stats)),torch=torch.__version__,dtype='bfloat16',attention='eager',runtime_profile='gptq_torch_unfused_bias' if name=='P1' else 'hf_linear',job_id=os.environ['SLURM_JOB_ID']))
if __name__=='__main__': main()
