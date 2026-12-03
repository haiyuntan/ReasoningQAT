"""Read-only pilot diagnosis: backend/weight identity/BF16 arithmetic."""
import argparse,gc,json,os,socket,sys,types
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from score_pilot import encode,score,load_model,write
from observe_dev import native_model
OBS=Path(__file__).resolve().parents[1];ROOT=OBS.parent
def main():
    a=argparse.ArgumentParser();a.add_argument('--output',type=Path,required=True);args=a.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login') and torch.cuda.device_count()==1
    m=json.loads((OBS/'manifests/checkpoints.json').read_text());tok=AutoTokenizer.from_pretrained(m['P0']['path'],local_files_only=True)
    rows=[json.loads(x) for x in (OBS/'data/pilot/samples.jsonl').read_text().splitlines()]
    enc=[encode(tok,r) for r in rows];ordered=sorted(range(len(enc)),key=lambda i:len(enc[i]['ids']));chosen=ordered[:16]+ordered[-16:]
    record=dict(environment=dict(torch=torch.__version__),models={})
    # Cross-environment P0 control: compare to already-completed train-env pilot.
    old=ROOT/'runs/20261127-135838-510474_observation_pilot/P0-reference.jsonl'
    refs={r['sample_id']:r for r in map(json.loads,old.read_text().splitlines())}
    model=load_model(m['P0']['path']);diff=[]
    for i in chosen:
        e=enc[i];r=refs[rows[i]['sample_id']]
        assert e['ids']==r['token_ids'] and [0]*e['start']+[1]*(len(e['ids'])-e['start'])==r['target_mask']
        lp=score(model,e);diff.extend(abs(a-b) for a,b in zip(lp,r['token_logprobs']))
    record['P0_cross_environment_p95']=float(np.quantile(diff,.95))
    del model;gc.collect();torch.cuda.empty_cache()
    name='P1';entry=m[name];model=native_model(name,entry);model.requires_grad_(False)
    native={i:score(model,enc[i]) for i in chosen}
    record['P1_loaded_attention']=str(model.config._attn_implementation)
    model.config._attn_implementation='eager'
    eager={i:score(model,enc[i]) for i in chosen}
    index=json.loads((Path(entry['path'])/'model.safetensors.index.json').read_text())['weight_map']
    checks=[]
    for n,mod in model.named_modules():
        if hasattr(mod,'qweight') and hasattr(mod,'scales'):
            key=n+'.weight'
            with safe_open(str(Path(entry['path'])/index[key]),framework='pt',device='cpu') as f:
                weight=f.get_tensor(key)
            got=mod.dequantize_weight().t().contiguous().cpu()
            checks.append(dict(name=n,weight_equal=torch.equal(got,weight),max_abs=float((got.float()-weight.float()).abs().max())))
            def fused(self,x,out_shape):
                w=self.dequantize_weight(num_itr=self.g_idx.shape[0]//x.shape[-1]).to(x.dtype).t().contiguous()
                return F.linear(x,w,self.bias).reshape(out_shape)
            mod._forward=types.MethodType(fused,mod)
    fused={i:score(model,enc[i]) for i in chosen}
    del model;gc.collect();torch.cuda.empty_cache()
    model=load_model(entry['path']);dense={i:score(model,enc[i]) for i in chosen}
    result=dict(weight_checks=checks)
    for label,vs in [('native_default',native),('native_eager',eager),('same_weight_fused_bias',fused)]:
        errors=[abs(a-b) for i in chosen for a,b in zip(vs[i],dense[i])]
        result[label]=dict(token_absdiff_p95=float(np.quantile(errors,.95)),max=float(max(errors)))
    record['models']['P1']=result
    write(out/'diagnosis.json',record)
    print(json.dumps({k:v for k,v in result.items() if k!='weight_checks'}),flush=True)
if __name__=='__main__':main()
