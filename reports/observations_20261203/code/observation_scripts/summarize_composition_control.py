"""Separate synthetic O4 results; never pooled with natural observations."""
import argparse,json,os,socket
from pathlib import Path
import numpy as np
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();out=a.run
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    data={};failed={}
    for n in [f'P{i}' for i in range(7)]:
        s=json.loads((out/n/'status.json').read_text())
        if s['status']!='SYNTHETIC_CONTROL_COMPLETE':failed[n]=s;continue
        data[n]={phase:{r['group_id']:r for r in map(json.loads,(out/n/(phase+'.jsonl')).read_text().splitlines())} for phase in ['dev','confirm','replicate']}
    results=[]
    if 'P0' in data:
        for phase in ['dev','confirm','replicate']:
            base=data['P0'][phase]
            for n,phases in data.items():
                rows=phases[phase];assert set(rows)==set(base);differences=[];acc={s:[] for s in ['balanced','comb']};ms={s:[] for s in acc};base_ms={s:[] for s in acc};nll={s:[] for s in acc}
                for gid,r in rows.items():
                    for shape in ms:
                        v=r['values'][shape];b=base[gid]['values'][shape]
                        assert v['reference']['token_ids']==b['reference']['token_ids'] and v['foil']['token_ids']==b['foil']['token_ids']
                        m=v['reference']['seq_logprob']-v['foil']['seq_logprob'];mb=b['reference']['seq_logprob']-b['foil']['seq_logprob'];ms[shape].append(m);base_ms[shape].append(mb);acc[shape].append(m>0);nll[shape].append(v['reference']['nll'])
                    differences.append((ms['comb'][-1]-ms['balanced'][-1])-(base_ms['comb'][-1]-base_ms['balanced'][-1]))
                arr=np.array(differences);rng=np.random.default_rng(1703);idx=rng.integers(0,len(arr),(10000,len(arr)));boot=arr[idx].mean(1);mean=float(arr.mean());p=float((1+np.count_nonzero(np.abs(boot-mean)>=abs(mean)))/10001)
                results.append(dict(model=n,phase=phase,source_kind='synthetic-fixture',groups=len(arr),depth_margin_DID=mean,ci95=np.quantile(boot,[.025,.975]).tolist(),p_centered_bootstrap=p,p_conservative_family5=min(1,p*5),practical_threshold=.2,pair_accuracy={s:float(np.mean(acc[s])) for s in acc},ties={s:int(np.count_nonzero(np.array(ms[s])==0)) for s in ms},reference_macro_nll={s:float(np.mean(v)) for s,v in nll.items()},margins={s:float(np.mean(v)) for s,v in ms.items()},P0_low_identifiability={s:float(np.mean(np.array(base_ms[s])>0))<.6 for s in ms},status='SYNTHETIC_CONTROL_ONLY_NOT_NATURAL_MECHANISM_EVIDENCE'))
    output=dict(results=results,failed_models=failed,source_kind='synthetic-fixture',limits=['One conjunction family, existing fixed training seeds, synthetic structural type checking only','No semantic-binding specificity or complete theorem proof conclusion','Natural AST comparison still lacks common support; synthetic results do not resolve that limitation','No human-review gate for natural O1 or Rctrl is waived'])
    (out/'composition_results.json').write_text(json.dumps(output,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,phase in zip(axes,['confirm','replicate']):
        rs=[r for r in results if r['phase']==phase];ax.errorbar([r['model'] for r in rs],[r['depth_margin_DID'] for r in rs],yerr=[[r['depth_margin_DID']-r['ci95'][0] for r in rs],[r['ci95'][1]-r['depth_margin_DID'] for r in rs]],fmt='o',capsize=3);ax.axhline(0,color='gray');ax.set(title=phase+' synthetic only',ylabel='Depth margin difference-in-differences')
    fig.tight_layout();fig.savefig(out/'synthetic_depth.png',dpi=180);plt.close(fig)
    lines=['# 后续观察报告：匹配 span 与独立合成 O4 控制','', '自然数据的匹配span结果在matched_span_results.json/csv；它们是dev观察关联，不是新的确认性结论。','', '合成任务只使用独立nonce命题与假设，balanced/comb两种And.intro树严格匹配目标token数、叶节点数、构造器数和foil叶交换的LCA。结构类型检查不等于Lean认证。','', '| Model | Phase | Groups | Depth margin DID | 95% CI |','|---|---|---:|---:|---|']
    for r in results:lines.append(f"| {r['model']} | {r['phase']} | {r['groups']} | {r['depth_margin_DID']:.6f} | {r['ci95']} |")
    lines.extend(['','自然O1双审和O3无关条目审核材料分别为O1_dual_review.jsonl与O3_control_review.jsonl，accepted初始均为false。不同名字/组不能证明逻辑无关，待审材料不是已通过。','', 'O2依赖O1，O5/O6保持DEFERRED。没有新训练、在线检索、Lean或proof search。'])
    (out/'followup_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(models=list(data),failed=failed)),flush=True)
if __name__=='__main__':main()
