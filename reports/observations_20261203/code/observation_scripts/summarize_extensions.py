"""Dev diagnostic report, including missing evidence and unsupported claims."""
import argparse,csv,json,os,socket
from pathlib import Path
import numpy as np
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);args=ap.parse_args();out=args.run
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    audit=json.loads((out/'extension_audit.json').read_text());data={};failures={}
    for name in [f'P{i}' for i in range(7)]:
        status=json.loads((out/name/'status.json').read_text())
        if status['status']!='DEV_DIAGNOSTIC_COMPLETE':failures[name]=status;continue
        data[name]={(r['sample_id'],r['variant']):r for r in map(json.loads,(out/name/'scores.jsonl').read_text().splitlines())}
    metrics=[]
    if 'P0' in data:
        for n,rows in data.items():
            assert set(rows)==set(data['P0'])
            for variant in ['Rminus','Rperm']:
                keys=[k for k in rows if k[1]==variant]
                if not keys:continue
                assert len({rows[k]['group_id'] for k in keys})==len(keys)
                vs=np.array([rows[k]['gain_original_minus_variant']-data['P0'][k]['gain_original_minus_variant'] for k in keys]);rng=np.random.default_rng(1703);idx=rng.integers(0,len(vs),(10000,len(vs)));ci=np.quantile(vs[idx].mean(1),[.025,.975])
                metrics.append(dict(model=n,variant=variant,groups=len(keys),original_macro_nll=float(np.mean([rows[k]['original_nll'] for k in keys])),variant_macro_nll=float(np.mean([rows[k]['nll'] for k in keys])),original_minus_variant_logprob=float(np.mean([rows[k]['gain_original_minus_variant'] for k in keys])),delta_gain_vs_P0=float(np.mean(vs)),ci95=ci.tolist(),status='EXPLORATORY_DEV_NOT_CONFIRM'))
    result=dict(status='DEV_EXTENSIONS_COMPLETE_WITH_GATES_PENDING',audit=audit,O3=metrics,failures=failures,limits=['Span lexical categories and restricted AST are descriptive dev observations, not newly confirmed effects','Local/global span contrasts need common-support analysis; unadjusted differences cannot establish semantic specificity','Rctrl unrelatedness is not audited: main O3 evidence gain G is NA','Binding packet has no correctness labels, foil, or synthetic substitute; independent dual semantic review required','No new confirm data forwarded; O0 confirm and replication assets remain unchanged'])
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    if metrics:
        with (out/'retrieval_dev_summary.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cats=list(audit['spans']);fig,ax=plt.subplots(figsize=(10,4));ys=[audit['spans'][c]['models']['P4']['span_macro_delta'] for c in cats];ax.bar(cats,ys);ax.tick_params(axis='x',rotation=35);ax.set(ylabel='P4-P0 span NLL delta',title='Dev lexical spans; unadjusted, no specificity claim');fig.tight_layout();fig.savefig(out/'dev_span_delta.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,variant in zip(axes,['Rminus','Rperm']):
        rs=[r for r in metrics if r['variant']==variant];ax.errorbar([r['model'] for r in rs],[r['delta_gain_vs_P0'] for r in rs],yerr=[[r['delta_gain_vs_P0']-r['ci95'][0] for r in rs],[r['ci95'][1]-r['delta_gain_vs_P0'] for r in rs]],fmt='o',capsize=3);ax.axhline(0,color='gray');ax.set(title=variant+' dev only',ylabel='Delta (original - variant) logprob vs P0')
    fig.tight_layout();fig.savefig(out/'retrieval_dev.png',dpi=180);plt.close(fig)
    lines=['# 观察实验后续：dev 诊断报告','',f"复用 {audit['samples']} 条原始dev记录完成span/AST分析；新的检索干预覆盖 {audit['O3']['scoring_groups']} 个组。",'',f"AST：{audit['AST']}。这是受限application语法，不是完整Lean AST；未解析样本仍保留O0。",'',f"Span共同支持：{audit['span_matching_support']}。分类原始差异不代表绑定特异性；尚未执行匹配后推断。",'',f"O1已输出 {audit['binding_review_cases']} 条自然候选供独立双审；没有生成或评分未审定的foil。",'','O3仅删除和重排真实检索条目，未构造虚假定理、未开启在线检索；Rctrl尚未验收，主效应G保留NA。','', '所有结果为dev探索，不改写原O0协议，不称为新的confirm结论。','', '## 下一门禁','', '- O1自然反事实：SOP §4.1 要求“先做 eligibility 和语义人工双审”。binding_review_packet.jsonl是待审材料，不是PASS。','- O3主效应：需审定数量/长度/格式匹配且无关的真实条目对照，当前没有自动认定逻辑无关。','- O4：受限AST的深度与长度/节点数共同支持不足时，保留不可识别；不以括号计数代替AST。','- O5/O6保持DEFERRED，不启动训练。']
    (out/'observation_extensions_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=result['status'],groups=audit['O3']['scoring_groups'],failed_models=failures),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
