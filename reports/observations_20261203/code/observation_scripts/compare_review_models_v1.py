"""Snapshot matched-sample reviewer agreement, never treating old labels as truth."""
import collections,datetime,json,os,socket,hashlib
from pathlib import Path

def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    root=Path(__file__).resolve().parents[2];base=root/'observation_p0_p6/expanded_v2/confirm_v1'
    out=root/'runs'/('review_model_comparison_'+os.environ['SLURM_JOB_ID']);out.mkdir();(out/'sources').mkdir()
    maps={};snapshots={}
    for era,folder in [('old','reviews'),('luna','reviews_luna_high_v2')]:
        for who in ['a','b']:
            p=base/folder/f'reviewer_{who}_batch01.json';raw=p.read_bytes();d=json.loads(raw);key=era+'_'+who
            (out/'sources'/f'{key}.json').write_bytes(raw)
            rows=d['cases'];assert len({r['sample_id'] for r in rows})==len(rows)
            maps[key]={r['sample_id']:r for r in rows if era=='old' or r.get('full_context_reviewed') is True}
            snapshots[key]=dict(cases=len(rows),sha256=hashlib.sha256(raw).hexdigest(),review_complete=d.get('review_complete'),standard_consistency_audit_complete=d.get('standard_consistency_audit_complete'),declared_model=d.get('model','Inherited default; exact backend unverified'))
    results={};examples=[]
    for who in ['a','b']:
        a=maps['old_'+who];b=maps['luna_'+who];ids=sorted(a.keys()&b.keys());matrix=collections.Counter((a[k]['decision'],b[k]['decision']) for k in ids)
        eligible_old=sum(a[k]['decision']=='ELIGIBLE' for k in ids);eligible_new=sum(b[k]['decision']=='ELIGIBLE' for k in ids)
        results[who]=dict(matched=len(ids),same=sum(a[k]['decision']==b[k]['decision'] for k in ids),old_eligible=eligible_old,luna_eligible=eligible_new,confusion=[dict(old=x,luna=y,count=n) for (x,y),n in sorted(matrix.items())],new_audited=sum(b[k].get('standard_consistency_reviewed') is True for k in ids))
        for k in ids:
            if a[k]['decision']!=b[k]['decision']:
                examples.append(dict(reviewer=who,sample_id=k,old_decision=a[k]['decision'],luna_decision=b[k]['decision'],old_rationale=a[k].get('rationale'),luna_rationale=b[k].get('rationale'),luna_standard_consistency_reviewed=b[k].get('standard_consistency_reviewed',False)))
    common=sorted(set.intersection(*(set(v) for v in maps.values())))
    joint=collections.Counter()
    for k in common:
        old=all(maps['old_'+w][k]['decision']=='ELIGIBLE' for w in ['a','b'])
        new=all(maps['luna_'+w][k]['decision']=='ELIGIBLE' for w in ['a','b'])
        joint[(old,new)]+=1
    result=dict(status='PROVISIONAL_MATCHED_LABEL_COMPARISON_NOT_MODEL_ACCURACY',job_id=os.environ['SLURM_JOB_ID'],time=datetime.datetime.now().astimezone().isoformat(),snapshots=snapshots,per_reviewer=results,common_four_way_cases=len(common),dual_eligibility_confusion=[dict(old_dual=x,luna_dual=y,count=n) for (x,y),n in sorted(joint.items())],limits=['Old reviews are partial and exact default backend unverified, not ground truth','New labels still undergoing standard consistency repair; snapshot only','No semantic gold labels or matched transform/token pass audit in this comparison','No reliable billing/token timing evidence; no measured cost or speed ratio claimed'])
    (out/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));(out/'disagreements.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2))
    lines=['# 新旧审阅：共同样本暂定对比','','旧审阅非标准答案；新审阅仍在口径复核。','', '| 审阅者 | 共同样本 | 相同标签 | 旧批准 | Luna批准 |','|---|---:|---:|---:|---:|']
    for w,r in results.items():lines.append(f"| {w.upper()} | {r['matched']} | {r['same']} | {r['old_eligible']} | {r['luna_eligible']} |")
    lines+=['','限制：这是标签一致性，不是正确率或模型优劣；尚无可靠费用/速度测量。所有源JSON快照已保存。']
    (out/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(dict(output=str(out),**result),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
