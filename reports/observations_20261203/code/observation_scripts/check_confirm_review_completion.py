"""Compute-node final completeness gate for repaired full-context AI reviews."""
import json,os,socket
from pathlib import Path

def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    base=Path(__file__).resolve().parents[1]/'expanded_v2/confirm_v1'
    manifest=json.loads((base/'manifest.json').read_text())
    reports=[]
    for batch in manifest['batches']:
        source=[json.loads(l)['sample_id'] for l in (base/'data'/batch['file']).read_text().splitlines()]
        assert len(source)==batch['cases']==len(set(source))
        for who in ['a','b']:
            path=base/'reviews_luna_high_v2'/('reviewer_'+who+'_'+Path(batch['file']).stem+'.json')
            data=json.loads(path.read_text());cases=data['cases']
            assert data['model']=='gpt-6-luna' and data['reasoning_effort']=='high'
            assert data['independent_review'] is True and data['reviewer_kind']=='AI_not_human'
            assert [c['sample_id'] for c in cases]==source, str(path)+': source coverage/order mismatch'
            verified=sum(c.get('full_context_reviewed') is True for c in cases)
            assert data['full_context_reviewed_count']==verified==len(source), str(path)+': incomplete full-context review'
            assert data['review_complete'] is True
            assert all(c['decision'] in ['ELIGIBLE','REJECT','UNCERTAIN'] and c.get('rationale') for c in cases)
            reports.append(dict(file=str(path),verified=verified))
    print(json.dumps(dict(status='DUAL_FULL_CONTEXT_COMPLETENESS_PASS_NOT_SEMANTIC_CERTIFICATION',files=reports)))

if __name__=='__main__':main()
