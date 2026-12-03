"""Compute-only paired dev summary and compact schema QA packet."""
import argparse,collections,json,os,socket
from pathlib import Path
import numpy as np
OBS=Path(__file__).resolve().parents[1];ROOT=OBS.parent
assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
old=ROOT/'runs/20261127-140404-147338_observation_dev'
paths={n:old/n/'reference.jsonl' for n in ['P0','P3','P4','P5','P6']}
paths['P2']=ROOT/'runs/20261127-145823-014010_observation_dev/P2/reference.jsonl'
data={n:{x['sample_id']:x for x in map(json.loads,p.read_text().splitlines())} for n,p in paths.items()}
base=data['P0'];summary={};rng=np.random.default_rng(1703)
for name,rows in data.items():
    assert set(rows)==set(base)
    grouped=collections.defaultdict(list)
    for k,r in rows.items():
        ref=base[k]
        for field in ['target_hash','prompt_hash','token_ids','target_mask','group_id','target_tokens']:
            assert r[field]==ref[field],(name,k,field)
        assert abs(r['nll']+sum(r['token_logprobs'])/r['target_tokens'])<1e-8
        grouped[r['group_id']].append(r['nll']-ref['nll'])
    sums=np.array([sum(v) for v in grouped.values()]);counts=np.array([len(v) for v in grouped.values()]);boot=[]
    for _ in range(40):
        idx=rng.integers(0,len(sums),size=(250,len(sums)))
        boot.extend((sums[idx].sum(1)/counts[idx].sum(1)).tolist())
    delta=[rows[k]['nll']-base[k]['nll'] for k in rows]
    summary[name]=dict(samples=len(rows),groups=len(grouped),macro_nll=float(np.mean([r['nll'] for r in rows.values()])),token_micro_nll=-sum(r['seq_logprob'] for r in rows.values())/sum(r['target_tokens'] for r in rows.values()),delta_mean=float(np.mean(delta)),delta_median=float(np.median(delta)),delta_p90=float(np.quantile(delta,.9)),delta_p95=float(np.quantile(delta,.95)),group_bootstrap_95ci=np.quantile(boot,[.025,.975]).tolist(),finite=all(np.isfinite(r['token_logprobs']).all() for r in rows.values()),family_counts=dict(collections.Counter(r['family'] for r in rows.values())))
(OBS/'reports/dev_summary.json').write_text(json.dumps(summary,indent=2))
packet=[]
for r in map(json.loads,(OBS/'reports/schema_samples_100.jsonl').read_text().splitlines()):
    packet.append(dict(row=r['row_index'],format=r['prompt_format'],theorem=r['theorem_name'],eligible=r['eligibility'],reason=r['reason'],state_start=r['state'][:140].replace('\n',' | '),target=r['tactic'],retrieval_entries=len(r['retrieval_names'])))
(OBS/'reports/schema_qa_compact_100.json').write_text(json.dumps(packet,ensure_ascii=False,indent=2))
print(json.dumps(summary,indent=2))
