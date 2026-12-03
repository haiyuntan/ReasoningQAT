"""Exploratory P0-only common-support audit; fixed bins, no W2 selection."""
import bisect,collections,hashlib,json,os,socket
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CONTROL=ROOT/'runs/20261202-152113-513965_lemma_selection_dev_score_v1'
BIND=ROOT/'runs/20261128-172506-157510_expanded_binding_v2'
BINS={'input_tokens':[768,1024,1536,2048,3072], 'target_tokens':[8,16,32,64,128], 'p0_margin_per_token':[0,.125,.5,1,2]}
def read(p):return [json.loads(l) for l in p.read_text().splitlines()]
def mean(xs):return sum(xs)/len(xs)
def main():
 assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
 out=Path(os.environ['REALPROVER_RUN_DIR']);controls=read(CONTROL/'accepted_controls.jsonl');cs=read(CONTROL/'P0_scores.jsonl');br=read(BIND/'binding_quartets.jsonl');bs=read(BIND/'P0/scores.jsonl')
 assert len(cs)==len(controls)*2
 cmap=collections.defaultdict(list);bmap=collections.defaultdict(list)
 for r in cs:cmap[r['sample_id']].append(r)
 for r in bs:bmap[r['sample_id']].append(r)
 cr=[];bn=[]
 for r in controls:
  ss=cmap[r['sample_id']];assert len(ss)==2 and {s['variant'] for s in ss}=={'original','permuted'}
  cr.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],family=r['family'],input_tokens=mean([s['reference']['input_tokens'] for s in ss]),target_tokens=r['target_tokens'],p0_margin_per_token=mean([s['margin']/s['reference']['target_tokens'] for s in ss]),pair_accuracy=mean([float(s['margin']>0) for s in ss])))
 for r in br:
  ss=bmap[r['sample_id']];assert len(ss)==4
  margins=[];inputs=[];targets=[]
  for s in ss:
   v=next(v for v in r['variants'] if v['s']==s['s'] and v['n']==s['n']);correct=v['correct_candidate'];other='minus' if correct=='plus' else 'plus'
   a=s['scores'][correct];b=s['scores'][other];nt=len(a['token_logprobs']);assert nt==len(b['token_logprobs'])
   margins.append((a['seq_logprob']-b['seq_logprob'])/nt);targets.append(nt);inputs.append(len(a['token_ids'])-nt)
  bn.append(dict(sample_id=r['sample_id'],group_id=r['group_id'],family=r['candidates']['plus'].split()[0],input_tokens=mean(inputs),target_tokens=mean(targets),p0_margin_per_token=mean(margins),pair_accuracy=mean([float(x>0) for x in margins])))
 def cell(r):return (r['family'],)+tuple(bisect.bisect_left(edges,r[k]) for k,edges in BINS.items())
 bc=collections.defaultdict(list)
 for r in bn:bc[cell(r)].append(r)
 for v in bc.values():v.sort(key=lambda r:r['group_id'])
 matches=[];unmatched=[]
 for r in sorted(cr,key=lambda r:r['group_id']):
  candidates=bc[cell(r)]
  # No within/across-task reuse of the same mathematical group.
  options=[b for b in candidates if b['group_id']!=r['group_id'] and all(b['group_id']!=p['binding']['group_id'] and b['group_id']!=p['control']['group_id'] and r['group_id']!=p['binding']['group_id'] for p in matches)]
  if options:matches.append(dict(control=r,binding=options[0],cell=cell(r)))
  else:unmatched.append(dict(control=r,cell=cell(r),reason='NO_UNUSED_DISTINCT_GROUP_IN_FIXED_CELL'))
 sources=[CONTROL/'accepted_controls.jsonl',CONTROL/'P0_scores.jsonl',BIND/'binding_quartets.jsonl',BIND/'P0/scores.jsonl',Path(__file__)]
 result=dict(status='COMMON_SUPPORT_AUDIT_COMPLETE',analysis='Posthoc exploratory development feasibility; no W2 outcomes read',bins=BINS,bin_rule='upper-inclusive cutpoints; exact tactic family; mean group covariates; deterministic group-sorted matching without replacement and no same group across tasks',control_groups=len(cr),binding_groups=len(bn),matched_pairs=len(matches),control_coverage=len(matches)/len(cr),control_p0_pair_accuracy=mean([r['pair_accuracy'] for r in cr]),binding_p0_pair_accuracy=mean([r['pair_accuracy'] for r in bn]),control_family_counts=dict(collections.Counter(r['family'] for r in cr)),binding_family_counts=dict(collections.Counter(r['family'] for r in bn)),matches=matches,unmatched=unmatched,control_covariates=cr,binding_covariates=bn,source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},decision='INSUFFICIENT_DEVELOPMENT_SUPPORT_DO_NOT_LAUNCH_ALL_MODEL_COMPARISON' if len(matches)<40 else 'DEVELOPMENT_SUPPORT_REQUIRES_PRECISION_AND_CONFOUND_REVIEW',limits=['40 is an operational feasibility flag, not an inferential sample size or power guarantee','Fixed binning documented after P0 scoring but before this analysis and before any W2 control scoring; not preregistered','Same source and covariate matching do not remove mathematical task confounding','Presentation-averaged pair accuracy only; not four-condition robust accuracy','Do not enlarge bins after inspecting outcomes to manufacture support'])
 (out/'common_support_results.json').write_text(json.dumps(result,indent=2))
 report=f"# Lemma-selection comparator development feasibility\n\nControl groups: {len(cr)}; O1 development groups: {len(bn)}.\n\nP0 presentation-averaged pair accuracy: control {result['control_p0_pair_accuracy']:.4f}; binding {result['binding_p0_pair_accuracy']:.4f}. These are descriptive unadjusted task results, not a specificity comparison.\n\nFixed-cell matching with distinct groups: {len(matches)} pairs ({result['control_coverage']:.1%} control coverage).\n\nDecision: {result['decision']}.\n\nNo W2 model scores were read or generated for these controls. No binding-specificity or equivalence claim is supported. Preserve exclusions; do not relax foil validity or matching to reach a target count. Future expansion must freeze a new source/rank budget and matched estimand before new scores.\n"
 (out/'common_support_report.md').write_text(report);(out/'status.json').write_text(json.dumps(dict(status=result['status'],matched_pairs=len(matches),decision=result['decision']),indent=2));(ROOT/'runs/latest-lemma-common-support.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2));print(report,flush=True)
if __name__=='__main__':main()
