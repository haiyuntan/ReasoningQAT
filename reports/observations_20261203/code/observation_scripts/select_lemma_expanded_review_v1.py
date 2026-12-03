"""Freeze a coverage-only review budget; never consult candidate model outcomes."""
import bisect,collections,hashlib,json,os,socket
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
 out=Path(os.environ['REALPROVER_RUN_DIR']);source=ROOT/'runs/20261202-152832-766031_lemma_selection_expanded_dev_preparation_v1/lemma_selection_review_packet.jsonl'
 audit=ROOT/'runs/20261202-152440-899973_lemma_common_support_v1/common_support_results.json'
 rows=[json.loads(l) for l in source.read_text().splitlines()];a=json.loads(audit.read_text());bins=a['bins']
 keys=['input_tokens','target_tokens']
 def cell(r):return (r['family'],)+tuple(bisect.bisect_left(bins[k],r[k]) for k in keys)
 support=collections.Counter(cell(r) for r in a['binding_covariates']);buckets=collections.defaultdict(list);excluded=[]
 for i,r in enumerate(rows):
  if support[cell(r)]:buckets[cell(r)].append((i,r))
  else:excluded.append(dict(sample_id=r['sample_id'],reason='NO_O1_FAMILY_INPUT_TARGET_LENGTH_CELL'))
 selected=[];order=sorted(buckets,key=lambda k:(-support[k],k))
 while len(selected)<128 and any(buckets.values()):
  for k in order:
   if buckets[k]:selected.append(buckets[k].pop(0)[1])
   if len(selected)==128:break
 # Preserve original source order for review IDs and stable downstream checks.
 lookup={r['sample_id']:i for i,r in enumerate(rows)};selected.sort(key=lambda r:lookup[r['sample_id']])
 packet=out/'lemma_selection_review_packet.jsonl';packet.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
 report=dict(status='REVIEW_PACKET_FROZEN_NO_FORWARD',candidate_groups=len(rows),max_review_budget=128,selected_groups=len(selected),supported_candidate_groups=sum(support[cell(r)]>0 for r in rows),selection='Round robin supported exact family/input-length/target-length cells; cells ordered by O1 group count then tuple; original source order within cells. No candidate scores or semantic decisions consulted.',bins={k:bins[k] for k in keys},family_counts=dict(collections.Counter(r['family'] for r in selected)),source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,audit,Path(__file__)]},packet_sha256=hashlib.sha256(packet.read_bytes()).hexdigest(),limits=['P0 difficulty support not known until after independent content review and new P0-only scoring','Development selection is posthoc exploratory; no confirm/replicate access','No relaxed source quality or foil validity; strict same-foil dual consensus required'])
 (out/'status.json').write_text(json.dumps(report,indent=2));(out/'exclusions.json').write_text(json.dumps(excluded,indent=2));(ROOT/'runs/latest-lemma-expanded-dev-review-packet.json').write_text(json.dumps(dict(run_directory=str(out),job_id=os.environ['SLURM_JOB_ID']),indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
