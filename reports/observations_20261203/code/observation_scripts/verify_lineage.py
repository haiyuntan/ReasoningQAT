"""Compare freshly audited hashes to immutable historical preparation receipts."""
import json,os,socket
from pathlib import Path
OBS=Path(__file__).resolve().parents[1];ROOT=OBS.parent
assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
m=json.loads((OBS/'manifests/checkpoints.json').read_text());result={}
for name,entry in m.items():
    if name=='P0':continue
    base=ROOT/'runs/formal_20261031_083503_dynamic/formal'/name
    receipt=json.loads((base/'prepared.json').read_text());checked=[];errors=[]
    for item in receipt['evidence']:
        p=Path(item['path']);got=None
        if '/eval_model/' in str(p):got=entry['files'].get(p.name,{}).get('sha256')
        elif '/native/' in str(p):got=entry.get('native_files',{}).get(p.name,{}).get('sha256')
        elif p.name=='training.json':got=entry.get('training_log_sha256')
        else:continue
        if got!=item['sha256']:errors.append(str(p))
        else:checked.append(str(p))
    result[name]=dict(status='PASS' if not errors else 'BLOCKED',checked=len(checked),mismatches=errors)
(OBS/'manifests/lineage_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
assert all(r['status']=='PASS' for r in result.values())
