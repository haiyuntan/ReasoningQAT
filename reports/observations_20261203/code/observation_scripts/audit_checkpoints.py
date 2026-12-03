"""G0 hash/lineage audit of existing checkpoints; never creates new weights."""
import csv, hashlib, json, os, socket
from pathlib import Path

OBS=Path(__file__).resolve().parents[1]; ROOT=OBS.parent
BATCH=ROOT/'runs/formal_20261031_083503_dynamic/formal'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def load(p): return json.loads(p.read_text())
def main():
    assert os.environ.get('SLURM_JOB_ID') and not socket.gethostname().startswith('login')
    models={}; trainables=[]; cached={}
    def hashed(p):
        st=p.stat(); key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
        if key not in cached: cached[key]=sha(p)
        return cached[key]
    for i in range(7):
        name=f'P{i}'; base=ROOT/'models/REAL-Prover-v1-bf16' if i==0 else BATCH/name/'eval_model'
        entry=dict(model_id=name,path=str(base.resolve()),status='AUDITING',bits=16 if i==0 else 2,group_size=None if i==0 else 128,storage='original-BF16' if i==0 else 'dequantized-BF16',native=None,files={},failures=[])
        try:
            if i==0:
                expected=load(ROOT/'research/manifests/model_revision.json')['files']
            else:
                prepared=load(BATCH/name/'prepared.json')
                expected={Path(e['path']).name:e for e in prepared['evidence'] if '/eval_model/' in e['path']}
                export=load(base/'export.json')
                assert export['bits']==2 and export['group_size']==128
                entry['export']=export
            for p in sorted(base.iterdir()):
                if p.is_file() and p.suffix in {'.json','.safetensors','.pt','.jinja','.txt'}:
                    got=hashed(p); entry['files'][p.name]={'sha256':got,'bytes':p.stat().st_size}
                    if p.name in expected and got!=expected[p.name]['sha256']: entry['failures'].append('HASH_MISMATCH:'+p.name)
            for key in ['tokenizer.json','tokenizer_config.json','vocab.json','merges.txt']:
                if i and entry['files'][key]['sha256']!=models['P0']['files'][key]['sha256']:
                    entry['failures'].append('TOKENIZER_MISMATCH:'+key)
            if i in {1,3,4,5,6}:
                native=BATCH/name/('native' if i==1 else 'train/native')
                entry['native']=str(native.resolve())
                entry['native_files']={p.name:{'sha256':hashed(p),'bytes':p.stat().st_size} for p in sorted(native.iterdir()) if p.is_file()}
                if i in {3,4,5,6}:
                    training=load(BATCH/name/'train/training.json')
                    entry['training_log']=str(BATCH/name/'train/training.json')
                    entry['training_log_sha256']=hashed(BATCH/name/'train/training.json')
                    stage=training.get('stage2',{})
                    entry['objective']=stage.get('objective','block-reconstruction')
                    entry['optimizer_steps']=stage.get('optimizer_steps')
                    names=stage.get('trainable_names')
                    for n in names or ['UNKNOWN: see stage1 block training source/log']:
                        trainables.append({'model_id':name,'trainable':n,'evidence':entry['training_log']})
            if i==2:
                entry['native']='AWQ pseudo-quantized dense checkpoint; no separate packed/native path'
                entry['awq_search_evidence']=str(BATCH/name/'awq_search.pt')
                if not (BATCH/name/'awq_search.pt').exists(): entry['failures'].append('AWQ_SEARCH_MISSING')
            identity=json.dumps(entry['files'],sort_keys=True)
            entry['checkpoint_hash']=hashlib.sha256(identity.encode()).hexdigest()
            entry['status']='PASS_ASSET_AUDIT_NUMERICAL_PARITY_PENDING' if not entry['failures'] else 'BLOCKED'
        except Exception as e:
            entry['status']='BLOCKED'; entry['failures'].append(repr(e))
        models[name]=entry
        print(name,entry['status'],entry['failures'],flush=True)
        (OBS/'manifests/checkpoints.json').write_text(json.dumps(models,indent=2))
    # JSON is also valid YAML 1.2; keep stdlib-only and avoid changing envs.
    (OBS/'manifests/checkpoints.yaml').write_text(json.dumps(models,indent=2))
    with (OBS/'manifests/model_trainables.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['model_id','trainable','evidence']);w.writeheader();w.writerows(trainables)
if __name__=='__main__': main()
