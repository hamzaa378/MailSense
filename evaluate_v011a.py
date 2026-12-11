"""Read-only public corpus overlap audit and verified reuse of v0.10 embeddings."""
import argparse,csv,hashlib,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from acquire_v09 import verify,digest
from train_v09 import load_public,signature
from research_v10 import VERSION,atomic_json,template
import research_v10

def fingerprint(rows,embed,device='cpu',batch=64):
    embed=Path(embed);code=Path(research_v10.__file__)
    return hashlib.sha256((VERSION+device+str(batch)+digest(embed/'PROVENANCE.json')+digest(embed/'model.safetensors')+digest(code)+digest(code.with_name('models_v09.py'))+''.join(hashlib.sha256(r[0].encode()).hexdigest()+str(r[1]) for r in rows)).encode()).hexdigest()

def cache_check(csv_path,embed,run,per_class=10000,device='cpu',batch=64):
    run=Path(run);embed=Path(embed);verify(embed,'embedding');report=json.loads((run/'report.json').read_text(encoding='utf-8'));provenance=report['provenance']
    if digest(Path(csv_path))!=provenance['dataset_sha256'] or digest(embed/'model.safetensors')!=provenance['embedding_sha256'] or provenance['seed']!=610 or provenance.get('source_column'):raise ValueError('v0.10 provenance mismatch or unsupported source mode')
    rows=load_public(csv_path,per_class,seed=610);key=fingerprint(rows,embed,device,batch);root=run/'embedding_cache'/key
    count=0;dimension=None;bad=[]
    for i in range(0,len(rows),batch):
        p=root/f'{i:07d}.npy';h=p.with_suffix('.sha256');n=min(batch,len(rows)-i)
        try:
            if digest(p)!=h.read_text().strip():raise ValueError('hash mismatch')
            v=np.load(p,allow_pickle=False)
            if v.ndim!=2 or len(v)!=n or v.dtype!=np.float32 or not np.isfinite(v).all() or v.shape[1]!=384:raise ValueError('shape or dtype mismatch')
            dimension=v.shape[1];count+=n
        except (OSError,ValueError):bad.append(i)
    return {'status':'VERIFIED REUSABLE' if count==len(rows) else 'INCOMPLETE; no recomputation performed','rows':len(rows),'verified_embeddings':count,'dimension':dimension,'missing_or_invalid_batches':bad,'fingerprint':key,'encoder_revision':json.loads((embed/'PROVENANCE.json').read_text())['revision'],'note':'Same ordered sample, model manifest, code, device and batch; no neural inference or model retraining.'}

def overlap(reference,external):
    # Compare all reference rows, not just the training sample. Same truncation as v0.9/v0.10.
    csv.field_size_limit(20_000_000);prefix=set();exact=set();ref_count=0
    with open(reference,encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f)
        if 'text' not in (rd.fieldnames or []):raise ValueError('Reference requires text')
        for r in rd:
            t=(r['text'] or '')[:10000].strip()
            if not t:continue
            ref_count+=1;prefix.add(signature(t));exact.add(hashlib.sha256(template(t).encode()).hexdigest())
    result=[];counts=Counter();seen={};conflicts=set()
    with open(external,encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f)
        if not {'text','label','source'}<=set(rd.fieldnames or []):raise ValueError('External CSV requires text,label,source; labels must be explicit legitimate/spam/phishing')
        for r in rd:
            counts['input']+=1;t=(r['text'] or '')[:10000].strip();label=r['label'].strip();source=r['source'].strip()
            if label not in ('legitimate','spam','phishing') or not source or len(t)<20:raise ValueError('Invalid external record')
            h=hashlib.sha256(template(t).encode()).hexdigest();sig=signature(t)
            if h in exact or sig in prefix:counts['reference_overlap']+=1;continue
            if h in seen:
                if seen[h]!=label:conflicts.add(h)
                counts['external_duplicate']+=1;continue
            seen[h]=label;result.append({'text':t,'label':label,'source':source,'template_sha256':h})
    counts['conflicting_template_representatives_removed']=sum(r['template_sha256'] in conflicts for r in result)
    result=[r for r in result if r['template_sha256'] not in conflicts]
    return result,{'reference_rows':ref_count,'counts':dict(counts),'retained':len(result),'classes':dict(Counter(r['label'] for r in result)),'sources':dict(Counter(r['source'] for r in result)),'independence_verified':False,'note':'Exact normalized template and normalized-prefix overlap screened against entire reference. Source overlap and unseen near duplicates still possible; require documented independent provenance before treating as external test.'}

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);a=s.add_parser('cache-check');a.add_argument('--csv',required=True);a.add_argument('--embedding-dir',required=True);a.add_argument('--run',required=True);a.add_argument('--output',required=True);a.add_argument('--per-class',type=int,default=10000);a=s.add_parser('overlap');a.add_argument('--reference',required=True);a.add_argument('--external',required=True);a.add_argument('--output',required=True);a=p.parse_args()
    if a.cmd=='cache-check':
        r=cache_check(a.csv,a.embedding_dir,a.run,a.per_class);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,r);print(json.dumps(r,indent=2));return
    rows,r=overlap(a.reference,a.external);out=Path(a.output);out.mkdir(parents=True,exist_ok=True);atomic_json(out/'screened.json',rows);r['reference_sha256']=digest(Path(a.reference));r['external_sha256']=digest(Path(a.external));r['screened_sha256']=digest(out/'screened.json');atomic_json(out/'report.json',r);print(json.dumps(r,indent=2))
if __name__=='__main__':main()
