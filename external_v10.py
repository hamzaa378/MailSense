"""Frozen model evaluation on a separately sourced public corpus; never tune on external test."""
import argparse,json
from pathlib import Path
import numpy as np
from acquire_v09 import digest
from train_v09 import load_public
from research_v10 import cached_embeddings,infer,binary_metrics,atomic_json,VERSION

def load_local(run,embed_dir):
    run=Path(run);report=json.loads((run/'report.json').read_text(encoding='utf-8'));path=run/'research_model.joblib'
    if digest(path)!=report['bundle_sha256']:raise ValueError('Bundle hash mismatch')
    # Only use artifacts generated locally by this program; hash detects corruption, not malicious origin.
    import joblib
    b=joblib.load(path)
    if b['schema']!=VERSION or b['embedding_sha256']!=digest(Path(embed_dir)/'model.safetensors'):raise ValueError('Embedding mismatch')
    return b,report

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--run',required=True);p.add_argument('--embedding-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--per-class',type=int,default=3000);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    b,report=load_local(a.run,a.embedding_dir)
    if digest(Path(a.csv))==report['provenance']['dataset_sha256']:raise ValueError('External dataset is identical to training source')
    rows=load_public(a.csv,a.per_class,seed=810);seen=set(b['sample_signatures']);total=len(rows);rows=[r for r in rows if r[2] not in seen];y=np.array([r[1] for r in rows]);
    if set(y)!={0,1,2}:raise ValueError('Need all three classes after overlap screening')
    x=cached_embeddings(rows,a.embedding_dir,out/'cache',a.device);_,prob=infer(b,[r[0] for r in rows],x);result={'sampled':total,'excluded_normalized_prefix_overlap':total-len(rows),'evaluated':len(rows),'test':binary_metrics(y,prob,b['threshold']),'note':'External-source claim depends on supplied provenance; exact normalized prefix overlap screening only. No tuning on this set.'};atomic_json(out/'report.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
