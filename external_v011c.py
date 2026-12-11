"""Frozen binary Spanish evaluation with full reference overlap screening; no threshold tuning."""
import argparse,json
from pathlib import Path
import numpy as np
from external_v011a import prepare
from external_v10 import load_local
from research_v10 import cached_embeddings,infer,atomic_json,binary_metrics
from refine_v011c import predict_refined,VERSION
from acquire_v09 import digest

def load_refined(folder,base_report):
    import joblib
    p=Path(folder);r=json.loads((p/'report.json').read_text(encoding='utf-8'));f=p/'refinement.joblib'
    if digest(f)!=r['bundle_sha256'] or r['baseline_sha256']!=base_report['bundle_sha256']:raise ValueError('Refinement provenance mismatch')
    b=joblib.load(f)
    if b['schema']!=VERSION or b['baseline_sha256']!=r['baseline_sha256'] or b['embedding_sha256']!=base_report['provenance']['embedding_sha256']:raise ValueError('Refinement identity mismatch')
    return b

def evaluate(rows,base,emb,ref=None):
    y=np.array([{'legitimate':0,'phishing':1}[r['label']] for r in rows]);texts=[r['text'] for r in rows]
    if set(y)!={0,1}:raise ValueError('Need both Spanish classes')
    _,p=infer(base,texts,emb);result={'baseline':binary_metrics(y,p,base['threshold'])}
    if ref is not None:result['refinement']=binary_metrics(y,predict_refined(ref,base,texts,emb),ref['threshold'])
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--reference',required=True);p.add_argument('--baseline',required=True);p.add_argument('--refinement');p.add_argument('--embedding-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);base,report=load_local(a.baseline,a.embedding_dir)
    if digest(Path(a.reference))!=report['provenance']['dataset_sha256']:raise ValueError('Reference corpus mismatch')
    ref=load_refined(a.refinement,report) if a.refinement else None;screen=out/'screen';prepare(a.csv,a.reference,screen);rows=json.loads((screen/'screened.json').read_text(encoding='utf-8'));audit=json.loads((screen/'report.json').read_text(encoding='utf-8'));x=cached_embeddings([(r['text'],{'legitimate':0,'phishing':1}[r['label']]) for r in rows],a.embedding_dir,out/'embedding_cache',a.device)
    result={'source':'SpaPhish v5, DOI 10.17632/hz2d6gz7pc.5, CC BY 4.0','evaluated':len(rows),'screening':audit,'metrics':evaluate(rows,base,x,ref),'note':'Frozen external candidate evaluation; exact overlap screened, near-duplicate independence not proven. No spam class, no tuning, no deployment approval.'};atomic_json(out/'report.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
