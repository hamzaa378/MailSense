"""Explicit offline single-message advisory. No automatic mail or reminder actions."""
import argparse,json,datetime as dt
from pathlib import Path
if __name__=='__main__':
    import os
    from cpu_v014 import configure,restrict_affinity,windows_background_priority
    available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    n,_=configure('background',min(2,available));restrict_affinity(n)
    if os.name=='nt':windows_background_priority()
    import torch
    torch.set_num_threads(n);torch.set_num_interop_threads(1)
    if torch.cuda.is_available():raise RuntimeError('CPU-only guard failed')
import numpy as np
from acquire_v09 import digest,verify
from models_v09 import Embeddings
from predict_v013 import predict
from context_v014 import priority_review,security_review
from research_v014 import predict_head,VERSION

def advisory(topic,bundle,row,x,complete=True):
    base=predict(topic,{},row,x,complete=complete)
    base['priority_review']=priority_review(row['subject'],row['body'],complete)
    # Do not trust sender-supplied Authentication-Results, or claim header authentication here.
    base['offline_security_evidence']=security_review(row['subject'],row['body'],row.get('sender',''),row.get('reply_to','')) if complete else {'status':'incomplete'}
    sec={}
    if complete:
        for name,h in bundle['heads'].items():
            p,ood=predict_head(h,np.asarray(x).reshape(1,-1),[row['text']]);score=float(p[0]);sec[name]={'score':score,'review_candidate':bool(score>=h['threshold']),'strict_research_candidate':bool(score>=h['strict_threshold'] and not ood[0]),'ood_diagnostic':bool(ood[0]),'scope':'target versus corpus ham; not production approval'}
    base['v014_security']=sec;base['production_ready']=False
    return base

def main():
    import joblib
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--v013-run',required=True);p.add_argument('--embedding-dir',required=True);s=p.add_mutually_exclusive_group(required=True);s.add_argument('--demo',action='store_true');s.add_argument('--message-json');a=p.parse_args()
    verify(a.embedding_dir,'embedding');eh=digest(Path(a.embedding_dir)/'model.safetensors')
    def load(run,name,key,version):
        run=Path(run);r=json.loads((run/'report.json').read_text(encoding='utf-8'));expected=r['topic_priority']['bundle_sha256'] if key=='topic' else r['bundle_sha256'];path=run/name
        if digest(path)!=expected:raise ValueError('Local bundle hash mismatch')
        b=joblib.load(path) # trusted local bundles only
        if b['schema']!=version or b['encoder_sha256']!=eh:raise ValueError('Bundle identity mismatch')
        return b
    topic=load(a.v013_run,'english_topics.joblib','topic','v013.1');security=load(a.run,'security_v014.joblib','security',VERSION)
    row={'subject':'Course report','body':'Please upload your lab report by noon tomorrow.','complete':True} if a.demo else json.loads(Path(a.message_json).read_text(encoding='utf-8'))
    if not all(isinstance(row.get(k),str) for k in ('subject','body')):raise ValueError('Expected subject/body strings')
    complete=row.get('complete') is True and len(row['subject'])<=1000 and len(row['body'])<=10000
    row['subject']=row['subject'][:1000];row['body']=row['body'][:10000];row['text']=(row['subject']+'\n'+row['body']).strip()[:10000];complete=complete and len(row['subject']+'\n'+row['body'])<=10000
    x=Embeddings(a.embedding_dir,'cpu').encode([row['text']])[0] if complete else np.zeros(topic['embedding_dimension'],np.float32)
    print(json.dumps(advisory(topic,security,row,x,complete),indent=2))
if __name__=='__main__':main()
