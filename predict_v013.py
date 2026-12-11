"""Explicit local advisory prediction; no Gmail access, scheduling or writes to mailbox."""
import argparse,json,datetime as dt
from pathlib import Path
# Apply the tested CPU profile before importing ML libraries on standalone execution.
if __name__=='__main__':
    import os
    from cpu_v013 import configure,restrict_affinity,windows_background_priority
    available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    n,_=configure('background',min(2,available));restrict_affinity(n)
    if os.name=='nt':windows_background_priority()
    import torch
    torch.set_num_threads(n);torch.set_num_interop_threads(1)
    if torch.cuda.is_available():raise RuntimeError('CPU-only guard failed')
import numpy as np
from acquire_v09 import digest,verify
from models_v09 import Embeddings
from research_v013 import VERSION,explain,PARENTS
from research_v012 import probability,structural
from context_v013 import extract
from english_seed_v013 import seeds

def predict(bundle,security,row,x,anchor=None,complete=True):
    context=extract(row['subject'],row['body'],anchor,complete)
    if not complete:return {'status':'incomplete; needs review','context':context,'topic_suggestions':[],'security':{'status':'insufficient evidence'},'production_ready':False}
    topics=[explain(bundle,row,x,'topic',l) for l in bundle['heads']['topic']];priority=[explain(bundle,row,x,'importance',l) for l in bundle['heads']['importance']];topics.sort(key=lambda r:-r['probability']);priority.sort(key=lambda r:-r['probability']);suggestions=[r['label'] for r in topics if r['suggested']];parents=[p for p,ls in PARENTS.items() if any(l in suggestions for l in ls)]
    sec={};text=row['text']
    for axis,h in security.get('heads',{}).items():
        xx=np.asarray(x).reshape(1,-1);z=xx if h['kind']=='semantic' else np.hstack([xx,structural(text).reshape(1,-1)*.05]);q=float(probability(h['model'],z)[0]);sec[axis]={'score':q,'policy_candidate':q>=h['threshold'],'threshold':h['threshold'],'advisory_only':True}
    # Topic promotion and corpus spam are different evidence. Never assert consent from either score.
    return {'status':'advisory only','topic_suggestions':suggestions,'parent_suggestions':parents,'topic_evidence':topics,'importance_suggestion':priority[0]['label'] if priority else 'Unknown','importance_evidence':priority,'context':context,'security':sec,'promotion_vs_spam':{'promotion_topic':'Promotions' in suggestions,'spam_model_candidate':sec.get('spam',{}).get('policy_candidate'),'consent':'unknown; cannot infer wanted/unwanted marketing from content alone'},'production_ready':False}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--embedding-dir',required=True);src=p.add_mutually_exclusive_group(required=True);src.add_argument('--message-json');src.add_argument('--demo',action='store_true');a=p.parse_args();r=Path(a.run);report=json.loads((r/'report.json').read_text(encoding='utf-8'));verify(a.embedding_dir,'embedding');eh=digest(Path(a.embedding_dir)/'model.safetensors')
    import joblib
    def load(name,h):
        path=r/name
        if digest(path)!=h:raise ValueError('Bundle integrity failure')
        b=joblib.load(path) # Only trusted locally generated bundles.
        if b['schema']!=VERSION or b['encoder_sha256']!=eh:raise ValueError('Bundle identity mismatch')
        return b
    b=load('english_topics.joblib',report['topic_priority']['bundle_sha256']);sr=report.get('english_security',{});sec=load('english_security.joblib',sr['bundle_sha256']) if sr.get('bundle_sha256') else {}
    if a.demo:row={'subject':'Course registration reminder','body':'Please submit your elective course registration by 15 March 2027 at 17:00.','complete':True}
    else:row=json.loads(Path(a.message_json).read_text(encoding='utf-8'))
    if not isinstance(row.get('subject'),str) or not isinstance(row.get('body'),str):raise ValueError('Expected subject and body strings')
    row['subject']=row['subject'][:1000];row['body']=row['body'][:10000];row['text']=(row['subject']+'\n'+row['body']).strip()[:10000];anchor=dt.date.fromisoformat(row['anchor_date']) if row.get('anchor_date') else None
    emb=Embeddings(a.embedding_dir,'cpu');x=emb.encode([row['text']])[0]
    print(json.dumps(predict(b,sec,row,x,anchor,row.get('complete') is True),indent=2))
if __name__=='__main__':main()
