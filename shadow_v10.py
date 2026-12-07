"""Aggregate Gmail shadow evaluation; no provider calls or decision updates. No private text exported."""
import argparse,json
from collections import Counter
from pathlib import Path
from app import connect
from models_v09 import Embeddings,message_text
from acquire_v09 import verify
from external_v10 import load_local
from research_v10 import infer
from context_nlp import analyze
from decision_pipeline import decide

def shadow(rows,bundle,embed):
    records=[(json.loads(r['data']),json.loads(r['decision'])) for r in rows if r['provider']=='Gmail'];count=Counter();legacy=Counter();context=Counter();candidate=Counter();matrix=Counter()
    for i in range(0,len(records),16):
        batch=records[i:i+16];texts=[message_text(m) for m,d in batch];v=embed.encode(texts);p,ph=infer(bundle,texts,v)
        for (m,d),pr,score in zip(batch,p,ph):
            prior=d.get('context_nlp',{}).get('scam_tier','Not evaluated');legacy[prior]+=1;count['gmail']+=1;new=analyze(m,decide(m));tier=new['scam_tier'];context[tier]+=1
            label=['legitimate','phishing','spam'][pr.argmax()];candidate[label]+=1
            flag=bool(score>=bundle['threshold']);count['research_threshold_crossings']+=flag;matrix[('crossed' if flag else 'not crossed')+' | '+tier]+=1
    return {'counts':dict(count),'stored_security_tiers':dict(legacy),'context_only_tiers':dict(context),'research_top_class':dict(candidate),'threshold_vs_context':dict(matrix),'threshold':bundle['threshold'],'note':'No labels, no measured accuracy. Context-only replay excludes pretrained-only cautions; not a security verdict. No stored changes or provider changes. Model remains advisory.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--embedding-dir',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();verify(a.embedding_dir,'embedding');b,_=load_local(a.run,a.embedding_dir);embed=Embeddings(a.embedding_dir,a.device);db=connect()
    try:result=shadow(db.execute('SELECT * FROM messages').fetchall(),b,embed)
    finally:db.close()
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
