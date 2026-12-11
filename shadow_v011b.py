"""Local advisory-only Gmail comparison. No labels needed, no message text output."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from app import connect,DATA
from acquire_v09 import digest,verify
from models_v09 import Embeddings,message_text,INTENTS,EXAMPLES
from research_v011b import VERSION,predict
from context_nlp import analyze
from decision_pipeline import decide
from research_v10 import atomic_json

def load_local(run,embedding):
    run=Path(run);report=json.loads((run/'report.json').read_text(encoding='utf-8'));path=run/'topic_models.joblib'
    if report['schema']!=VERSION or digest(path)!=report['bundle_sha256'] or report['embedding_sha256']!=digest(Path(embedding)/'model.safetensors'):raise ValueError('Model provenance mismatch')
    import joblib
    # Only locally trained, trusted files. Hash is not authentication.
    b=joblib.load(path)
    if b['schema']!=VERSION or b['embedding_sha256']!=report['embedding_sha256']:raise ValueError('Bundle identity mismatch')
    return b

def prototype(embed):
    descriptions={**INTENTS,'Events and invitations':'a meeting invitation, event registration, conference or social event','Customer support':'a support ticket, customer service reply or assistance with a product or service'};names=[];texts=[]
    for name,desc in descriptions.items():
        for text in [desc,*EXAMPLES.get(name,[])]:names.append(name);texts.append(text)
    return names,embed.encode(texts,'passage: ')

def shadow(rows,bundle,embed):
    records=[(json.loads(r['data']),json.loads(r['decision'])) for r in rows if r['provider']=='Gmail'];counts=Counter();stored=Counter();suggested=Counter();strict=Counter();fallback=Counter();priority=Counter();context=Counter();security=Counter();action=Counter();transitions=Counter();names,protos=prototype(embed)
    for i in range(0,len(records),16):
        batch=records[i:i+16];texts=[message_text(m) for m,d in batch];v=embed.encode(texts);pred={task:predict(b,texts,v) for task,b in bundle['tasks'].items()}
        for j,(m,d) in enumerate(batch):
            counts['gmail']+=1;old=d.get('category','Unknown');stored[old]+=1;counts['stored_classified']+=old not in ('Needs review','Unknown');topic=bundle['tasks']['topic'];p=pred['topic'][j];labels=topic['labels'];top=labels[int(p.argmax())];suggestions=[l for l,s,t in zip(labels,p,topic['thresholds']) if s>=t];strong=[l for l,s,t in zip(labels,p,topic['strict_thresholds']) if s>=t];best=names[int(np.argmax(protos@v[j]))];fallback[best]+=1;full=m.get('body_status')=='full' and bool(texts[j].strip());counts['unsupported_prototype_top']+=best not in labels
            for label in suggestions:suggested[label]+=1
            # Prototype comparison is diagnostic; unsupported top or incomplete content does not auto-promote.
            counts['suggestion_messages']+=bool(suggestions);eligible=bool(strong and full and best in labels)
            counts['strict_candidate_messages']+=eligible
            for label in strong if eligible else []:strict[label]+=1
            transitions[old+' -> '+(max(strong,key=lambda l:p[labels.index(l)]) if eligible else 'Needs review')]+=1
            ctx=analyze(m,decide(m));context[ctx['priority']]+=1;security[ctx['scam_tier']]+=1
            for task,counter in [('importance',priority),('action',action)]:
                if task not in bundle['tasks']:counter['Not trained']+=1;continue
                b=bundle['tasks'][task];s=pred[task][j];k=int(s.argmax());counter[b['labels'][k] if full and s[k]>=b['thresholds'][k] else 'Uncertain']+=1
    return {'counts':dict(counts),'stored_topics':dict(stored),'supervised_suggestion_labels':dict(suggested),'strict_candidate_labels':dict(strict),'semantic_prototype_top':dict(fallback),'strict_candidate_transitions':dict(transitions),'seed_priority_suggestions':dict(priority),'context_priority':dict(context),'dataset_action_suggestions':dict(action),'context_only_security':dict(security),'note':'Unlabelled advisory replay; suggestions and strict candidates are not approved decisions. Semantic fallback is diagnostic only, including unsupported categories. No Gmail accuracy or importance accuracy measured; no security deployment or stored/provider changes.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--embedding-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();verify(a.embedding_dir,'embedding');b=load_local(a.run,a.embedding_dir)
    if not (DATA/'mail.vault').is_file():raise ValueError('Existing encrypted vault required')
    embed=Embeddings(a.embedding_dir,a.device);db=connect()
    try:r=shadow(db.execute('SELECT * FROM messages').fetchall(),b,embed)
    finally:db.close()
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,r);print(json.dumps(r,indent=2))
if __name__=='__main__':main()
