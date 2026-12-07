"""Separate labelled topic/importance research. No mailbox access or guessed labels."""
import argparse,csv,json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix
from research_v10 import group_records,partitions,lexical,lexical_matrix,features_for,cached_embeddings,atomic_json
from models_v09 import INTENTS
from train_v09 import signature,upper_error_bound
IMPORTANCE={'High','Important','Normal','Low / informational'}
def read_labels(path,task):
    valid=set(INTENTS) if task=='topic' else IMPORTANCE;rows=[];seen={};conflicts=set()
    with open(path,encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f)
        if not {'text','label','group'}<=set(rd.fieldnames or []):raise ValueError('CSV requires text,label,group')
        for r in rd:
            text=r['text'].strip()[:10000];label=r['label'].strip();g=r['group'].strip()
            if not text or not g or label not in valid:raise ValueError('Invalid labelled record')
            key=signature(text)
            if key in seen:
                if seen[key]!=label:conflicts.add(key)
                continue
            seen[key]=label;rows.append((text,label,key,g))
    rows=[r for r in rows if r[2] not in conflicts]
    if set(r[1] for r in rows)!=valid or min(Counter(r[1] for r in rows).values())<12:raise ValueError('Need >=12 distinct labelled examples per supported class and independent groups; initial study minimum only')
    return rows

def study(rows,emb):
    groups=group_records(rows,True);y=np.array([r[1] for r in rows]);s=partitions(y,groups);a,b,c,d,e=[s[k] for k in ('train','stack','calibration','policy','test')];texts=np.array([r[0] for r in rows],dtype=object);vec=lexical();lexical_matrix(vec,texts[a],True);lex=lexical_matrix(vec,texts);out={};candidates=[]
    for kind in ('lexical','embedding','hybrid'):
        x=features_for(kind,lex,emb);model=LogisticRegression(max_iter=600,class_weight='balanced').fit(x[a],y[a]);probs=model.predict_proba(x[c]);correct=(model.classes_[probs.argmax(1)]==y[c]).astype(int)
        if len(set(correct))<2:continue
        cal=LogisticRegression().fit(probs.max(1).reshape(-1,1),correct)
        pp=model.predict_proba(x[d]);pt=model.predict_proba(x[e]);yp=model.classes_[pp.argmax(1)];yt=model.classes_[pt.argmax(1)];cp=cal.predict_proba(pp.max(1).reshape(-1,1))[:,1];ct=cal.predict_proba(pt.max(1).reshape(-1,1))[:,1];thresholds={};accept=np.zeros(len(e),bool);policy_count=0
        for label in model.classes_:
            options=[]
            for t in np.unique(cp[yp==label]):
                take=(yp==label)&(cp>=t);n=int(take.sum());err=int((yp[take]!=y[d][take]).sum())
                if n and upper_error_bound(err,n)<=.02:options.append((n,float(t)))
            if not options:continue
            n,t=max(options);policy_count+=n;take=(yt==label)&(ct>=t);accept|=take;nt=int(take.sum());err=int((yt[take]!=y[e][take]).sum());thresholds[label]={'threshold':t,'test_accepted':nt,'test_errors':err,'test_error_upper_95':upper_error_bound(err,nt)}
        out[kind]={'test_top1':classification_report(y[e],yt,output_dict=True,zero_division=0),'test_confusion':confusion_matrix(y[e],yt,labels=model.classes_).tolist(),'labels':model.classes_.tolist(),'policy_coverage':policy_count/len(d),'test_coverage':float(accept.mean()),'test_accepted_precision':float((yt[accept]==y[e][accept]).mean()) if accept.any() else None,'thresholds':thresholds};candidates.append((policy_count,kind))
    return {'partitions':{k:len(v) for k,v in s.items()},'models':out,'selected_by_policy_coverage':max(candidates)[1] if candidates else None,'status':'RESEARCH ONLY; no deployment','note':'Group split; label quality and population representativeness must be verified. Small classes cannot satisfy 98% precision bound.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--task',choices=['topic','importance'],required=True);p.add_argument('--embedding-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);rows=read_labels(a.csv,a.task);emb=cached_embeddings(rows,a.embedding_dir,out/'cache',a.device);report=study(rows,emb);atomic_json(out/'report.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
