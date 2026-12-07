"""Local public-data research: fit a phishing-specific head on frozen multilingual embeddings.
No training on mailbox contents. Spam is a distinct negative subtype; no claim that corpus labels are perfect.
"""
import argparse,csv,hashlib,json,random,re,math
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss,average_precision_score,roc_auc_score
from sklearn.model_selection import train_test_split

def signature(text):
    # Group identical prefixes after whitespace/URL/number normalization; not comprehensive near-duplicate detection.
    t=re.sub(r'https?://\S+',' URL ',text.casefold());t=re.sub(r'\d+',' NUM ',t);t=' '.join(t.split())
    return hashlib.sha256(t[:500].encode()).hexdigest()
def load_public(path,per_class=600,seed=42):
    if per_class<10: raise ValueError('At least 10 examples per class requested')
    csv.field_size_limit(20_000_000); rng=random.Random(seed); pools={0:[],1:[],2:[]}; n=Counter(); seen={}; conflicts=set()
    with open(path,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not {'text','label'}<=set(reader.fieldnames or []): raise ValueError('Expected public dataset columns text,label')
        for row in reader:
            try: y=int(row['label'])
            except (ValueError,TypeError): continue
            t=(row['text'] or '')[:10000].strip()
            if y not in pools or len(t)<20:continue
            key=signature(t)
            if key in seen:
                if seen[key]!=y: conflicts.add(key)
                continue
            seen[key]=y;n[y]+=1; item=(t,y,key)
            pool=pools[y]
            if len(pool)<per_class:pool.append(item)
            else:
                j=rng.randrange(n[y]);
                if j<per_class:pool[j]=item
    result=[r for pool in pools.values() for r in pool if r[2] not in conflicts]
    if min(Counter(y for _,y,_ in result).get(k,0) for k in pools)<10: raise ValueError('Insufficient distinct examples')
    rng.shuffle(result);return result

def upper_error_bound(errors,n,alpha=.05):
    from scipy.stats import beta
    if n==0 or errors==n:return 1.0
    return float(beta.ppf(1-alpha,errors+1,n-errors))
def security_metrics(y,p,t):
    y=np.asarray(y);p=np.asarray(p);pos=y==1;neg=~pos; flags=p>=t;fp=int((flags&neg).sum());tp=int((flags&pos).sum());n=int(neg.sum());np_=int(pos.sum())
    return {'threshold':float(t),'negatives':n,'positives':np_,'false_positives':fp,'true_positives':tp,'fpr':fp/n if n else None,'fpr_upper_95':upper_error_bound(fp,n),'recall':tp/np_ if np_ else None,'precision':tp/int(flags.sum()) if flags.any() else None,'ham_fpr':float(flags[y==0].mean()) if (y==0).any() else None,'spam_fpr':float(flags[y==2].mean()) if (y==2).any() else None}
def choose_threshold(y,p,target=.01):
    # Selection only; untouched test split assesses the selected threshold.
    candidates=sorted(set([.5,.75,.9,.95,.98,.99,.995,.999,1.000001]+[float(x) for x in p if x>=.5]))
    feasible=[security_metrics(y,p,t) for t in candidates]
    feasible=[x for x in feasible if x['fpr'] is not None and x['fpr']<=target]
    return max(feasible,key=lambda x:(x['recall'] or 0,-x['fpr'],-x['threshold']))['threshold'] if feasible else 1.000001

def fit(x,y):
    x=np.asarray(x);y=np.asarray(y);idx=np.arange(len(y));a,rest=train_test_split(idx,test_size=.6,stratify=y,random_state=42);b,rest=train_test_split(rest,test_size=2/3,stratify=y[rest],random_state=43);c,d=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=44)
    head=LogisticRegression(max_iter=500,class_weight='balanced').fit(x[a],y[a])
    # separate calibration for binary phishing vs ham/spam, using model's phishing log odds
    def logits(v):
        q=np.clip(head.predict_proba(v)[:,list(head.classes_).index(1)],1e-7,1-1e-7);return np.log(q/(1-q)).reshape(-1,1)
    cal=LogisticRegression().fit(logits(x[b]),(y[b]==1).astype(int))
    p=cal.predict_proba(logits(x[c]))[:,1];threshold=choose_threshold(y[c],p)
    test=cal.predict_proba(logits(x[d]))[:,1];report={'partitions':{'train':len(a),'calibration':len(b),'policy':len(c),'test':len(d)},'policy':security_metrics(y[c],p,threshold),'test':security_metrics(y[d],test,threshold),'brier':float(brier_score_loss(y[d]==1,test)),'roc_auc':float(roc_auc_score(y[d]==1,test)),'pr_auc_average_precision':float(average_precision_score(y[d]==1,test)),'note':'Within aggregate corpus, normalized-prefix dedup only; source/template leakage and distribution shift remain possible. Not independent real Gmail validation; model remains advisory.'}
    return {'classes':head.classes_.tolist(),'weights':head.coef_.tolist(),'bias':head.intercept_.tolist(),'cal_weight':float(cal.coef_[0,0]),'cal_bias':float(cal.intercept_[0]),'threshold':threshold,'report':report}

def predict_head(model,v):
    z=np.asarray(model['weights'])@v+np.asarray(model['bias']);p=np.exp(z-z.max());p=p/p.sum();q=float(np.clip(p[model['classes'].index(1)],1e-7,1-1e-7));logit=math.log(q/(1-q));value=float(np.clip(model['cal_weight']*logit+model['cal_bias'],-60,60));return 1/(1+math.exp(-value))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--embedding-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--per-class',type=int,default=600);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    from models_v09 import Embeddings
    from acquire_v09 import digest
    rows=load_public(a.csv,a.per_class);print('Distinct sampled corpus records:',len(rows),flush=True)
    embed=Embeddings(a.embedding_dir,a.device); batches=[]
    for i in range(0,len(rows),64):
        batches.extend(embed.encode([r[0] for r in rows[i:i+64]]));print('Embedded',min(i+64,len(rows)),'/',len(rows),flush=True)
    model=fit(batches,[r[1] for r in rows]);model['embedding_sha256']=digest(Path(a.embedding_dir)/'model.safetensors');model['dataset_sha256']=digest(Path(a.csv));model['schema']='mailsense-public-head-v1';out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(model),encoding='utf-8');print(json.dumps(model['report'],indent=2))
