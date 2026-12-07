"""Opt-in local shadow classification; no learned prediction can auto-label mail."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from email.utils import parseaddr
import hashlib, re, json
from classifier import CATEGORIES
from text_processing import normalized_subject, topical_body

LABELS=list(CATEGORIES)+['Other']

def model_text(subject, body):
    # Normalize unstable identifiers without removing negation or meaningful words.
    s=normalized_subject(subject)+'\n'+topical_body(body)
    s=re.sub(r'https?://[^\s<>]+',' URLTOKEN ',s,flags=re.I)
    s=re.sub(r'\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b',' EMAILTOKEN ',s)
    s=re.sub(r'\b\d{5,}\b',' NUMTOKEN ',s)
    return re.sub(r'\s+',' ',s).strip()[:16000]

@dataclass(frozen=True)
class Example:
    key: tuple
    text: str
    label: str
    group: str
    thread: str


def reviewed(rows):
    """Exclude demo, conflicting normalized duplicates; join same domain/thread groups."""
    buckets=defaultdict(list)
    for row in rows:
        if row['provider']=='Demo' or row['correction'] not in LABELS: continue
        if 'decision' in row.keys() and json.loads(row['decision']).get('risk_evidence'): continue
        m=json.loads(row['data']); t=model_text(m.get('subject',''),m.get('body',''))
        if not t: continue
        address=parseaddr(m.get('sender',''))[1].lower(); domain=address.rsplit('@',1)[-1] if '@' in address else 'unknown'
        key=(row['provider'],row['account'],row['id']); thread='|'.join((*key[:2],str(m.get('thread')))) if m.get('thread') else ''
        buckets[hashlib.sha256(t.casefold().encode()).hexdigest()].append(Example(key,t,row['correction'],domain,thread))
    parent={}
    def root(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b): parent[root(a)]=root(b)
    thread_domains={}
    # Link all reviewed thread members, even when their duplicate is later removed.
    for values in buckets.values():
        for e in values:
            if e.thread:
                if e.thread in thread_domains: union(e.group,thread_domains[e.thread])
                else: thread_domains[e.thread]=e.group
        for e in values[1:]: union(values[0].group,e.group)
    result=[]
    for values in buckets.values():
        if len({e.label for e in values})!=1: continue
        e=values[0]; result.append(Example(e.key,e.text,e.label,root(e.group),e.thread))
    return result


def readiness(rows, minimum=20, min_groups=5):
    counts=Counter(e.label for e in rows)
    groups={c:len({e.group for e in rows if e.label==c}) for c in counts}
    return len(counts)>=2 and min(counts.values())>=minimum and min(groups.values())>=min_groups,dict(counts),groups


def fit(rows):
    from sklearn.pipeline import FeatureUnion,Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    if len({e.label for e in rows})<2: raise ValueError('At least two reviewed categories required')
    model=Pipeline([('features',FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),max_features=30000,sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=40000,sublinear_tf=True))])),('classifier',LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42))])
    return model.fit([e.text for e in rows],[e.label for e in rows])


def rank_ml(model, text):
    if not text.strip(): return []
    p=model.predict_proba([text])[0]
    return sorted([(str(c),float(v)) for c,v in zip(model.classes_,p)],key=lambda x:-x[1])[:3]


def split(rows):
    from sklearn.model_selection import GroupShuffleSplit
    X=[e.text for e in rows]; y=[e.label for e in rows]; g=[e.group for e in rows]
    for tr,te in GroupShuffleSplit(n_splits=100,test_size=.25,random_state=42).split(X,y,g):
        if set(y[i] for i in tr)==set(y)==set(y[i] for i in te) and min(Counter(y[i] for i in te).values())>=3:
            return [rows[i] for i in tr],[rows[i] for i in te]
    raise ValueError('No adequate domain/thread-held-out split; collect more diverse reviewed mail')


def evaluate(rows):
    import numpy as np
    from sklearn.metrics import classification_report, confusion_matrix
    tr,te=split(rows); model=fit(tr); texts=[e.text for e in te]; y=np.array([e.label for e in te]); pred=model.predict(texts); p=model.predict_proba(texts); s=np.sort(p,axis=1)
    report={'train':len(tr),'test':len(te),'labels':list(model.classes_),'metrics':classification_report(y,pred,output_dict=True,zero_division=0),'confusion':confusion_matrix(y,pred,labels=model.classes_).tolist(),'thresholds':[]}
    for cutoff in (.7,.8,.9,.95):
        accept=(s[:,-1]>=cutoff)&(s[:,-1]-s[:,-2]>=.2); n=int(accept.sum()); report['thresholds'].append({'raw_score_cutoff':cutoff,'accepted':n,'coverage':n/len(te),'accepted_precision':float((pred[accept]==y[accept]).mean()) if n else None})
    return report
