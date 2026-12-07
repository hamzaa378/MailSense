"""Offline ensemble, disjoint grouped calibration/policy/test, fail-closed proposals.
Scores calibrated on reviewed data are not guarantees on future mail.
"""
from collections import Counter
import math
import numpy as np
from learning import fit, LABELS


def partitions(rows):
    from sklearn.model_selection import GroupShuffleSplit
    labels=set(r.label for r in rows)
    if len(labels)<2 or min(Counter(r.label for r in rows).values())<40:
        raise ValueError('Need at least 40 reviewed examples per represented category for four-way evaluation')
    def divide(data, fraction, seed, minimum):
        y=[r.label for r in data]; groups=[r.group for r in data]
        for a,b in GroupShuffleSplit(n_splits=200,test_size=fraction,random_state=seed).split(y,y,groups):
            if all(min(Counter(y[i] for i in part).get(c,0) for c in labels)>=minimum for part in (a,b)):
                return [[data[i] for i in part] for part in (a,b)]
        raise ValueError('Insufficient independent domain/thread groups for four-way evaluation')
    rest,test=divide(rows,.2,42,5)
    rest,policy=divide(rest,.25,43,5)
    train,cal=divide(rest,1/3,44,5)
    return train,cal,policy,test


def wilson(correct,n,z=1.96):
    if n==0: return 0.0
    p=correct/n; d=1+z*z/n
    return (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/d


def temperature(p,t):
    log=np.log(np.clip(p,1e-12,1))/t; log-=log.max(axis=1,keepdims=True)
    ex=np.exp(log); return ex/ex.sum(axis=1,keepdims=True)


class Ensemble:
    def __init__(self,boost=False): self.boost=boost
    def fit(self,rows):
        from sklearn.naive_bayes import ComplementNB
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import LabelEncoder
        self.lr=fit(rows); self.labels=np.asarray(self.lr.classes_); texts=[r.text for r in rows]; y=[r.label for r in rows]
        self.vec=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,max_features=30000)
        self.train_matrix=self.vec.fit_transform(texts); self.nb=ComplementNB(alpha=.5).fit(self.train_matrix,y)
        self.extra=[]
        if self.boost:
            from sklearn.decomposition import TruncatedSVD
            from xgboost import XGBClassifier
            from catboost import CatBoostClassifier
            self.svd=TruncatedSVD(n_components=min(64,self.train_matrix.shape[1]-1,self.train_matrix.shape[0]-1),random_state=42)
            x=self.svd.fit_transform(self.train_matrix); enc=LabelEncoder().fit(y); yy=enc.transform(y)
            for model in [XGBClassifier(n_estimators=80,max_depth=3,learning_rate=.08,n_jobs=2,random_state=42),CatBoostClassifier(iterations=80,depth=4,learning_rate=.08,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False)]:
                model.fit(x,yy); self.extra.append(model)
        self.temp=1.; self.sim_floor=1.; self.thresholds={}
        return self
    def raw(self,texts):
        x=self.vec.transform(texts); votes=[self.lr.predict_proba(texts),self.nb.predict_proba(x)]
        if self.extra:
            z=self.svd.transform(x); votes.extend(m.predict_proba(z) for m in self.extra)
        # Equal weight fixed before any holdout is viewed.
        return np.mean(votes,axis=0),np.stack(votes),np.asarray((x @ self.train_matrix.T).max(axis=1).toarray()).ravel()
    def calibrate(self,rows):
        from scipy.optimize import minimize_scalar
        p,_,sim=self.raw([r.text for r in rows]); y=np.array([list(self.labels).index(r.label) for r in rows]); i=np.arange(len(y))
        self.temp=float(minimize_scalar(lambda t:-np.log(np.clip(temperature(p,t)[i,y],1e-12,1)).mean(),bounds=(.25,8),method='bounded').x)
        # Novelty heuristic, not an independently validated OOD detector.
        self.sim_floor=max(.15,float(np.quantile(sim,.05)))
    def predict(self,texts):
        p,votes,sim=self.raw(texts); p=temperature(p,self.temp); ranks=np.argsort(p,axis=1); best=ranks[:,-1]; i=np.arange(len(texts))
        return p,best,p[i,best]-p[i,ranks[:,-2]],(votes.argmax(axis=2)==best[None,:]).all(axis=0),sim
    def select(self,rows,target=.98):
        p,best,margin,agree,sim=self.predict([r.text for r in rows]); y=np.array([r.label for r in rows]); pred=self.labels[best]; scores=p[np.arange(len(rows)),best]
        self.thresholds={}
        for c in self.labels:
            for cutoff in (.80,.85,.90,.95,.98,.99):
                mask=(pred==c)&(scores>=cutoff)&(margin>=.25)&agree&(sim>=self.sim_floor); n=int(mask.sum()); k=int((pred[mask]==y[mask]).sum())
                if n>=30 and wilson(k,n)>=target:
                    self.thresholds[str(c)]=cutoff; break
        return self.thresholds
    def proposal(self,text):
        if not text.strip(): return {'category':'Needs review','reasons':['Empty content']}
        p,b,m,a,s=self.predict([text]); c=str(self.labels[b[0]]); score=float(p[0,b[0]]); reasons=[]
        if len(self.labels)!=len(LABELS) or set(self.labels)!=set(LABELS): reasons.append('Training does not cover all categories')
        if c not in self.thresholds or score<self.thresholds[c]: reasons.append('No validated policy threshold or below threshold')
        if not a[0]: reasons.append('Base model disagreement')
        if m[0]<.25: reasons.append('Small probability margin')
        if s[0]<self.sim_floor: reasons.append('Low similarity to training examples')
        return dict(category='Needs review' if reasons else c,suggested=c,confidence=score,margin=float(m[0]),similarity=float(s[0]),reasons=reasons)


def evaluate(rows,boost=False):
    from sklearn.metrics import classification_report, log_loss
    train,cal,policy,test=partitions(rows); model=Ensemble(boost).fit(train); model.calibrate(cal); model.select(policy)
    p,b,margin,agree,sim=model.predict([r.text for r in test]); y=np.array([r.label for r in test]); pred=model.labels[b]; scores=p[np.arange(len(test)),b]
    onehot=(y[:,None]==model.labels[None,:]).astype(float)
    mask=np.array([c in model.thresholds and score>=model.thresholds[c] for c,score in zip(pred,scores)]) & (margin>=.25)&agree&(sim>=model.sim_floor)
    # Independent test checks each policy threshold, never retunes it.
    counts={}; approved=[]
    for c in model.labels:
        cm=mask&(pred==c); n=int(cm.sum()); k=int((pred[cm]==y[cm]).sum()); lower=wilson(k,n)
        counts[str(c)]={'accepted':n,'correct':k,'precision':k/n if n else None,'wilson_lower':lower}
        if n>=30 and lower>=.98: approved.append(str(c))
    # No deployment authority: this version only reports shadow proposals.
    ece=sum(float(z.mean())*abs(float((pred[z]==y[z]).mean())-float(scores[z].mean())) for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]) if (z:=(scores>=lo)&((scores<hi) if hi<1 else (scores<=hi))).any())
    n=int(mask.sum()); k=int((pred[mask]==y[mask]).sum())
    report={'partitions':dict(zip(['train','calibration','policy','test'],map(len,(train,cal,policy,test)))),'models':['logistic regression','complement naive bayes']+(['XGBoost','CatBoost'] if boost else []),'temperature':model.temp,'similarity_floor':model.sim_floor,'policy_thresholds':model.thresholds,'test_confirmed_categories':approved,'coverage':n/len(test),'accepted_precision':k/n if n else None,'accepted_wilson_lower':wilson(k,n),'per_category':counts,'brier_multiclass':float(np.mean(np.sum((p-onehot)**2,axis=1))),'log_loss':float(log_loss(y,p,labels=model.labels)),'ece_top_label':ece,'classification':classification_report(y,pred,output_dict=True,zero_division=0),'deployment':'shadow only; no automatic promotion'}
    model.thresholds={c:t for c,t in model.thresholds.items() if c in approved}
    return model,report
