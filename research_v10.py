"""Local supervised research; never accesses a mailbox or follows message URLs.
Artifacts are advisory. Joblib is executable serialization: load only locally generated trusted files.
"""
import argparse,csv,hashlib,json,os,re,sys,unicodedata
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix,hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (brier_score_loss,roc_auc_score,average_precision_score,confusion_matrix,classification_report,f1_score,accuracy_score)
from sklearn.isotonic import IsotonicRegression
from train_v09 import security_metrics,upper_error_bound,load_public,signature
from acquire_v09 import digest,verify

VERSION='v10.1-research'

def atomic_json(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)

def template(text):
    t=unicodedata.normalize('NFKC',text).casefold()
    t=re.sub(r'https?://\S+|www\.\S+',' URL ',t);t=re.sub(r'[\w.+-]+@[\w.-]+\.[a-z]{2,}',' EMAIL ',t);t=re.sub(r'\d+',' NUM ',t)
    return ' '.join(re.findall(r'\w+',t))

def group_records(rows,source_groups=False):
    """Connected components: normalized duplicates, approximate template overlap, optional source grouping.
    Bounded candidate comparison; not proof of complete leakage elimination."""
    n=len(rows);parent=list(range(n));buckets={}; exact={};sources={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=root(a),root(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    features=[]
    for i,r in enumerate(rows):
        t=template(r[0]);words=t.split()[:400];sh=set(' '.join(words[k:k+3]) for k in range(max(0,len(words)-2)));features.append(sh)
        key=hashlib.sha256(t.encode()).hexdigest()
        if key in exact:union(i,exact[key])
        else:exact[key]=i
        if source_groups:
            s=r[3] if len(r)>3 else ''
            if not s:raise ValueError('Source-group mode requires every record to have an explicit source')
            if s in sources:union(i,sources[s])
            else:sources[s]=i
        if len(sh)<5:continue
        # Deterministic minhash buckets with 4 bands x 2 minima. Cap comparisons; report limitation.
        hashes=[int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),'little') for s in sh]
        mins=[min((x*(2*j+1)+j*0x9e3779b97f4a7c15)&((1<<64)-1) for x in hashes) for j in range(1,9)]
        candidates=set()
        for k in range(4):
            b=(k,mins[2*k],mins[2*k+1]);previous=buckets.setdefault(b,[]);candidates.update(previous[-32:]);previous.append(i)
        for j in candidates:
            other=features[j];intersection=len(sh&other)
            if intersection/len(sh|other)>=.8:union(i,j)
    return np.array([root(i) for i in range(n)])

def partitions(y,groups,seed=610):
    y=np.asarray(y);groups=np.asarray(groups)
    if len(set(groups))<6:raise ValueError('Need at least six independent groups')
    folds=[te for _,te in StratifiedGroupKFold(n_splits=6,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups)]
    out=dict(train=np.concatenate(folds[:2]),stack=folds[2],calibration=folds[3],policy=folds[4],test=folds[5])
    if any(len(set(y[v]))!=len(set(y)) for v in out.values()):raise ValueError('Grouped split lacks class coverage; obtain more independent groups; no random-row fallback')
    assert sum(map(len,out.values()))==len(y)
    seen=set()
    for v in out.values():
        g=set(groups[v]);assert not seen&g;seen|=g
    return out

def lexical():
    return (TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=45000,sublinear_tf=True,strip_accents=None,dtype=np.float32),TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=55000,sublinear_tf=True,dtype=np.float32))

def lexical_matrix(vectorizers,texts,fit=False):
    return hstack([v.fit_transform(texts) if fit else v.transform(texts) for v in vectorizers],format='csr')

def features_for(kind,lex,emb):
    if kind=='lexical':return lex
    if kind=='embedding':return emb
    if kind=='hybrid':return hstack([lex,csr_matrix(emb)],format='csr')
    raise ValueError(kind)

def scores(model,x,classes):
    p=model.predict_proba(x) if hasattr(model,'predict_proba') else softmax(model.decision_function(x),axis=1)
    p=np.asarray(p,dtype=float);order=[list(model.classes_).index(c) for c in classes]
    p=p[:,order]
    if not np.isfinite(p).all():raise ValueError('Nonfinite model scores')
    return p

def make_models(boost=True,quick=False):
    opts={'max_iter':600,'class_weight':'balanced','random_state':610}
    out={'tfidf_lr':('lexical',LogisticRegression(**opts)), 'tfidf_svm':('lexical',LinearSVC(class_weight='balanced',random_state=610)), 'e5_lr':('embedding',LogisticRegression(**opts)), 'hybrid_lr':('hybrid',LogisticRegression(**opts))}
    if boost:
        from xgboost import XGBClassifier
        from catboost import CatBoostClassifier
        from lightgbm import LGBMClassifier
        it=12 if quick else 350
        out.update(xgboost=('embedding',XGBClassifier(n_estimators=it,max_depth=5,learning_rate=.06,n_jobs=4,random_state=610,eval_metric='mlogloss')),catboost=('embedding',CatBoostClassifier(iterations=it,depth=6,learning_rate=.08,thread_count=4,verbose=False,random_seed=610,allow_writing_files=False)),lightgbm=('embedding',LGBMClassifier(n_estimators=it,num_leaves=31,learning_rate=.05,n_jobs=4,random_state=610,verbosity=-1)))
    return out

def calibrators(p,y):
    x=np.log(np.clip(p,1e-7,1-1e-7)/np.clip(1-p,1e-7,1)).reshape(-1,1)
    return {'sigmoid':LogisticRegression().fit(x,y),'isotonic':IsotonicRegression(out_of_bounds='clip').fit(p,y)}

def calibrated(c,name,p):
    if name=='isotonic':return c.predict(p)
    x=np.log(np.clip(p,1e-7,1-1e-7)/np.clip(1-p,1e-7,1)).reshape(-1,1)
    return c.predict_proba(x)[:,1]

def strict_threshold(y,p,target=.005,ham_target=.0025,bound=True):
    """Select on policy only. Require both total and ham constraints; no evidence means no deployment."""
    y=np.asarray(y);p=np.asarray(p);best=None
    if len(y)!=len(p) or not np.isfinite(p).all():raise ValueError('Invalid policy scores')
    order=np.argsort(-p,kind='stable');y=y[order];p=p[order];nh=int(np.sum(y==0));nn=int(np.sum(y!=1))
    if nh and nn and len(p):
        ends=np.r_[np.where(p[:-1]!=p[1:])[0],len(p)-1];tp=np.cumsum(y==1);fp=np.cumsum(y!=1);fh=np.cumsum(y==0);bounds={}
        def bound_for(k,n):
            if not bound:return k/n
            if (k,n) not in bounds:bounds[(k,n)]=upper_error_bound(k,n)
            return bounds[(k,n)]
        for i in ends:
            f=int(fp[i]);h=int(fh[i])
            if bound_for(f,nn)>target or bound_for(h,nh)>ham_target:break # cumulative errors cannot decrease
            candidate=(int(tp[i]),-f,float(p[i]))
            if best is None or candidate>best:best=candidate
    return {'threshold':best[2] if best and best[0]>0 else 1.000001,'feasible_nonzero':bool(best and best[0]>0),'bound_constrained':bound,'target_fpr':target,'target_ham_fpr':ham_target}

def binary_metrics(y,p,t):
    result=security_metrics(y,p,t);n=int(np.sum(y==0));fp=int(np.sum((p>=t)&(y==0)));result['ham_fpr_upper_95']=upper_error_bound(fp,n);result.update(brier=float(brier_score_loss(y==1,p)),roc_auc=float(roc_auc_score(y==1,p)),pr_auc=float(average_precision_score(y==1,p)),confusion=confusion_matrix(y==1,p>=t,labels=[False,True]).tolist());return result

def train_experiment(texts,emb,y,groups,boost=True,quick=False,target=.005,ham_target=.0025):
    y=np.asarray(y,dtype=int);emb=np.asarray(emb,dtype=np.float32);classes=[0,1,2]
    if set(y)!=set(classes) or len(texts)!=len(y) or len(emb)!=len(y) or not np.isfinite(emb).all():raise ValueError('Invalid data or labels')
    split=partitions(y,groups);a,b,c,d,e=[split[k] for k in ('train','stack','calibration','policy','test')]
    texts=np.asarray(texts,dtype=object);vec=lexical();lexical_matrix(vec,texts[a],True);lex=lexical_matrix(vec,texts)
    models=make_models(boost,quick);pred={k:{} for k in ('stack','calibration','policy','test')};mats={k:features_for(k,lex,emb) for k in ('lexical','embedding','hybrid')}
    for name,(kind,model) in models.items():
        model.fit(mats[kind][a],y[a]);print('Fitted',name,flush=True)
        for key in pred:pred[key][name]=scores(model,mats[kind][split[key]],classes)
    # Hard negatives mined only from an inner, group-disjoint validation subset of training.
    # Never inspect stack/calibration/policy/test to select training examples.
    try:
        inner_train,inner_val=next(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=611).split(emb[a],y[a],np.asarray(groups)[a]))
        ia,iv=a[inner_train],a[inner_val]
        if set(y[ia])!=set(classes) or set(y[iv])!=set(classes):raise ValueError('Inner split lacks class coverage')
        mining=LogisticRegression(max_iter=500,class_weight='balanced').fit(mats['hybrid'][ia],y[ia]);hard=scores(mining,mats['hybrid'][iv],classes)[:,1];neg=np.where(y[iv]!=1)[0];pick=neg[np.argsort(-hard[neg])[:max(1,len(neg)//5)]];weights=np.ones(len(a));weights[inner_val[pick]]=3
        refit=LogisticRegression(max_iter=600,class_weight='balanced').fit(mats['hybrid'][a],y[a],sample_weight=weights);models['hybrid_hard_negative']=('hybrid',refit)
        for key in pred:pred[key]['hybrid_hard_negative']=scores(refit,mats['hybrid'][split[key]],classes)
        mining_report={'status':'trained','inner_validation':len(iv),'upweighted_negatives':len(pick),'weight':3}
    except ValueError as exc:mining_report={'status':'not ready','reason':str(exc)}
    names=list(models);meta=LogisticRegression(max_iter=500,class_weight='balanced').fit(np.hstack([pred['stack'][k] for k in names]),y[b])
    for key in pred:pred[key]['stack']=scores(meta,np.hstack([pred[key][k] for k in names]),classes)
    reports={};fitted={};candidates=[]
    for name in names+['stack']:
        pc=pred['calibration'][name][:,1];cals=calibrators(pc,y[c]==1);res={}
        for calname,cal in cals.items():
            pp=calibrated(cal,calname,pred['policy'][name][:,1]);pt=calibrated(cal,calname,pred['test'][name][:,1]);gate=strict_threshold(y[d],pp,target,ham_target);t=gate['threshold'];policy=binary_metrics(y[d],pp,t);test=binary_metrics(y[e],pt,t)
            emp=strict_threshold(y[d],pp,target,ham_target,bound=False);res[calname]={'gate':gate,'policy':policy,'test':test,'empirical_policy_only':security_metrics(y[d],pp,emp['threshold'])};fitted[(name,calname)]=cal
            # Selection uses policy only; test never selects the winner.
            candidates.append(((int(gate['feasible_nonzero']),policy['recall'] or 0,-policy['brier'],-policy['fpr']),name,calname))
        p3=pred['test'][name].argmax(1);reports[name]={'calibration':res,'three_class_test':classification_report(y[e],p3,labels=classes,output_dict=True,zero_division=0),'three_class_confusion':confusion_matrix(y[e],p3,labels=classes).tolist()}
    _,winner,method=max(candidates);selected=reports[winner]['calibration'][method];test=selected['test'];passed=selected['gate']['feasible_nonzero'] and test['fpr_upper_95']<=target and test['ham_fpr_upper_95']<=ham_target and test['recall']>=.95
    report={'hard_negative_mining':mining_report,'partitions':{k:len(v) for k,v in split.items()},'group_counts':{k:len(set(np.asarray(groups)[v])) for k,v in split.items()},'class_counts':{k:dict(zip(map(str,classes),map(int,np.bincount(y[v],minlength=3)))) for k,v in split.items()},'models':reports,'selected':{'name':winner,'calibration':method,**selected},'corpus_gate_pass':bool(passed),'deployment':'ADVISORY ONLY; no production approval even if corpus gate passes','note':'Approximate template groups; aggregate corpus source overlap may remain. Test is descriptive of this corpus only; balanced sampling changes prevalence. Row-level binomial bounds assume independence; residual within-group dependence can invalidate nominal coverage.'}
    bundle={'schema':VERSION,'vectorizers':vec,'models':models,'names':names,'meta':meta,'selected':winner,'calibration_method':method,'calibrator':fitted[(winner,method)],'threshold':selected['gate']['threshold'],'report':report}
    return report,bundle

def infer(bundle,texts,emb):
    lex=lexical_matrix(bundle['vectorizers'],texts);pred={}
    for name,(kind,model) in bundle['models'].items():pred[name]=scores(model,features_for(kind,lex,emb),[0,1,2])
    name=bundle['selected'];p=scores(bundle['meta'],np.hstack([pred[k] for k in bundle['names']]),[0,1,2]) if name=='stack' else pred[name]
    return p,calibrated(bundle['calibrator'],bundle['calibration_method'],p[:,1])

def cached_embeddings(rows,embed_dir,cache,device='cpu',batch=64):
    from models_v09 import Embeddings
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);verify(embed_dir,'embedding')
    fingerprint=hashlib.sha256((VERSION+device+str(batch)+digest(Path(embed_dir)/'PROVENANCE.json')+digest(Path(embed_dir)/'model.safetensors')+digest(Path(__file__))+digest(Path(__file__).with_name('models_v09.py'))+''.join(hashlib.sha256(r[0].encode()).hexdigest()+str(r[1]) for r in rows)).encode()).hexdigest()
    root=cache/fingerprint;root.mkdir(exist_ok=True);all_batches=[];embed=None
    for i in range(0,len(rows),batch):
        p=root/f'{i:07d}.npy';expected=min(batch,len(rows)-i);arr=None
        if p.exists() and p.with_suffix('.sha256').exists():
            if digest(p)==p.with_suffix('.sha256').read_text().strip():
                candidate=np.load(p,allow_pickle=False)
                if candidate.ndim==2 and len(candidate)==expected and np.isfinite(candidate).all():arr=candidate
        if arr is None:
            if embed is None:embed=Embeddings(embed_dir,device)
            arr=embed.encode([r[0] for r in rows[i:i+batch]]).astype(np.float32);tmp=p.with_suffix('.tmp')
            with tmp.open('wb') as f:np.save(f,arr,allow_pickle=False)
            os.replace(tmp,p);p.with_suffix('.sha256').write_text(digest(p))
        all_batches.append(arr)
        if (i//batch)%10==0 or i+batch>=len(rows):print('Embeddings ready',min(i+batch,len(rows)),'/',len(rows),flush=True)
    return np.concatenate(all_batches)

def read_sources(path,rows,column):
    if not column:return rows
    keys={r[2] for r in rows};found={};ambiguous=set()
    with open(path,encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f)
        if column not in (rd.fieldnames or []):raise ValueError('Explicit source column missing')
        for r in rd:
            key=signature((r.get('text') or '')[:10000].strip())
            if key in keys:
                val=(r.get(column) or '').strip()
                if key in found and found[key]!=val:ambiguous.add(key)
                found[key]=val
    if ambiguous or any(not found.get(k) for k in keys):raise ValueError('Missing/ambiguous source data; cannot assert source isolation')
    return [(*r,found[r[2]]) for r in rows]

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--embedding-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--per-class',type=int,default=10000);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--source-column');p.add_argument('--no-boost',action='store_true');p.add_argument('--target-fpr',type=float,default=.005);p.add_argument('--target-ham-fpr',type=float,default=.0025);a=p.parse_args()
    if not 0<a.target_fpr<1 or not 0<a.target_ham_fpr<1:p.error('FPR targets must be between 0 and 1')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);rows=read_sources(a.csv,load_public(a.csv,a.per_class,seed=610),a.source_column);print('Distinct rows',len(rows),flush=True);groups=group_records(rows,bool(a.source_column));print('Template/source groups',len(set(groups)),flush=True)
    y=np.array([r[1] for r in rows]);partitions(y,groups);x=cached_embeddings(rows,a.embedding_dir,out/'embedding_cache',a.device)
    report,bundle=train_experiment([r[0] for r in rows],x,y,groups,not a.no_boost,target=a.target_fpr,ham_target=a.target_ham_fpr)
    report['provenance']={'dataset_sha256':digest(Path(a.csv)),'embedding_sha256':digest(Path(a.embedding_dir)/'model.safetensors'),'source_column':a.source_column,'seed':610,'sample_counts':dict(Counter(map(str,y)))};bundle['report']=report;bundle['sample_signatures']=[r[2] for r in rows];bundle['embedding_sha256']=report['provenance']['embedding_sha256']
    import joblib
    tmp=out/'research_model.tmp';joblib.dump(bundle,tmp,compress=3);os.replace(tmp,out/'research_model.joblib');report['bundle_sha256']=digest(out/'research_model.joblib');atomic_json(out/'report.json',report);print(json.dumps({k:report[k] for k in ('partitions','group_counts','selected','corpus_gate_pass','deployment')},indent=2));print('V0.10 RESEARCH COMPLETE; see report.json',flush=True)
if __name__=='__main__':main()
