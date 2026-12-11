"""Public-data-only supervised topic, priority and dataset action research.
No mailbox access; frozen seed manifests; no automatic deployment.
"""
import argparse, hashlib, json, os
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, roc_auc_score, brier_score_loss, classification_report
from acquire_v09 import digest, verify
from data_v011a import TOPICS, PRIORITY
from research_v10 import atomic_json, lexical, lexical_matrix, features_for, cached_embeddings
from train_v09 import upper_error_bound

VERSION='v011b.1'
PARTS=('train','stack','calibration','policy','test')
TASKS=('topic','importance','action')
ACTIONS=('reply','forward','archive','flag','mark_read','ignore')

def load_prepared(folder):
    folder=Path(folder); report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    for name in ('records','splits'):
        if digest(folder/(name+'.json'))!=report[name+'_sha256']:raise ValueError('Prepared '+name+' hash mismatch')
    rows=json.loads((folder/'records.json').read_text(encoding='utf-8'));splits=json.loads((folder/'splits.json').read_text(encoding='utf-8'))
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate record IDs')
    if any(not r.get('group') and r.get('group')!=0 for r in rows):raise ValueError('Missing group')
    return rows,splits,report

def task_data(rows,splits,task):
    if task not in TASKS:raise ValueError('Unknown task')
    source_task='topic' if task=='topic' else 'importance';manifest=splits[source_task]
    byid={r['id']:r for r in rows};human={r['group'] for r in rows if r['origin']=='human_annotated'};assign={};seen=set()
    for part in PARTS:
        for rid in manifest.get('partitions',{}).get(part,[]):
            r=byid[rid];g=r['group']
            if rid in seen or g in human or r['origin']!='synthetic_seed' or (g in assign and assign[g]!=part):raise ValueError('Frozen split leakage or duplicate')
            seen.add(rid);assign[g]=part
    if not seen:raise ValueError('Missing frozen split')
    labels=list(manifest['supported']) if task!='action' else sorted({r['action'] for r in rows if r['origin']=='synthetic_seed' and r['group'] not in human and r['action'] in ACTIONS})
    if len(labels)<2:raise ValueError('Insufficient supported labels')
    valid=set(TOPICS if task=='topic' else PRIORITY if task=='importance' else ACTIONS)
    if len(set(labels))!=len(labels) or not set(labels)<=valid:raise ValueError('Invalid label manifest')
    def values(r):return r['topics'] if task=='topic' else [r[task]]
    data=[];ys=[];idx={p:[] for p in PARTS};excluded=Counter()
    for i,r in enumerate(rows):
        if r['origin']!='synthetic_seed' or r['group'] in human:continue
        v=set(values(r))-{None}
        if not v:excluded['missing_label']+=1;continue
        if not v<=set(labels):excluded['unsupported_label']+=1;continue
        g=r['group']
        if g not in assign:
            # Extend frozen group assignment for additional multilabel rows without moving old groups.
            h=int(hashlib.sha256((VERSION+task+str(g)).encode()).hexdigest(),16)%6
            assign[g]=('train','train','stack','calibration','policy','test')[h]
        idx[assign[g]].append(len(data));data.append(i);ys.append([int(l in v) for l in labels])
    y=np.asarray(ys,dtype=int);idx={k:np.asarray(v,dtype=int) for k,v in idx.items()}
    if any(not len(v) for v in idx.values()):raise ValueError('Empty partition')
    # Unsupported / poorly represented labels are not trained or silently treated as negatives.
    keep=[j for j in range(len(labels)) if all(len(np.unique(y[idx[p],j]))==2 for p in ('train','calibration','policy','test'))]
    dropped=[l for j,l in enumerate(labels) if j not in keep]
    if len(keep)<2:raise ValueError('Insufficient class support in frozen partitions')
    if dropped:
        good=np.where(y[:,[j for j in range(len(labels)) if j not in keep]].sum(1)==0)[0];remap={old:new for new,old in enumerate(good)}
        idx={p:np.array([remap[k] for k in v if k in remap],dtype=int) for p,v in idx.items()};data=[data[k] for k in good];y=y[good][:,keep];labels=[labels[j] for j in keep]
        if any(not len(idx[p]) or any(len(np.unique(y[idx[p],j]))!=2 for j in range(len(labels))) for p in ('train','calibration','policy','test')):raise ValueError('Class support lost after excluding unsupported labels')
    return np.asarray(data),y,labels,idx,dict(excluded),dropped

def candidates(boost=True):
    out={'tfidf_lr':'lexical','tfidf_svm':'lexical','e5_lr':'embedding','hybrid_lr':'hybrid'}
    if boost:out.update(xgboost='embedding',catboost='embedding',lightgbm='embedding')
    return out

def make(name,quick=False):
    if name.endswith('_lr'):return LogisticRegression(max_iter=500,class_weight='balanced',random_state=611)
    if name=='tfidf_svm':return LinearSVC(class_weight='balanced',random_state=611)
    it=8 if quick else 100
    if name=='xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=it,max_depth=4,learning_rate=.08,n_jobs=4,random_state=611,eval_metric='logloss')
    if name=='catboost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=it,depth=5,learning_rate=.1,thread_count=4,verbose=False,random_seed=611,allow_writing_files=False)
    if name=='lightgbm':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=it,num_leaves=15,learning_rate=.08,n_jobs=4,random_state=611,verbosity=-1)
    raise ValueError(name)

def raw(model,x):
    p=model.predict_proba(x)[:,1] if hasattr(model,'predict_proba') else expit(model.decision_function(x))
    if not np.isfinite(p).all():raise ValueError('Invalid score')
    return np.asarray(p,dtype=float)

def logit(p):
    p=np.clip(p,1e-6,1-1e-6);return np.log(p/(1-p)).reshape(-1,1)

def calibrated(cal,p):return cal.predict_proba(logit(p))[:,1]

def thresholds(y,p,target=.02):
    # Policy set only. Exploratory F1 threshold and strict per-label error bound.
    y=np.asarray(y);p=np.asarray(p);order=np.argsort(-p,kind='stable');y=y[order];p=p[order];tp=np.cumsum(y);n=len(y);total=int(y.sum());best=(-1.,1.000001);strict=(0,1.000001)
    for i in np.r_[np.where(p[:-1]!=p[1:])[0],n-1]:
        k=int(i+1);t=int(tp[i]);f=2*t/(k+total) if k+total else 0.;candidate=(f,float(p[i]))
        if candidate>best:best=candidate
        if k>strict[0] and upper_error_bound(k-t,k)<=target:strict=(k,float(p[i]))
    return best[1],strict[1]

def metrics(y,p,ts,strict,labels):
    pred=p>=np.asarray(ts);sel=p>=np.asarray(strict);out={}
    for j,l in enumerate(labels):
        truth=y[:,j];a=sel[:,j];n=int(a.sum());err=int((1-truth[a]).sum());out[l]={'support':int(truth.sum()),'f1':float(f1_score(truth,pred[:,j],zero_division=0)),'precision':float(precision_score(truth,pred[:,j],zero_division=0)),'recall':float(recall_score(truth,pred[:,j],zero_division=0)),'brier':float(brier_score_loss(truth,p[:,j])),'roc_auc':float(roc_auc_score(truth,p[:,j])) if len(set(truth))==2 else None,'average_precision':float(average_precision_score(truth,p[:,j])) if truth.any() else None,'strict_accepted':n,'strict_errors':err,'strict_precision':(n-err)/n if n else None,'strict_error_upper_95':upper_error_bound(err,n)}
    return {'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),'micro_f1':float(f1_score(y,pred,average='micro',zero_division=0)),'exact_match':float(np.mean(np.all(y==pred,axis=1))),'suggestion_coverage':float(pred.any(1).mean()),'strict_coverage':float(sel.any(1).mean()),'strict_label_precision':float(y[sel].mean()) if sel.any() else None,'per_label':out}

def predict(bundle,texts,emb):
    lex=lexical_matrix(bundle['vectorizers'],texts);p=[]
    for name,model in bundle['models'].items():
        x=features_for(bundle['kinds'][name],lex,emb);p.append(np.column_stack([calibrated(c,raw(m,x)) for m,c in zip(model,bundle['calibrators'][name])]))
    return np.mean(p,axis=0)

def fit_task(rows,emb,splits,task,boost=True,quick=False):
    data,y,labels,idx,excluded,dropped=task_data(rows,splits,task);texts=np.asarray([rows[i]['text'][:10000] for i in data],dtype=object);emb=np.asarray(emb)[data];a,c,d,e=[idx[k] for k in ('train','calibration','policy','test')];a=np.concatenate([a,idx['stack']])
    vec=lexical();lexical_matrix(vec,texts[a],True);lex=lexical_matrix(vec,texts);kinds=candidates(boost);models={};cals={};scores={}
    for name,kind in kinds.items():
        x=features_for(kind,lex,emb);ms=[];cs=[];ps=[]
        for j in range(len(labels)):
            model=make(name,quick);model.fit(x[a],y[a,j]);cal=LogisticRegression().fit(logit(raw(model,x[c])),y[c,j]);ms.append(model);cs.append(cal);ps.append(calibrated(cal,raw(model,x)))
        models[name]=ms;cals[name]=cs;scores[name]=np.column_stack(ps);print(task,'fitted',name,flush=True)
    scores['mean_ensemble']=np.mean(list(scores.values()),axis=0);policy={};ts={};st={}
    for name,p in scores.items():
        tt,ss=zip(*(thresholds(y[d,j],p[d,j]) for j in range(len(labels))));ts[name]=list(tt);st[name]=list(ss);policy[name]=metrics(y[d],p[d],tt,ss,labels)
    # Select by policy only, before computing test metrics.
    selected=max(policy,key=lambda k:(policy[k]['macro_f1'],policy[k]['strict_coverage'],k));names=list(models) if selected=='mean_ensemble' else [selected]
    bundle={'task':task,'labels':labels,'vectorizers':vec,'models':{k:models[k] for k in names},'calibrators':{k:cals[k] for k in names},'kinds':{k:kinds[k] for k in names},'thresholds':ts[selected],'strict_thresholds':st[selected],'selected':selected}
    tests={n:metrics(y[e],p[e],ts[n],st[n],labels) for n,p in scores.items()}
    report={'labels':labels,'unsupported':sorted(set(TOPICS if task=='topic' else PRIORITY if task=='importance' else ACTIONS)-set(labels)),'excluded':excluded,'dropped_for_partition_support':dropped,'partitions':{k:len(v) for k,v in idx.items()},'multilabel_rows':int((y.sum(1)>1).sum()),'selected_by_policy_macro_f1':selected,'policy':policy,'test':tests,'thresholds':dict(zip(labels,ts[selected])),'strict_thresholds':dict(zip(labels,st[selected])),'note':'Seed labels only; unannotated topics may be missing positives. Original stack partition pooled with train (no stacking). Per-label sigmoid calibration and unadjusted one-sided 95% binomial bounds are exploratory; correlated templates and selection uncertainty limit inference.'}
    return bundle,report

def enron_eval(bundle,rows,emb):
    labels=bundle['labels'];idx=[i for i,r in enumerate(rows) if r['origin']=='human_annotated' and len(r['topics'])==1 and r['topics'][0] in labels]
    if not idx:return {'evaluated':0,'status':'No supported human examples'}
    y=np.array([rows[i]['topics'][0] for i in idx]);p=predict(bundle,[rows[i]['text'][:10000] for i in idx],emb[idx]);top=np.array(labels)[p.argmax(1)];sel=p>=np.asarray(bundle['strict_thresholds']);pred=p>=np.asarray(bundle['thresholds']);truth=np.array([[int(l==t) for l in labels] for t in y]);return {'evaluated':len(idx),'label_counts':dict(Counter(y)),'top1_accuracy':float((top==y).mean()),'top1_report':classification_report(y,top,labels=sorted(set(y)|set(top)),output_dict=True,zero_division=0),'suggestion_coverage':float(pred.any(1).mean()),'annotated_label_recall':float(pred[truth==1].mean()),'strict_coverage':float(sel.any(1).mean()),'strict_agreement_with_observed_label':float(truth[sel].mean()) if sel.any() else None,'note':'Historical Enron coarse single-label mapping only; extra predicted topics may be unannotated. Not modern Gmail validation. No external tuning.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--embedding-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--no-boost',action='store_true');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);rows,splits,source=load_prepared(a.prepared)
    ready=[];skipped={}
    for task in TASKS:
        try:task_data(rows,splits,task);ready.append(task)
        except ValueError as exc:
            if task!='action':raise
            skipped[task]=str(exc)  # Optional seed action labels may be too sparse.
    # All tasks share one cache. Labels deliberately not included in embedding text.
    cache_rows=[(r['text'][:10000],0,r['id']) for r in rows];emb=cached_embeddings(cache_rows,a.embedding_dir,out/'embedding_cache',a.device)
    if emb.shape!=(len(rows),384) or not np.isfinite(emb).all():raise ValueError('Unexpected embedding matrix')
    result={'schema':VERSION,'records':len(rows),'prepared_sha256':source['records_sha256'],'splits_sha256':source['splits_sha256'],'embedding_sha256':digest(Path(a.embedding_dir)/'model.safetensors'),'tasks':{},'skipped_tasks':skipped,'production_ready':False};bundle={'schema':VERSION,'embedding_sha256':result['embedding_sha256'],'tasks':{}}
    import joblib, importlib.metadata as metadata
    checkpoint_key=hashlib.sha256(json.dumps({'schema':VERSION,'records':result['prepared_sha256'],'splits':result['splits_sha256'],'encoder':result['embedding_sha256'],'encoder_manifest':digest(Path(a.embedding_dir)/'PROVENANCE.json'),'device':a.device,'boost':not a.no_boost,'code':digest(Path(__file__)),'research_code':digest(Path(__file__).with_name('research_v10.py')),'embedding_code':digest(Path(__file__).with_name('models_v09.py')),'versions':{n:metadata.version(n) for n in ('numpy','scipy','scikit-learn','joblib','torch','transformers',*(() if a.no_boost else ('xgboost','catboost','lightgbm')))}},sort_keys=True).encode()).hexdigest()
    checkpoint_dir=out/'task_checkpoints'/checkpoint_key;checkpoint_dir.mkdir(parents=True,exist_ok=True)
    for task in ready:
        path=checkpoint_dir/(task+'.joblib');meta=checkpoint_dir/(task+'.json')
        if path.exists() and meta.exists() and digest(path)==json.loads(meta.read_text(encoding='utf-8'))['sha256']:
            # Locally generated trusted checkpoint only. Do not use downloaded joblib files.
            b,r=joblib.load(path);print(task,'verified checkpoint reused',flush=True)
        else:
            b,r=fit_task(rows,emb,splits,task,not a.no_boost)
            if task=='topic':r['enron_external']=enron_eval(b,rows,emb)
            tmp=path.with_suffix('.tmp');joblib.dump((b,r),tmp,compress=3);os.replace(tmp,path);atomic_json(meta,{'sha256':digest(path)})
        bundle['tasks'][task]=b;result['tasks'][task]=r
        print(json.dumps({'task':task,'selected':r['selected_by_policy_macro_f1'],'test':r['test'][r['selected_by_policy_macro_f1']]['macro_f1'],'strict_coverage':r['test'][r['selected_by_policy_macro_f1']]['strict_coverage']},indent=2),flush=True)
    result['checkpoint_key']=checkpoint_key
    tmp=out/'topic_models.tmp';joblib.dump(bundle,tmp,compress=3);os.replace(tmp,out/'topic_models.joblib');result['bundle_sha256']=digest(out/'topic_models.joblib');result['note']='Public seed research only. No local Gmail annotation, phishing model retraining, or mailbox changes. Action labels describe seed triage choices, not verified user obligations.';atomic_json(out/'report.json',result);print('V0.11b RESEARCH COMPLETE',flush=True)
if __name__=='__main__':main()
