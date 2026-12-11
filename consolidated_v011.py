"""CPU-only frozen-model parity, feature shift and Enron adaptation research.
No Gmail access, no Spanish training, no neural recomputation or deployment.
"""
import argparse,json,hashlib,time
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix, roc_auc_score, average_precision_score
from acquire_v09 import digest,verify
from evaluate_v011a import fingerprint
from research_v10 import atomic_json,lexical_matrix,features_for,scores,infer,binary_metrics
from research_v011b import load_prepared,predict,enron_eval,task_data,metrics as topic_metrics
from shadow_v011b import load_local as load_topic
from external_v10 import load_local as load_security
from external_v011c import load_refined
from refine_v011c import predict_refined

VERSION='v011.consolidated.1'

def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def verified_cache(rows,embedding,cache):
    key=fingerprint(rows,embedding,'cpu',64);root=Path(cache)/key;parts=[]
    for i in range(0,len(rows),64):
        p=root/f'{i:07d}.npy'
        if not p.is_file() or not p.with_suffix('.sha256').is_file() or digest(p)!=p.with_suffix('.sha256').read_text().strip():raise ValueError('Missing or invalid cache batch; no regeneration: '+str(i))
        v=np.load(p,allow_pickle=False)
        if v.shape!=(min(64,len(rows)-i),384) or v.dtype!=np.float32 or not np.isfinite(v).all():raise ValueError('Cache shape/dtype mismatch')
        parts.append(v)
    if not parts:raise ValueError('Empty cache')
    return np.concatenate(parts),key

def summary(y,p,labels):
    y=np.asarray(y);p=np.asarray(p);return {'rows':len(y),'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=labels,average='macro',zero_division=0)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'labels':list(labels),'confusion':confusion_matrix(y,p,labels=labels).tolist(),'predicted_counts':dict(Counter(p.tolist()))}

def drift(a,b):
    a=np.asarray(a);b=np.asarray(b);u=a.mean(0);v=b.mean(0);den=np.linalg.norm(u)*np.linalg.norm(v)
    return {'reference_rows':len(a),'target_rows':len(b),'centroid_cosine':float(u@v/den) if den else None,'mean_vector_l2_distance':float(np.linalg.norm(u-v)),'reference_mean_norm':float(np.linalg.norm(a,axis=1).mean()),'target_mean_norm':float(np.linalg.norm(b,axis=1).mean())}

def lexical_shift(vec,texts):
    x=lexical_matrix(vec,texts);return {'rows':len(texts),'mean_nonzero_features':float(np.diff(x.indptr).mean()),'zero_feature_rows':int(np.sum(np.diff(x.indptr)==0))}

def text_diagnostic(texts):
    from models_v09 import message_text
    changed=0;lengths=[];raw_lengths=[];empty=0
    for text in texts:
        subject,sep,body=text.partition('\n')
        cleaned=message_text({'subject':subject if sep else '', 'body':body if sep else subject})
        changed+=cleaned!=text;empty+=not bool(cleaned);lengths.append(len(cleaned));raw_lengths.append(len(text))
    return {'rows':len(texts),'changed_by_gmail_style_preprocessing':changed,'empty_after_preprocessing':empty,'mean_raw_characters':float(np.mean(raw_lengths)),'mean_clean_characters':float(np.mean(lengths)),'note':'Approximate reconstruction from first newline; prepared records do not preserve original subject/body separately. No new predictions or claimed parity from this diagnostic.'}

def topic_audit(rows,splits,x,bundle,report):
    b=bundle['tasks']['topic'];data,y,labels,parts,_,_=task_data(rows,splits,'topic');train=data[np.concatenate([parts['train'],parts['stack']])];test=data[parts['test']];h=np.array([i for i,r in enumerate(rows) if r['origin']=='human_annotated' and len(r['topics'])==1 and r['topics'][0] in labels],dtype=int)
    if not len(h):raise ValueError('No mapped Enron rows')
    texts=[r['text'][:10000] for r in rows];saved=report['tasks']['topic']['enron_external'];replay=enron_eval(b,rows,x)
    if replay['evaluated']!=saved['evaluated'] or abs(replay['top1_accuracy']-saved['top1_accuracy'])>1e-10:raise ValueError('Frozen Enron parity mismatch')
    p=predict(b,[texts[i] for i in h],x[h]);p2=np.concatenate([predict(b,[texts[i] for i in h[j:j+64]],x[h[j:j+64]]) for j in range(0,len(h),64)])
    if not np.allclose(p,p2,atol=1e-6,rtol=1e-6):raise ValueError('Batch parity mismatch')
    seed_p=predict(b,[texts[i] for i in test],x[test]);seed=topic_metrics(y[parts['test']],seed_p,b['thresholds'],b['strict_thresholds'],b['labels']);saved_seed=report['tasks']['topic']['test'][b['selected']]
    for k in ('macro_f1','micro_f1','exact_match','suggestion_coverage','strict_coverage'):
        if abs(seed[k]-saved_seed[k])>1e-10:raise ValueError('Frozen seed parity mismatch: '+k)
    truth=np.array([rows[i]['topics'][0] for i in h]);top=np.asarray(b['labels'])[p.argmax(1)];coarse=sorted(set(truth));coarse_ix=[b['labels'].index(l) for l in coarse];restricted=np.asarray(coarse)[p[:,coarse_ix].argmax(1)]
    raw=Counter();mapping=Counter()
    for i in h:
        for entry in rows[i].get('raw_labels') or []:
            if len(entry)==3 and entry[0]==1 and entry[2]>=2:raw[str(entry[1])]+=1;mapping[str(entry[1])+' -> '+rows[i]['topics'][0]]+=1
    out={'frozen_seed_replay':seed,'frozen_replay':replay,'batch_max_abs_difference':float(np.max(abs(p-p2))),'raw_genre_counts':dict(raw),'genre_mapping_counts':dict(mapping),'restricted_coarse_diagnostic':summary(truth,restricted,coarse),'majority_baseline':float(max(Counter(truth).values())/len(truth)),'embedding_shift':drift(x[train],x[h]),'lexical_seed_test':lexical_shift(b['vectorizers'],[texts[i] for i in test]),'lexical_enron':lexical_shift(b['vectorizers'],[texts[i] for i in h]),'preprocessing_seed':text_diagnostic([texts[i] for i in test]),'preprocessing_enron':text_diagnostic([texts[i] for i in h]),'note':'Coarse restriction uses known benchmark label support; diagnostic only, not a deployable router. Historical labels and original seed taxonomy differ.'}
    return out,h,p

def adaptation(rows,x,h,p,labels):
    # All Enron data already inspected as external evidence. No claim of new independent test.
    y=np.array([rows[i]['topics'][0] for i in h]);g=np.array([str(rows[i]['group']) for i in h]);classes=sorted(set(y));counts={c:len(set(g[y==c])) for c in classes};out={'group_support':counts,'note':'Enron development-only group-disjoint CV; prior external corpus already inspected. Fixed E5 LR, no hyperparameter selection, no persisted classifier.'}
    if len(classes)<2 or min(counts.values())<3:out['status']='SKIPPED: insufficient class-group support';return out
    pred=np.empty(len(y),dtype=object);base=np.asarray(labels)[p.argmax(1)];folds=[]
    for a,b in StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=110).split(x[h],y,g):
        if set(g[a])&set(g[b]) or set(y[a])!=set(classes) or set(y[b])!=set(classes):out['status']='SKIPPED: no valid three-fold support';return out
        model=LogisticRegression(C=1.,max_iter=500,class_weight='balanced',random_state=110).fit(x[h[a]],y[a]);pred[b]=model.predict(x[h[b]]);folds.append({'train':len(a),'test':len(b),'train_groups':len(set(g[a])),'test_groups':len(set(g[b]))})
    # All rows accounted for; baseline accuracy includes out-of-taxonomy predictions as incorrect.
    out.update(status='COMPLETE',folds=folds,adapted=summary(y,pred,classes),frozen=summary(y,base,sorted(set(y)|set(base))),majority_accuracy=float(max(Counter(y).values())/len(y)))
    return out

def security_audit(base,rows,x,old,ref=None):
    y=np.array([{'legitimate':0,'phishing':1}[r['label']] for r in rows]);texts=[r['text'] for r in rows];_,p=infer(base,texts,x);m=binary_metrics(y,p,base['threshold'])
    for k in ('positives','negatives','false_positives','true_positives'):
        if m[k]!=old['metrics']['baseline'][k]:raise ValueError('Frozen Spanish replay mismatch: '+k)
    if ref is not None:
        r=binary_metrics(y,predict_refined(ref,base,texts,x),ref['threshold'])
        for k in ('positives','negatives','false_positives','true_positives'):
            if r[k]!=old['metrics']['refinement'][k]:raise ValueError('Frozen refinement replay mismatch: '+k)
    lex=lexical_matrix(base['vectorizers'],texts);components={}
    for name,(kind,model) in base['models'].items():
        v=scores(model,features_for(kind,lex,x),[0,1,2]);components[name]={'feature_family':kind,'roc_auc':float(roc_auc_score(y,v[:,1])),'average_precision':float(average_precision_score(y,v[:,1])),'top_class_counts':{str(k):int(n) for k,n in Counter(v.argmax(1)).items()}}
    return {'frozen_metrics':m,'component_diagnostics':components,'lexical':lexical_shift(base['vectorizers'],texts),'note':'Frozen Spanish benchmark; no threshold search, candidate selection, fitting, or deployment. Component metrics are diagnostic; prior benchmark already inspected.'}

def main(argv=None,resource=None):
    p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--topic-run',required=True);p.add_argument('--embedding-dir',required=True);p.add_argument('--baseline',required=True);p.add_argument('--refinement',required=True);p.add_argument('--external-run',required=True);p.add_argument('--output',required=True);a=p.parse_args(argv);start=time.monotonic();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);verify(a.embedding_dir,'embedding');rows,splits,source=load_prepared(a.prepared);tr=read_json(Path(a.topic_run)/'report.json')
    if source['records_sha256']!=tr['prepared_sha256'] or source['splits_sha256']!=tr['splits_sha256']:raise ValueError('Prepared corpus mismatch')
    b=load_topic(a.topic_run,a.embedding_dir);x,key=verified_cache([(r['text'][:10000],0,r['id']) for r in rows],a.embedding_dir,Path(a.topic_run)/'embedding_cache');print('TOPIC CACHE VERIFIED',len(x),flush=True)
    sr=read_json(Path(a.external_run)/'report.json');screen=Path(a.external_run)/'screen'/'screened.json';sa=read_json(screen.parent/'report.json');base,br=load_security(a.baseline,a.embedding_dir);ref=load_refined(a.refinement,br)
    if digest(screen)!=sa['screened_sha256'] or sa!=sr['screening'] or sa['reference_sha256']!=br['provenance']['dataset_sha256']:raise ValueError('Spanish provenance mismatch')
    ext=read_json(screen);ex,ekey=verified_cache([(r['text'],{'legitimate':0,'phishing':1}[r['label']]) for r in ext],a.embedding_dir,Path(a.external_run)/'embedding_cache');print('SPANISH CACHE VERIFIED',len(ex),flush=True)
    topic,h,probs=topic_audit(rows,splits,x,b,tr);print('FROZEN TOPIC PARITY PASS',flush=True)
    security=security_audit(base,ext,ex,sr,ref);print('FROZEN SECURITY PARITY PASS',flush=True)
    result={'schema':VERSION,'resource':resource,'cache':{'topic_rows':len(x),'topic_fingerprint':key,'spanish_rows':len(ex),'spanish_fingerprint':ekey,'neural_inference_rows':0},'topic':topic,'enron_adaptation':adaptation(rows,x,h,probs,b['tasks']['topic']['labels']),'security':security,'provenance':{'topic_bundle':tr['bundle_sha256'],'security_bundle':br['bundle_sha256'],'refinement_bundle':digest(Path(a.refinement)/'refinement.joblib'),'prepared':source['records_sha256'],'spanish':sa['screened_sha256']},'production_ready':False,'elapsed_seconds':round(time.monotonic()-start,3)};atomic_json(out/'report.json',result);print(json.dumps(result,indent=2));print('V0.11 CONSOLIDATED RESEARCH COMPLETE',flush=True)
if __name__=='__main__':raise SystemExit('Use cpu_v011.py to enforce CPU-only execution')
