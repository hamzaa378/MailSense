"""CPU-only English recovery and raw email domain adaptation, never modifies Gmail."""
import argparse,hashlib,json,time,math
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score,brier_score_loss
from acquire_v09 import digest,verify
from research_v10 import atomic_json,group_records,partitions,cached_embeddings,infer
from research_v012 import screen_new,split4,structural,probability,basic
from research_v013 import benchmark_metrics,save,old_train,isolate,axis_targets
from research_v011b import load_prepared
from refine_v011c import verified_matrix
from consolidated_v011 import verified_cache
from external_v10 import load_local
from english_data_v013 import likely_english,read_zenodo,read_nazario
from english_data_v014 import load
from english_seed_v013 import seeds,priority_seeds
from context_v014 import challenge_report,priority_review
from train_v09 import upper_error_bound
VERSION='v014.1'
PARTS=('train','calibration','policy','test')

def support(y,g,parts,mask=None):
    if mask is None:mask=np.ones(len(y),bool)
    return {k:{str(c):{'rows':int(np.sum(mask[ix]&(y[ix]==c))),'groups':len(set(g[ix][mask[ix]&(y[ix]==c)]))} for c in (0,1,2)} for k,ix in parts.items()}

def binary_indices(y,parts,positive):
    # Do not assume generic spam is nonphishing or phishing is unwanted spam.
    return {k:ix[np.isin(y[ix],[0,positive])] for k,ix in parts.items()}

def complete_support(y,g,parts,positive):
    return all(len(set(g[ix][y[ix]==c]))>=2 for ix in parts.values() for c in (0,positive))

def features(x,texts,kind):
    if kind=='semantic':return np.asarray(x)
    return np.hstack([x,np.stack([structural(t) for t in texts])*.05])

def fit_model(z,y,g,parts,positive,extra=None):
    a,c=parts['train'],parts['calibration'];gc=Counter(g[a]);w=np.array([1/math.sqrt(gc[v]) for v in g[a]]);w/=w.mean();xx=z[a];yy=(y[a]==positive).astype(int)
    if extra is not None:
        ex,ey=extra;xx=np.concatenate([xx,ex]);yy=np.r_[yy,(ey==positive).astype(int)];w=np.r_[w,np.full(len(ey),.5*len(a)/len(ey))]
    m=LogisticRegression(C=1,max_iter=600,class_weight='balanced',random_state=140).fit(xx,yy,sample_weight=w)
    cal=LogisticRegression(C=1,max_iter=300,random_state=140).fit(m.decision_function(z[c]).reshape(-1,1),(y[c]==positive).astype(int))
    return m,cal

def gate(y,p,g,positive,target=.0025):
    """Use both row and group one-sided bounds. All negatives are labelled ham only."""
    y=np.asarray(y);p=np.asarray(p);g=np.asarray(g);neg=y==0;ng=len(set(g[neg]));n=int(neg.sum());best=None
    if not n or upper_error_bound(0,n)>target or upper_error_bound(0,ng)>target:return {'threshold':1.000001,'feasible_nonzero':False,'negative_rows':n,'negative_groups':ng,'zero_error_group_upper_95':upper_error_bound(0,ng),'target':target}
    for t in sorted(set(p),reverse=True):
        flag=p>=t;fp=int((flag&neg).sum());fg=len(set(g[flag&neg]));tp=int((flag&(y==positive)).sum())
        if max(upper_error_bound(fp,n),upper_error_bound(fg,ng))>target:break
        if tp and (best is None or (tp,-fp,float(t))>best):best=(tp,-fp,float(t))
    return {'threshold':best[2] if best else 1.000001,'feasible_nonzero':bool(best),'negative_rows':n,'negative_groups':ng,'zero_error_group_upper_95':upper_error_bound(0,ng),'target':target}

def measure(y,p,g,positive,t):
    yy=(y==positive).astype(int);n=int((y==0).sum());ng=len(set(g[y==0]));flags=p>=t;fp=int((flags&(y==0)).sum());fg=len(set(g[flags&(y==0)]))
    if len(set(yy))==2:r=basic(yy,p,t)
    else:r={'rows':len(y),'positives':int(yy.sum()),'recall':float(flags[yy==1].mean()) if yy.any() else None,'fpr':fp/n if n else None,'precision':None,'roc_auc':None,'threshold':float(t),'note':'One-class evaluation, no discrimination/precision claim'}
    r.update(negative_rows=n,negative_groups=ng,false_positive_rows=fp,ham_fpr_upper_95=upper_error_bound(fp,n) if n else None,ham_group_fpr_upper_95=upper_error_bound(fg,ng) if ng else None)
    return r

def advisory_threshold(y,p,positive):
    # Research review queue only, prefer recall subject to observed ham FPR <=5% on policy.
    yy=y==positive;best=None
    for t in sorted(set([1.000001]+list(map(float,p))),reverse=True):
        pred=p>=t;fpr=float(pred[~yy].mean())
        if fpr>.05:break
        rank=(float(fbeta_score(yy,pred,beta=2,zero_division=0)),float(pred[yy].mean()),float(t))
        if best is None or rank>best:best=rank
    return best[2] if best else 1.000001

def experiment(x,text,y,g,parts,positive,extra=None):
    parts=binary_indices(y,parts,positive);r={'support':support(y,g,parts),'positive':positive,'negative':'ham only','status':'SKIPPED: insufficient binary class-group support'}
    if not complete_support(y,g,parts,positive):return None,r
    d,e=parts['policy'],parts['test'];candidates={};models={}
    for kind in ('semantic','semantic_structure'):
        z=features(x,text,kind);extras=[('native',None)]
        if extra is not None:
            ex,et,ey=extra;extras.append(('transfer',(features(ex,et,kind),ey)))
        for mode,add in extras:
            name=kind+'_'+mode;m=fit_model(z,y,g,parts,positive,add);p=probability(m,z[d]);a=advisory_threshold(y[d],p,positive);strict=gate(y[d],p,g[d],positive);metric=measure(y[d],p,g[d],positive,a);sm=measure(y[d],p,g[d],positive,strict['threshold'])
            # Policy only. No test, v13 benchmark or fresh-control influence.
            rank=(int(strict['feasible_nonzero']),sm['recall'] or 0,float(fbeta_score(y[d]==positive,p>=a,beta=2,zero_division=0)),-metric['brier'])
            candidates[name]={'advisory':metric,'strict':sm,'gate':strict};models[name]=(rank,m,kind,a,strict,z)
    winner=max(models,key=lambda k:models[k][0]);_,m,kind,a,strict,z=models[winner];p=probability(m,z[e]);train=parts['train'];centroid=z[train,:x.shape[1]].mean(0);norm=np.linalg.norm(centroid);centroid=centroid/max(norm,1e-12);sim=x[train]@centroid/np.maximum(np.linalg.norm(x[train],axis=1),1e-12);ood=float(np.quantile(sim,.01))
    h={'model':m,'kind':kind,'threshold':a,'strict_threshold':strict['threshold'],'positive':positive,'centroid':centroid,'ood_floor':ood}
    r.update(status='COMPLETE',selected=winner,policy_candidates=candidates,test_advisory=measure(y[e],p,g[e],positive,a),test_strict=measure(y[e],p,g[e],positive,strict['threshold']),test_fixed_0_5=measure(y[e],p,g[e],positive,.5),note='Within-corpus grouped development test. Binary target versus ham only. Strict gate does not establish full phishing-versus-all-negative security readiness.')
    return h,r

def predict_head(h,x,text):
    p=probability(h['model'],features(x,text,h['kind']));sim=x@h['centroid']/np.maximum(np.linalg.norm(x,axis=1),1e-12);return p,sim<h['ood_floor']

def replay(h,x,rows):
    p,ood=predict_head(h,x,[r['text'] for r in rows]);return {'advisory':benchmark_metrics(rows,p,h['threshold']),'strict':benchmark_metrics(rows,p,h['strict_threshold']),'ood_count':int(ood.sum()),'note':'OOD centroid screen is diagnostic, not calibrated; benchmark previously inspected, no tuning.'}

def validate_v13(run,public,prepared,old,reference,embedding):
    prev=json.loads((Path(run)/'report.json').read_text(encoding='utf-8'));rows=read_zenodo(public);naz,_=read_nazario(public);allrows=rows+naz
    protected=[r['text'] for r in prepared]+[r[0] for r in old]+[r['text'] for r in seeds()+priority_seeds()]
    retained,screen=screen_new(allrows,protected,reference)
    if len(retained)!=prev['external']['evaluated'] or dict(Counter(r['source'] for r in retained))!=prev['external']['retained_by_source']:raise ValueError('v0.13 external replay row count mismatch')
    x,key=verified_cache([(r['text'],r['labels']['phishing']) for r in retained],embedding,Path(run)/'english_external_cache')
    return allrows,retained,x,key,prev

def priority_replay(prepared,splits,run,embedding,previous):
    """Reconstruct exactly the v0.13 authored test rows and replay the frozen high head.
    No training, threshold changes, personal messages or new embeddings."""
    import joblib
    new=seeds()+priority_seeds();legacy,_=old_train(prepared,splits);full=legacy+new;keep,_=isolate(full)
    ti=np.array([i-len(legacy) for i in keep if full[i]['part']=='test' and full[i]['importance'] is not None],dtype=int)
    rr=[new[i] for i in ti];oldreport=previous['topic_priority']['metrics']['importance']['labels']['High']['test']
    if len(rr)!=oldreport['rows']:raise ValueError('Priority replay row count mismatch')
    path=Path(run)/'english_topics.joblib'
    if digest(path)!=previous['topic_priority']['bundle_sha256']:raise ValueError('v0.13 topic model integrity mismatch')
    b=joblib.load(path)
    if b['schema']!='v013.1' or b['encoder_sha256']!=digest(Path(embedding)/'model.safetensors'):raise ValueError('Topic model identity mismatch')
    xx,key=verified_cache([(r['text'][:10000],0) for r in new],embedding,Path(run)/'english_topic_cache')
    h=b['heads']['importance']['High'];z=b['features'].transform(rr,xx[ti],h['kind']);p=probability(h['model'],z);y=np.array([int(r['importance']=='High') for r in rr]);g=np.array([r['audit_group'] for r in rr]);pred=p>=h['threshold'];oldrec=float(pred[y==1].mean())
    if int(y.sum())!=oldreport['positives'] or abs(oldrec-oldreport['recall'])>1e-10:raise ValueError('Frozen high-priority replay mismatch')
    review=np.array([priority_review(r['subject'],r['body'])['priority_review'] for r in rr]);combined=pred|review
    def stats(flag):
        from sklearn.metrics import precision_score,recall_score,f1_score,confusion_matrix
        return {'precision':float(precision_score(y,flag,zero_division=0)),'recall':float(recall_score(y,flag,zero_division=0)),'f1':float(f1_score(y,flag,zero_division=0)),'confusion':confusion_matrix(y,flag,labels=[0,1]).tolist()}
    return {'rows':len(rr),'positives':int(y.sum()),'groups':len(set(g)),'cache_rows':len(xx),'cache_fingerprint':key,'frozen_high_head':stats(pred),'context_only_review':stats(review),'union_review_queue':stats(combined),'note':'Previously inspected authored test families, development replay only. Union creates a review cue, not automatic high-priority assignment. Strict threshold unchanged.'}

def split_raw(rows):
    # Hold out entire groups touching the fresh control source.
    held={r['group'] for r in rows if r['role']=='control'};dev=np.array([i for i,r in enumerate(rows) if r['role']=='development' and r['group'] not in held],dtype=int);control=np.array([i for i,r in enumerate(rows) if r['role']=='control'],dtype=int)
    return dev,control

def main(argv=None,resource=None):
    p=argparse.ArgumentParser()
    for k in ('prepared','embedding-dir','baseline','reference','output','public-root','v013-run','v013-public'):p.add_argument('--'+k,required=True)
    a=p.parse_args(argv);out=Path(a.output);out.mkdir(parents=True,exist_ok=True);start=time.monotonic();verify(a.embedding_dir,'embedding')
    prepared,splits,pr=load_prepared(a.prepared);old,x,cache=verified_matrix(a.reference,a.embedding_dir,a.baseline);base,br=load_local(a.baseline,a.embedding_dir)
    if base['sample_signatures']!=[r[2] for r in old]:raise ValueError('Original model sample ordering mismatch')
    y=np.array([r[1] for r in old]);g=group_records(old);text=[r[0] for r in old];parts=partitions(y,g);eligible=np.array([likely_english(t) for t in text]);ep={k:v[eligible[v]] for k,v in parts.items()};print('ORIGINAL ENGLISH SUPPORT AUDIT',json.dumps(support(y,g,parts,eligible)),flush=True)
    raw,acq=load(a.public_root)
    prev_path=Path(a.v013_run)/'report.json';prev=json.loads(prev_path.read_text(encoding='utf-8'))
    for name,meta in prev['external']['provenance'].items():
        if digest(Path(a.v013_public)/name)!=meta['sha256']:raise ValueError('v0.13 protected benchmark integrity mismatch')
    if digest(Path(a.v013_run)/'english_topics.joblib')!=prev['topic_priority']['bundle_sha256']:raise ValueError('v0.13 topic model integrity mismatch')
    identity={'code':{n:digest(Path(__file__).with_name(n)) for n in ('research_v014.py','english_data_v014.py','context_v014.py','research_v013.py')},'baseline':br['bundle_sha256'],'cache':cache['fingerprint'],'previous_report':digest(prev_path),'prepared':pr['records_sha256'],'new_sources':{k:v.get('sha256') for k,v in acq.items()},'protected_sources':{k:v['sha256'] for k,v in prev['external']['provenance'].items()}}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();rp=out/'report.json';bp=out/'security_v014.joblib'
    if rp.exists() and bp.exists():
        saved=json.loads(rp.read_text(encoding='utf-8'))
        if saved.get('run_key')==key and saved.get('status')=='COMPLETE' and saved.get('bundle_sha256')==digest(bp):print(json.dumps(saved,indent=2));print('VERIFIED V0.14 COMPLETED CHECKPOINT REUSED',flush=True);return
    result={'schema':VERSION,'status':'RUNNING','run_key':key,'resource':resource,'production_ready':False,'multilingual':'DEFERRED','original':{'support_before':support(y,g,parts),'support_after':support(y,g,parts,eligible),'eligible':int(eligible.sum()),'media_provenance':'unknown, mixed email/SMS; cannot reconstruct type','cache_rows':len(x)},'priority_diagnostic':challenge_report(),'sources':acq,'identity':identity};heads={}
    checkpoint=out/'original_recovery.joblib';cm=out/'original_recovery.json'
    restored=False
    if checkpoint.exists() and cm.exists():
        meta=json.loads(cm.read_text(encoding='utf-8'))
        if meta.get('key')==key and meta.get('sha256')==digest(checkpoint):
            import joblib
            stage=joblib.load(checkpoint);heads.update(stage['heads']);result['original'].update(stage['results']);restored=True
    if not restored:
        stage_results={}
        for axis,pos in [('phishing',1),('spam',2)]:
            h,r=experiment(x,text,y,g,ep,pos);result['original'][axis]=r;stage_results[axis]=r
            if h:heads['original_'+axis]=h
            if pos==1 and h:
                ei=binary_indices(y,ep,pos)['test'];_,fp=infer(base,[text[i] for i in ei],x[ei]);r['frozen_v10_same_test']=measure(y[ei],fp,g[ei],pos,base['threshold'])
        atomic_json(cm,{'key':key,'sha256':save(checkpoint,{'heads':heads,'results':stage_results})})
    result['original']['checkpoint_reused']=restored
    atomic_json(rp,result);print('ORIGINAL RECOVERY STAGE',json.dumps({k:result['original'][k]['status'] for k in ('phishing','spam')}),flush=True)
    result['priority_development_replay']=priority_replay(prepared,splits,a.v013_run,a.embedding_dir,prev);print('FROZEN PRIORITY REPLAY PASS',flush=True)
    atomic_json(rp,result)
    allbench,bench,bx,bkey,_=validate_v13(a.v013_run,a.v013_public,prepared,old,a.reference,a.embedding_dir);result['external_cache']={'rows':len(bx),'fingerprint':bkey,'regenerated':0};print('V013 EXTERNAL CACHE VERIFIED',len(bx),flush=True)
    protected=text+[r['text'] for r in prepared]+[r['text'] for r in allbench]+[r['text'] for r in seeds()+priority_seeds()]
    clean,screen=screen_new(raw,protected,a.reference) if raw else ([],{'input':0,'retained':0});result['raw_email']={'screen':screen,'source_counts':dict(Counter(r['source'] for r in clean)),'note':'Raw email only, English heuristic. Historical ham vs recent phishing may confound source with label; no proven source independence.'}
    if clean:
        ry=np.array([r['labels']['class'] for r in clean]);rg=np.array([r['group'] for r in clean]);rt=[r['text'] for r in clean];dev,control=split_raw(clean);result['raw_email']['dev_rows']=len(dev);result['raw_email']['control_rows']=len(control)
        rx=cached_embeddings([(r['text'],r['labels']['class']) for r in clean],a.embedding_dir,out/'raw_email_cache','cpu');result['raw_email']['embedding_rows']=len(rx)
        for axis,pos in [('phishing',1),('spam',2)]:
            ix=dev[np.isin(ry[dev],[0,pos])];res={'status':'SKIPPED: insufficient new raw-email class-group support'}
            try:sp=split4(ry[ix],rg[ix]);sp={k:ix[v] for k,v in sp.items()}
            except ValueError as exc:res['reason']=str(exc)
            else:
                aold=ep['train'];aold=aold[np.isin(y[aold],[0,pos])];extra=(x[aold],[text[i] for i in aold],y[aold]) if set(y[aold])=={0,pos} else None
                h,res=experiment(rx,rt,ry,rg,sp,pos,extra)
                if h:
                    heads['raw_'+axis]=h
                    if pos==1:
                        ti=sp['test'];_,fp=infer(base,[rt[i] for i in ti],rx[ti]);res['frozen_v10_same_test']=measure(ry[ti],fp,rg[ti],pos,base['threshold'])
                    res['partitions']={k:{'rows':len(v),'groups':len(set(rg[v])),'sources':dict(Counter(clean[i]['source'] for i in v))} for k,v in sp.items()}
                    if len(control):
                        cp,ood=predict_head(h,rx[control],[rt[i] for i in control]);res['fresh_historical_ham_control']={'advisory':measure(ry[control],cp,rg[control],pos,h['threshold']),'strict':measure(ry[control],cp,rg[control],pos,h['strict_threshold']),'ood_count':int(ood.sum())}
                    ei=ep['test'];ei=ei[np.isin(y[ei],[0,pos])]
                    if len(ei):
                        pp,ood=predict_head(h,x[ei],[text[i] for i in ei]);res['original_development_replay']=measure(y[ei],pp,g[ei],pos,h['threshold'])
            result['raw_email'][axis]=res
    else:result['raw_email']['status']='SKIPPED: no verified new records survived screening'
    for name,h in heads.items():
        if h['positive']!=1:continue
        result.setdefault('external_development_replays',{})[name]={}
        for source in ('zenodo_v3','nazario_2025'):
            ii=np.array([i for i,r in enumerate(bench) if r['source']==source],dtype=int)
            if len(ii):result['external_development_replays'][name][source]=replay(h,bx[ii],[bench[i] for i in ii])
    result['topic']={'status':'FROZEN','v013_topic':prev['topic_priority']['metrics']['topic']['test_aggregate'],'v013_importance':prev['topic_priority']['metrics']['importance']['test_aggregate'],'note':'No representative complete-topic corpus acquired. No repeated synthetic training; v0.13 models preserved.'}
    result['bundle_sha256']=save(bp,{'schema':VERSION,'heads':heads,'encoder_sha256':digest(Path(a.embedding_dir)/'model.safetensors'),'advisory_only':True});result['status']='COMPLETE';result['elapsed_seconds']=round(time.monotonic()-start,3);atomic_json(rp,result);print(json.dumps(result,indent=2));print('V0.14 RESEARCH EXECUTION COMPLETE; model quality not approved',flush=True)
