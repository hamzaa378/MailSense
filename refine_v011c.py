"""Research-only refinement on verified v0.10 embeddings. No mailbox access.
The previously inspected test partition is a development replay, not a fresh test.
Only load joblib bundles generated locally and trusted by the operator.
"""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score
from research_v10 import (atomic_json, partitions, group_records, lexical_matrix, features_for, scores, calibrators, calibrated, strict_threshold, binary_metrics, infer)
from evaluate_v011a import cache_check
from external_v10 import load_local
from train_v09 import load_public, upper_error_bound
from acquire_v09 import digest

VERSION='v011c.refine.1'

def verified_matrix(csv,embedding,run):
    audit=cache_check(csv,embedding,run)
    if audit['status']!='VERIFIED REUSABLE':raise ValueError('Incomplete cache; no automatic recomputation')
    rows=load_public(csv,10000,seed=610)
    root=Path(run)/'embedding_cache'/audit['fingerprint'];arrays=[]
    for i in range(0,len(rows),64):
        p=root/f'{i:07d}.npy'
        if digest(p)!=p.with_suffix('.sha256').read_text().strip():raise ValueError('Cache changed')
        a=np.load(p,allow_pickle=False)
        if a.shape!=(min(64,len(rows)-i),384) or a.dtype!=np.float32 or not np.isfinite(a).all():raise ValueError('Invalid cache batch')
        arrays.append(a)
    return rows,np.concatenate(arrays),audit

def mining_weights(x,y,g):
    """All training rows receive group-disjoint out-of-fold scores, not in-sample scores."""
    y=np.asarray(y);g=np.asarray(g);p=np.full(len(y),np.nan)
    for a,b in StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=617).split(x,y,g):
        if len(set(y[a]))!=3 or set(g[a])&set(g[b]):raise ValueError('Invalid mining split')
        m=LogisticRegression(max_iter=500,class_weight='balanced',random_state=617).fit(x[a],y[a]);p[b]=scores(m,x[b],[0,1,2])[:,1]
    if not np.isfinite(p).all():raise ValueError('Incomplete OOF mining')
    weights=np.ones(len(y));summary={}
    for label in (0,1,2):
        ix=np.where(y==label)[0];rank=ix[np.argsort(p[ix] if label==1 else -p[ix],kind='stable')];hard=rank[:max(1,len(ix)//5)];weights[hard]=3.;summary[str(label)]=len(hard)
    return weights,summary

def metrics(y,p,t,g):
    r=binary_metrics(y,p,t);flags=p>=t
    r['accuracy']=float(accuracy_score(y==1,flags));r['f1']=float(f1_score(y==1,flags,zero_division=0))
    for name,mask in [('nonphishing',y!=1),('ham',y==0)]:
        total=len(set(g[mask]));err=len(set(g[mask&flags]));r[name+'_group_false_flag_bound']=upper_error_bound(err,total);r[name+'_groups']=total
    return r

def refine(base,texts,emb,y,g,target=.005,ham=.0025):
    y=np.asarray(y);g=np.asarray(g);texts=np.asarray(texts,dtype=object);split=partitions(y,g);a,c,d,e=[split[k] for k in ('train','calibration','policy','test')]
    # Baseline's vectorizer was fitted only on the original training split. Inner mining uses
    # its vocabulary (unsupervised on full training subset); no held-out texts influence fitting.
    lex=lexical_matrix(base['vectorizers'],texts);x=features_for('hybrid',lex,emb);w,summary=mining_weights(x[a],y[a],g[a]);head=LogisticRegression(max_iter=700,class_weight='balanced',random_state=617).fit(x[a],y[a],sample_weight=w)
    _,old=infer(base,texts,emb);new=scores(head,x,[0,1,2])[:,1];candidates=[];reports={};cal_store={}
    for weight in (.25,.5,.75,1.):
        raw=(1-weight)*old+weight*new
        for method,cal in calibrators(raw[c],y[c]==1).items():
            p=calibrated(cal,method,raw);gate=strict_threshold(y[d],p[d],target,ham);r=metrics(y[d],p[d],gate['threshold'],g[d]);key=f'{weight}:{method}';reports[key]={'gate':gate,'policy':r};cal_store[key]=(weight,method,cal,p)
            candidates.append(((int(gate['feasible_nonzero']),r['recall'] or 0,-r['brier']),key))
    # Retain frozen original operating point as a contender. Do not loosen it on replay test.
    r=metrics(y[d],old[d],base['threshold'],g[d]);ok=r['fpr_upper_95']<=target and r['ham_fpr_upper_95']<=ham and (r['recall'] or 0)>0
    reports['frozen_v10']={'policy':r,'gate':{'threshold':base['threshold'],'feasible_nonzero':bool(ok)}};candidates.append(((int(ok),r['recall'] or 0,-r['brier']),'frozen_v10'))
    _,winner=max(candidates);t=reports[winner]['gate']['threshold'];weight,method,cal,p=cal_store[winner] if winner!='frozen_v10' else (0.,None,None,old)
    result={'selected':winner,'mined_training_rows':summary,'policy_candidates':reports,'baseline_replay':metrics(y[e],old[e],base['threshold'],g[e]),'selected_replay':metrics(y[e],p[e],t,g[e]),'partitions':{k:len(v) for k,v in split.items()},'production_ready':False,'note':'Previously inspected v0.10 test split is a development replay, not independent validation. Group bounds measure any false flag within a negative-containing group; approximate grouping does not establish independence. No security deployment.'}
    return {'schema':VERSION,'head':head,'weight':weight,'method':method,'calibrator':cal,'threshold':t},result

def predict_refined(ref,base,texts,emb):
    _,old=infer(base,texts,emb)
    if ref['weight']==0:return old
    x=features_for('hybrid',lexical_matrix(base['vectorizers'],texts),emb);p=scores(ref['head'],x,[0,1,2])[:,1];return calibrated(ref['calibrator'],ref['method'],(1-ref['weight'])*old+ref['weight']*p)

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--embedding-dir',required=True);p.add_argument('--baseline',required=True);p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    base,report=load_local(a.baseline,a.embedding_dir);rows,x,audit=verified_matrix(a.csv,a.embedding_dir,a.baseline)
    if base['sample_signatures']!=[r[2] for r in rows]:raise ValueError('Baseline sample order mismatch')
    key=hashlib.sha256((VERSION+audit['fingerprint']+report['bundle_sha256']+digest(Path(__file__))).encode()).hexdigest();path=out/'refinement.joblib';rp=out/'report.json'
    if rp.exists() and path.exists():
        saved=json.loads(rp.read_text(encoding='utf-8'))
        if saved.get('key')==key and saved.get('bundle_sha256')==digest(path):print(json.dumps(saved,indent=2));print('VERIFIED REFINEMENT REUSED');return
    y=np.array([r[1] for r in rows]);g=group_records(rows);ref,result=refine(base,[r[0] for r in rows],x,y,g);
    for field in ('positives','negatives','false_positives','true_positives'):
        if result['baseline_replay'][field]!=report['selected']['test'][field]:raise ValueError('Frozen baseline replay mismatch: '+field)
    ref['baseline_sha256']=report['bundle_sha256'];ref['embedding_sha256']=report['provenance']['embedding_sha256'];import joblib
    tmp=path.with_suffix('.tmp');joblib.dump(ref,tmp,compress=3);os.replace(tmp,path);result.update(key=key,bundle_sha256=digest(path),baseline_sha256=ref['baseline_sha256'],cache=audit);atomic_json(rp,result);print(json.dumps(result,indent=2));print('V0.11c REFINEMENT COMPLETE; advisory only')
if __name__=='__main__':main()
