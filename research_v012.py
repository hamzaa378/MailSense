"""Consolidated CPU-only research: data, semantic transfer, quantization. No mailbox actions.
All downloaded text is inert. No links are opened. Old benchmark labels never select models.
"""
import argparse,csv,json,math,re,time,hashlib,os
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score,accuracy_score,balanced_accuracy_score,roc_auc_score,average_precision_score,brier_score_loss,confusion_matrix
from research_v10 import atomic_json,template,group_records,partitions,cached_embeddings,strict_threshold,binary_metrics
from train_v09 import signature
from acquire_v09 import digest,verify
from consolidated_v011 import verified_cache,read_json,summary
from research_v011b import load_prepared
from refine_v011c import verified_matrix
from external_v10 import load_local

RO_REPO='readerbench/ro-business-emails'
RO_AXES={'business':'Is Business-Related','action_required':'Needs Action from User','spam':'Is SPAM','automated':'Is Automatically Generated'}
VERSION='v012.1'

def acquire_ro(root):
    from huggingface_hub import HfApi,hf_hub_download
    root=Path(root);root.mkdir(parents=True,exist_ok=True);manifest=root/'PROVENANCE.json'
    if manifest.exists():
        m=read_json(manifest)
        if m['repo']!=RO_REPO:raise ValueError('Romanian source mismatch')
        for name,h in m['files'].items():
            if digest(root/name)!=h:raise ValueError('Romanian file hash mismatch')
        return m
    api=HfApi();info=api.repo_info(RO_REPO,repo_type='dataset',revision='refs/convert/parquet',files_metadata=True)
    files={}
    for entry in info.siblings:
        name=entry.rfilename
        if not name.endswith('.parquet'):continue
        if entry.size and entry.size>30_000_000:raise ValueError('Unexpected large parquet')
        p=Path(hf_hub_download(RO_REPO,name,repo_type='dataset',revision=info.sha,local_dir=root));h=digest(p)
        expected=getattr(getattr(entry,'lfs',None),'sha256',None)
        if expected and expected!=h:raise ValueError('Upstream hash mismatch')
        files[name]=h
    if not files:raise ValueError('No Romanian parquet files found')
    m={'repo':RO_REPO,'revision':info.sha,'files':files,'license':'Apache-2.0','origin':'human_annotated_business_email'};atomic_json(manifest,m);return m

def ro_row(row):
    body=row['data']['body'];choices=row['annotation']['choices'];labels={}
    for c in choices:
        if c['name'] in RO_AXES.values():
            k=next(k for k,v in RO_AXES.items() if v==c['name']);v=c['value']
            if v in (True,'True'):n=1
            elif v in (False,'False'):n=0
            else:continue
            if k in labels and labels[k]!=n:raise ValueError('Conflicting Romanian annotation')
            labels[k]=n
    if not isinstance(body,str):raise ValueError('Invalid Romanian body')
    return {'text':body.strip()[:10000],'subject':'','body':body.strip()[:10000],'labels':labels,'id':str(row['id']),'source':'ro_business','language':'ro'}

def load_ro(root):
    import pyarrow.parquet as pq
    root=Path(root);m=read_json(root/'PROVENANCE.json')
    if m['repo']!=RO_REPO:raise ValueError('Romanian source mismatch')
    rows=[]
    for name,h in sorted(m['files'].items()):
        if not name.endswith('.parquet') or digest(root/name)!=h:raise ValueError('Romanian provenance failure')
        for r in pq.read_table(root/name).to_pylist():rows.append(ro_row(r))
    return rows,m

def read_spear(path):
    required={'asunto','cuerpo_sanitizado','etiqueta'};csv.field_size_limit(20_000_000)
    with open(path,encoding='utf-8-sig',newline='') as f:
        choices=[]
        for sep in (';',','):
            f.seek(0);h=[x.strip().casefold() for x in next(csv.reader(f,delimiter=sep),[])]
            if required<=set(h) and len(h)==len(set(h)):choices.append(sep)
        if len(choices)!=1:raise ValueError('Expected public SpearPhishMX CSV: asunto,cuerpo_sanitizado,etiqueta')
        f.seek(0);reader=csv.DictReader(f,delimiter=choices[0]);names={x.strip().casefold():x for x in reader.fieldnames}
        rows=[]
        for r in reader:
            if None in r or any(v is None for v in r.values()):raise ValueError('Ragged SpearPhishMX CSV')
            label=r[names['etiqueta']].strip()
            if label not in ('0','1'):raise ValueError('Invalid SpearPhishMX label')
            s=r[names['asunto']].strip()[:2000];b=r[names['cuerpo_sanitizado']].strip()[:10000];t=(s+'\n'+b).strip()[:10000]
            rows.append({'text':t,'subject':s,'body':b,'labels':{'spear_phishing':int(label)},'source':'spearphishmx_v2','language':'es'})
    return rows

def screen_new(rows,protected,reference=None):
    """Exact/prefix overlap with protected data and full original corpus; approximate connected groups with protected data."""
    counts=Counter(input=len(rows));keys=set();prefix=set()
    for t in protected:
        keys.add(template(t));prefix.add(signature(t))
    if reference:
        csv.field_size_limit(20_000_000)
        # Store only target signatures, not 365k full strings.
        target_keys={template(r['text']) for r in rows};target_prefix={signature(r['text']) for r in rows}
        with open(reference,encoding='utf-8-sig',newline='') as f:
            rd=csv.DictReader(f)
            if 'text' not in (rd.fieldnames or []):raise ValueError('Reference text column missing')
            for r in rd:
                t=(r['text'] or '')[:10000].strip()
                if not t:continue
                counts['reference_rows']+=1;k=template(t);s=signature(t)
                if k in target_keys:keys.add(k)
                if s in target_prefix:prefix.add(s)
    by=defaultdict(list)
    for r in rows:
        t=r['text']
        if len(t)<10:counts['short']+=1;continue
        k=template(t)
        if not k or k in keys or signature(t) in prefix:counts['protected_overlap']+=1;continue
        by[k].append(r)
    clean=[]
    for v in by.values():
        if len({json.dumps(r['labels'],sort_keys=True) for r in v})>1:counts['conflicts']+=len(v);continue
        counts['duplicates']+=len(v)-1;clean.append(v[0])
    if not clean:return [],dict(counts)
    texts=[r['text'] for r in clean]+list(protected);g=group_records([(t,0) for t in texts]);blocked=set(g[len(clean):]);out=[]
    for r,group in zip(clean,g):
        if group in blocked:counts['approx_protected_overlap']+=1;continue
        out.append(dict(r,group=str(group)))
    counts['retained']=len(out);counts['groups']=len({r['group'] for r in out});return out,dict(counts)

def group_audit(rows):
    g=Counter(str(r['group']) for r in rows);n=len(rows)
    return {'rows':n,'groups':len(g),'largest_group':max(g.values(),default=0),'largest_fraction':max(g.values(),default=0)/max(n,1),'top_group_sizes':sorted(g.values(),reverse=True)[:10]}

def split4(y,g):
    y=np.asarray(y);g=np.asarray(g);classes=set(y)
    if len(classes)<2 or min(len(set(g[y==c])) for c in classes)<4:raise ValueError('Insufficient class-group support')
    for seed in (120,121,122,123,124):
        folds=[b for _,b in StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,g)]
        if all(set(y[b])==classes and len(b)<=len(y)*.55 for b in folds):
            if len(set(np.concatenate(folds)))!=len(y):raise ValueError('Split coverage failure')
            if any(set(g[a])&set(g[b]) for i,a in enumerate(folds) for b in folds[i+1:]):raise ValueError('Split leakage')
            return dict(zip(('train','calibration','policy','test'),folds))
    raise ValueError('No balanced group-disjoint four-way split')

def structural(text):
    # Raw text only; no dataset annotation/derived post-label attributes or URLs followed.
    return np.array([np.log1p(len(text)),np.log1p(len(text.split())),np.log1p(len(re.findall(r'https?://|hxxps?://|www\.|\[\.\]',text,re.I))),np.log1p(text.count('!')),np.log1p(text.count('?')),sum(c.isdigit() for c in text)/max(1,len(text)),sum(c.isupper() for c in text)/max(1,len(text)),np.log1p(text.count('\n'))],dtype=np.float32)

def features(rows,x,kind):
    return x if kind=='semantic' else np.column_stack([x,np.array([structural(r['text']) for r in rows])*.05])

def basic(y,p,t=.5):
    pred=p>=t;cm=confusion_matrix(y,pred,labels=[0,1]);tn,fp,fn,tp=cm.ravel();return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'precision':float(tp/max(1,tp+fp)),'recall':float(tp/max(1,tp+fn)),'fpr':float(fp/max(1,fp+tn)),'roc_auc':float(roc_auc_score(y,p)),'average_precision':float(average_precision_score(y,p)),'brier':float(brier_score_loss(y,p)),'confusion':cm.tolist(),'threshold':float(t)}

def calibrated_head(x,y,parts,extra=None):
    a,c=parts['train'],parts['calibration'];tx=x[a];ty=y[a];w=np.ones(len(a))
    if extra is not None:
        ex,ey=extra;tx=np.concatenate([tx,ex]);ty=np.concatenate([ty,ey]);w=np.r_[np.ones(len(a)),np.full(len(ey),len(a)/len(ey))]
    m=LogisticRegression(C=1,max_iter=500,class_weight='balanced',random_state=120).fit(tx,ty,sample_weight=w)
    cal=LogisticRegression(C=1,max_iter=300,random_state=120).fit(m.decision_function(x[c]).reshape(-1,1),y[c]);return m,cal

def probability(model,x):
    m,c=model;return c.predict_proba(m.decision_function(x).reshape(-1,1))[:,1]

def experiment(rows,x,axis,source=None):
    idx=np.array([i for i,r in enumerate(rows) if axis in r['labels']],dtype=int);rr=[rows[i] for i in idx];xx=x[idx];y=np.array([r['labels'][axis] for r in rr]);g=np.array([r['group'] for r in rr]);audit=group_audit(rr)
    try:parts=split4(y,g)
    except ValueError as e:return {'status':'SKIPPED','reason':str(e),'group_audit':audit},None
    candidates={};models={};pidx=parts['policy'];tidx=parts['test']
    for kind in ('semantic','semantic_structure'):
        z=features(rr,xx,kind)
        for transfer in (False,True) if source is not None and kind=='semantic' else (False,):
            name=kind+('_source_transfer' if transfer else '');m=calibrated_head(z,y,parts,source if transfer else None);p=probability(m,z[pidx]);# fixed .5 policy selection, no test search
            candidates[name]=basic(y[pidx],p);models[name]=(m,kind)
    selected=max(candidates,key=lambda k:(candidates[k]['macro_f1'],-candidates[k]['brier'],k));m,kind=models[selected];z=features(rr,xx,kind);p=probability(m,z[pidx]);pt=probability(m,z[tidx]);gate=strict_threshold(y[pidx],p,.005,.0025) if axis=='spear_phishing' else None
    result={'status':'COMPLETE','axis':axis,'selected':selected,'policy_candidates':candidates,'test':basic(y[tidx],pt),'group_audit':audit,'partitions':{k:{'rows':len(v),'groups':len(set(g[v])),'classes':dict(Counter(map(str,y[v])))} for k,v in parts.items()},'note':'Within-corpus group-disjoint test; approximate template grouping, not source independence. No deployment.'}
    if gate:result['strict_gate']=gate;result['strict_test']=binary_metrics(y[tidx],pt,gate['threshold'])
    return result,(m,kind,idx[tidx])

def enron_audit(rows,x):
    h=np.array([i for i,r in enumerate(rows) if r['source']=='berkeley_enron' and len(r['topics'])==1]);rr=[rows[i] for i in h];audit=group_audit(rr);audit['sender_groups']=len({r['sender_group'] for r in rr if r.get('sender_group')});audit['thread_groups']=len({r['thread_group'] for r in rr if r.get('thread_group')});audit['status']='UNBALANCED; do not split connected group' if audit['largest_fraction']>.55 else 'group structure acceptable for further checks'
    y=np.array([r['topics'][0] for r in rr]);g=np.array([str(r['group']) for r in rr]);classes=sorted(set(y))
    audit['class_group_support']={c:len(set(g[y==c])) for c in classes};audit['largest_sender_group']=max(Counter(r['sender_group'] for r in rr if r.get('sender_group')).values(),default=0);audit['largest_thread_group']=max(Counter(r['thread_group'] for r in rr if r.get('thread_group')).values(),default=0)
    if len(classes)<2 or len(set(g))<2:return audit
    largest=Counter(g).most_common(1)[0][0];a=np.flatnonzero(g!=largest);b=np.flatnonzero(g==largest)
    if set(y[a])==set(y[b])==set(classes):
        counts=Counter(g[a]);weights=np.array([1/np.sqrt(counts[k]) for k in g[a]]);weights/=weights.mean();pred={}
        for mode,w in [('class_balanced',None),('class_and_group_balanced',weights)]:
            m=LogisticRegression(C=1,max_iter=500,class_weight='balanced',random_state=120).fit(x[h[a]],y[a],sample_weight=w);pred[mode]=summary(y[b],m.predict(x[h[b]]),classes)
        audit['largest_group_holdout']={'train':len(a),'test':len(b),'models':pred,'majority_train_label':Counter(y[a]).most_common(1)[0][0],'note':'Fixed development-only sensitivity experiment on previously inspected Enron; one test group, not independent evidence; no model selection.'}
    else:audit['largest_group_holdout']={'status':'SKIPPED: class support missing'}
    return audit

def save_bundle(path,heads,embedding):
    import joblib
    tmp=path.with_suffix('.tmp');joblib.dump({'schema':VERSION,'heads':heads,'encoder_sha256':digest(Path(embedding)/'model.safetensors'),'advisory_only':True},tmp,compress=3);os.replace(tmp,path);return digest(path)

def main(argv=None,resource=None):
    p=argparse.ArgumentParser();
    for k in ('prepared','topic-run','embedding-dir','baseline','external-run','reference','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--spear-csv');p.add_argument('--romanian-dir');p.add_argument('--benchmark',action='store_true');p.add_argument('--onnx',action='store_true');a=p.parse_args(argv);start=time.monotonic();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    verify(a.embedding_dir,'embedding');rows,splits,source=load_prepared(a.prepared);tr=read_json(Path(a.topic_run)/'report.json')
    if source['records_sha256']!=tr['prepared_sha256'] or source['splits_sha256']!=tr['splits_sha256']:raise ValueError('Prepared corpus mismatch')
    x,key=verified_cache([(r['text'][:10000],0,r['id']) for r in rows],a.embedding_dir,Path(a.topic_run)/'embedding_cache');print('TOPIC CACHE VERIFIED',len(x),flush=True)
    extroot=Path(a.external_run);sr=read_json(extroot/'report.json');sa=read_json(extroot/'screen'/'report.json');sp=extroot/'screen'/'screened.json';base,br=load_local(a.baseline,a.embedding_dir)
    if digest(sp)!=sa['screened_sha256'] or sa!=sr['screening'] or digest(Path(a.reference))!=br['provenance']['dataset_sha256'] or sa['reference_sha256']!=br['provenance']['dataset_sha256']:raise ValueError('Reference or SpaPhish provenance mismatch')
    spa=read_json(sp);sx,skey=verified_cache([(r['text'],{'legitimate':0,'phishing':1}[r['label']]) for r in spa],a.embedding_dir,extroot/'embedding_cache');print('SPAPHISH CACHE VERIFIED',len(sx),flush=True)
    result={'schema':VERSION,'resource':resource,'production_ready':False,'cache':{'topic':len(x),'spaphish':len(sx),'topic_key':key,'spanish_key':skey},'enron_group_audit':enron_audit(rows,x),'romanian':{'status':'NOT SUPPLIED'},'spearphish':{'status':'NOT SUPPLIED'},'cpu_benchmark':{'status':'NOT REQUESTED'},'note':'No local annotation, mailbox actions or GPU. Previously inspected SpaPhish only frozen replay; no benchmark tuning.'}
    protected=[r['text'][:10000] for r in rows]+[r['text'] for r in spa]
    if a.romanian_dir:
        new,m=load_ro(a.romanian_dir);rr,screen=screen_new(new,protected,a.reference);result['romanian']={'provenance':m,'screen':screen,'tasks':{}}
        if rr:
            rx=cached_embeddings([(r['text'],0) for r in rr],a.embedding_dir,out/'romanian_cache','cpu');heads={}
            for axis in RO_AXES:
                r,chosen=experiment(rr,rx,axis);result['romanian']['tasks'][axis]=r
                if chosen:heads[axis]={'model':chosen[0],'features':chosen[1]}
            if heads:result['romanian']['bundle_sha256']=save_bundle(out/'romanian_heads.joblib',heads,a.embedding_dir)
            protected.extend(r['text'] for r in rr)
        print('ROMANIAN STAGE COMPLETE',flush=True);atomic_json(out/'report.json',result)
    if a.spear_csv:
        new=read_spear(a.spear_csv);ss,screen=screen_new(new,protected,a.reference);result['spearphish']={'source_doi':'10.17632/h4bxjk84jb.2','sha256':digest(Path(a.spear_csv)),'screen':screen,'status':'SKIPPED: no records'}
        if ss:
            ex=cached_embeddings([(r['text'],r['labels']['spear_phishing']) for r in ss],a.embedding_dir,out/'spear_cache','cpu');old,ox,audit=verified_matrix(a.reference,a.embedding_dir,a.baseline);oy=np.array([r[1] for r in old]);og=group_records(old);parts=partitions(oy,og);train=parts['train'];result['cache']['original_phishing']=len(ox);r,chosen=experiment(ss,ex,'spear_phishing',(ox[train],(oy[train]==1).astype(int)));result['spearphish'].update(r)
            if chosen:
                m,kind,ti=chosen;from research_v10 import infer
                result['spearphish']['bundle_sha256']=save_bundle(out/'spear_head.joblib',{'spear_phishing':{'model':m,'features':kind,'strict_gate':r['strict_gate']}},a.embedding_dir)
                labels=np.array([ss[i]['labels']['spear_phishing'] for i in ti]);_,bp=infer(base,[ss[i]['text'] for i in ti],ex[ti]);result['spearphish']['frozen_baseline_test']=basic(labels,bp,base['threshold']);sy=np.array([int(r['label']=='phishing') for r in spa]);result['spearphish']['spaphish_development_replay']=basic(sy,probability(m,features(spa,sx,kind)));result['spearphish']['source_retention_development_replay']=basic((oy[parts['test']]==1).astype(int),probability(m,features([{'text':old[i][0]} for i in parts['test']],ox[parts['test']],kind)));result['spearphish']['note']+=' SpaPhish and original test replays are development only; not used to select candidates.'
        print('SPEARPHISH STAGE COMPLETE',flush=True);atomic_json(out/'report.json',result)
    if a.benchmark or a.onnx:
        from cpu_benchmark_v012 import benchmark
        result['cpu_benchmark']=benchmark(a.embedding_dir,out/'cpu_benchmark',onnx=a.onnx)
    result['elapsed_seconds']=round(time.monotonic()-start,3);atomic_json(out/'report.json',result);print(json.dumps(result,indent=2));print('V0.12 CONSOLIDATED RESEARCH COMPLETE; advisory only',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--acquire-ro',required=True);a=p.parse_args();print(json.dumps(acquire_ro(a.acquire_ro),indent=2))
