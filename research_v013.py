"""English-first CPU research. All models advisory. No personal email, provider mutations or benchmark tuning."""
import argparse,csv,hashlib,json,os,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,precision_score,recall_score,brier_score_loss,roc_auc_score,average_precision_score,accuracy_score
from acquire_v09 import digest,verify
from train_v09 import upper_error_bound
from research_v10 import atomic_json,group_records,partitions,cached_embeddings,strict_threshold,binary_metrics,infer
from research_v011b import load_prepared,task_data
from consolidated_v011 import verified_cache,read_json,summary
from refine_v011c import verified_matrix
from external_v10 import load_local
from research_v012 import screen_new,calibrated_head,probability,basic,structural as structure
from data_v011a import TOPICS,PRIORITY
from english_seed_v013 import seeds,priority_seeds,PARTS
from context_v013 import extract
from english_data_v013 import read_zenodo,read_nazario,likely_english
VERSION='v013.1'
PARENTS={'Communication':('Personal','Greetings','Content and discussions','Newsletter'),'Professional and education':('Academic','Work','Job and career','Events and invitations'),'Transactions and services':('Finance','Shopping','Travel','Customer support'),'Account and marketing':('Security','Account onboarding','Promotions'),'Other':('Other',)}

# Strict labelled import: no inferred labels, no personal Gmail annotations required.
def read_topic_csv(path,manifest,part):
    m=read_json(manifest)
    if digest(Path(path))!=m['sha256'] or m.get('language')!='en' or m.get('origin')!='human_annotated_real_email' or m.get('complete_topic_annotation') is not True or not all(str(m.get(k,'')).strip() for k in ('source','license','annotation_protocol','collection_period')):raise ValueError('Real topic corpus requires explicit complete annotation, English, provenance and SHA256')
    rows=[];csv.field_size_limit(5_000_000)
    with open(path,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not {'subject','body','topics','group'}<=set(reader.fieldnames or []):raise ValueError('Expected subject,body,topics,group')
        for r in reader:
            s=r['subject'].strip()[:1000];b=r['body'].strip()[:10000];text=(s+'\n'+b).strip()[:10000];labels=sorted(set(x.strip() for x in r['topics'].split('|') if x.strip()));priority=(r.get('importance') or '').strip() or None
            if not labels or not set(labels)<=set(TOPICS) or not r['group'].strip() or len(text)<10 or priority not in (None,*PRIORITY):raise ValueError('Invalid or incomplete real annotation')
            rows.append(dict(id=hashlib.sha256(text.encode()).hexdigest(),text=text,subject=s,body=b,topics=labels,importance=priority,group='real:'+m['source']+':'+r['group'],part=part,source=m['source'],origin=m['origin'],language='en'))
    if not rows:raise ValueError('Empty real corpus')
    return rows,m

def old_train(rows,splits):
    chosen=defaultdict(set)
    for task in ('topic','importance'):
        inds,_,_,parts,_,_=task_data(rows,splits,task)
        for j in inds[parts['train']]:chosen[int(j)].add(task)
    result=[];indices=[]
    for j,tasks in sorted(chosen.items()):
        r=rows[j];s,sep,b=r['text'].partition('\n');text=r['text'][:10000]
        if r['language']!='en':continue
        result.append(dict(r,subject=s if sep else '',body=b if sep else s,text=text,part='train',group='legacy:'+str(r['group']),topics=r['topics'] if 'topic' in tasks else None,importance=r['importance'] if 'importance' in tasks else None,partial_topic=True,subject_approximate=True));indices.append(j)
    return result,np.array(indices,dtype=int)

def isolate(rows):
    """Merge explicit families/groups with bounded approximate template components; quarantine all cross-split links.
    No random row fallback. Preserve group independence, even when class support is lost."""
    g=group_records([(r['text'],0) for r in rows]);parent=list(range(len(rows)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        for key in [('declared',r['group']),('approx',int(g[i]))]:
            if key in seen:
                a,b=root(i),root(seen[key]);parent[max(a,b)]=min(a,b)
            else:seen[key]=i
    groups=defaultdict(list)
    for i in range(len(rows)):groups[root(i)].append(i)
    keep=[];removed=Counter()
    for group,ii in groups.items():
        if len({rows[i]['part'] for i in ii})>1:
            removed['cross_partition_rows']+=len(ii);removed['cross_partition_groups']+=1;continue
        # Conflicting identical text from different annotations is never treated as independent evidence.
        signatures=defaultdict(set)
        for i in ii:
            r=rows[i];signatures[r['text']].add((tuple(r['topics']) if r['topics'] is not None else None,r['importance']))
        bad={k for k,v in signatures.items() if len(v)>1}
        for i in ii:
            if rows[i]['text'] in bad:removed['conflict_rows']+=1;continue
            rows[i]['audit_group']='group:'+str(group);keep.append(i)
    return np.array(sorted(keep),dtype=int),dict(removed)

def context_features(r):
    a=extract(r['subject'],r['body']);s=r['subject'];b=r['body']
    return np.array([np.log1p(len(s))/10,np.log1p(len(b))/10,min(len(a['actions']),4)/4,min(len(a['obligations']),4)/4,min(len(a['deadlines']),4)/4,float(a['promotion_cue']),float(a['priority']=='High'),float(a['priority']=='Important')],dtype=np.float32)

class EmailFeatures:
    def __init__(self):
        self.subject=TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=12000,sublinear_tf=True,dtype=np.float32)
        self.body=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=28000,sublinear_tf=True,dtype=np.float32)
    def fit(self,rows):
        self.subject.fit([r['subject'] or 'missing_subject' for r in rows]);self.body.fit([r['body'] or 'missing_body' for r in rows]);return self
    def transform(self,rows,x,kind):
        x=np.asarray(x,dtype=np.float32);ctx=np.stack([context_features(r) for r in rows])
        if kind=='semantic_context':return np.hstack([x,ctx])
        if kind!='separated_hybrid':raise ValueError('Unknown feature kind')
        return hstack([csr_matrix(x),csr_matrix(ctx),self.subject.transform([r['subject'] or 'missing_subject' for r in rows]),self.body.transform([r['body'] or 'missing_body' for r in rows])],format='csr')
    def blocks(self,dimension,kind):
        a=[('semantic',0,dimension),('context',dimension,dimension+8)]
        if kind=='separated_hybrid':
            n=len(self.subject.vocabulary_);a.extend([('subject',dimension+8,dimension+8+n),('body',dimension+8+n,dimension+8+n+len(self.body.vocabulary_))])
        return a

def axis_targets(rows,axis,label):
    yy=[]
    for r in rows:
        if axis=='topic':
            if r['topics'] is None or not r['topics'] or (r.get('partial_topic') and label not in r['topics']):yy.append(-1)
            else:yy.append(int(label in r['topics']))
        else:yy.append(-1 if r['importance'] is None else int(r['importance']==label))
    return np.array(yy)

def group_gate(y,p,g,target=.02):
    # Group-level bound: any false positive in an accepted group counts as an error.
    best=None
    for t in sorted(set([.5,.75,.9,.95,.98,.99,.995,1.000001]+list(map(float,p[p>=.5])))):
        mask=p>=t;accepted=set(g[mask]);errors=set(g[mask&(y==0)]);n=len(accepted);e=len(errors)
        if n and upper_error_bound(e,n)<=target:
            score=(int(np.sum(mask&(y==1))),-e,t)
            if best is None or score>best:best=score
    return float(best[2]) if best and best[0]>0 else 1.000001

def diag_threshold(y,p):
    ts=sorted(set([.01,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.000001]+list(map(float,np.quantile(p,np.linspace(0,1,21))))));return float(max(ts,key=lambda t:(f1_score(y,p>=t,zero_division=0),t)))

def fit_head(z,y,parts,groups):
    a,c,d,e=(parts[k][y[parts[k]]>=0] for k in PARTS)
    if any(len(set(y[ix]))!=2 for ix in (a,c,d,e)):return None
    if any(min(len(set(groups[ix][y[ix]==v])) for v in (0,1))<1 for ix in (a,c,d,e)):return None
    gc=Counter(groups[a]);w=np.array([1/np.sqrt(gc[g]) for g in groups[a]]);w/=w.mean()
    m=LogisticRegression(C=1,max_iter=500,class_weight='balanced',random_state=130).fit(z[a],y[a],sample_weight=w)
    cal=LogisticRegression(C=1,max_iter=300,random_state=130).fit(m.decision_function(z[c]).reshape(-1,1),y[c]);p=probability((m,cal),z[d]);t=diag_threshold(y[d],p)
    return {'model':(m,cal),'threshold':t,'strict_threshold':group_gate(y[d],p,groups[d]),'policy_f1':float(f1_score(y[d],p>=t,zero_division=0)),'policy_brier':float(brier_score_loss(y[d],p))}

def head_metrics(y,p,g,h):
    if len(set(y))<2:return {'rows':len(y),'status':'insufficient class support'}
    pred=p>=h['threshold'];strict=p>=h['strict_threshold'];accepted=set(g[strict]);err=set(g[strict&(y==0)])
    return {'rows':len(y),'positives':int(y.sum()),'f1':float(f1_score(y,pred,zero_division=0)),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),'roc_auc':float(roc_auc_score(y,p)),'average_precision':float(average_precision_score(y,p)),'brier':float(brier_score_loss(y,p)),'strict_accepted':int(strict.sum()),'strict_accepted_groups':len(accepted),'strict_errors':int((strict&(y==0)).sum()),'strict_group_error_upper_95':upper_error_bound(len(err),len(accepted)),'threshold':h['threshold'],'strict_threshold':h['strict_threshold']}

def train_axes(rows,x):
    parts={k:np.array([i for i,r in enumerate(rows) if r['part']==k],dtype=int) for k in (*PARTS,'external')};g=np.array([r['audit_group'] for r in rows]);f=EmailFeatures().fit([rows[i] for i in parts['train']]);kinds=('semantic_context','separated_hybrid');mat={k:f.transform(rows,x,k) for k in kinds};heads={};report={}
    for axis,labels in [('topic',TOPICS),('importance',PRIORITY)]:
        out={};chosen={}
        for label in labels:
            y=axis_targets(rows,axis,label);candidates={k:fit_head(mat[k],y,parts,g) for k in kinds};candidates={k:v for k,v in candidates.items() if v is not None}
            if not candidates:out[label]={'status':'SKIPPED: insufficient class support'};continue
            kind=max(candidates,key=lambda k:(candidates[k]['policy_f1'],-candidates[k]['policy_brier'],k));h=candidates[kind];h['kind']=kind;chosen[label]=h
            r={'status':'COMPLETE','selected':kind,'policy':{k:{'f1':v['policy_f1'],'brier':v['policy_brier']} for k,v in candidates.items()}}
            for part in ('test','external'):
                ix=parts[part];ix=ix[y[ix]>=0]
                if len(ix):r[part]=head_metrics(y[ix],probability(h['model'],mat[kind][ix]),g[ix],h)
            out[label]=r
        report[axis]={'trained_labels':len(chosen),'requested_labels':len(labels),'labels':out};heads[axis]=chosen
    bundle={'schema':VERSION,'features':f,'heads':heads,'embedding_dimension':int(x.shape[1]),'advisory_only':True}
    for axis,labels in [('topic',TOPICS),('importance',PRIORITY)]:
        if len(heads[axis])!=len(labels):continue
        for part in ('test','external'):
            ix=np.array([i for i in parts[part] if all(axis_targets([rows[i]],axis,l)[0]>=0 for l in labels)],dtype=int)
            if not len(ix):continue
            ys=np.column_stack([axis_targets(rows,axis,l)[ix] for l in labels]);ps=np.column_stack([probability(heads[axis][l]['model'],mat[heads[axis][l]['kind']][ix]) for l in labels]);ts=np.array([heads[axis][l]['threshold'] for l in labels]);strict=np.array([heads[axis][l]['strict_threshold'] for l in labels]);pred=ps>=ts
            if axis=='importance':pred=np.eye(len(labels),dtype=bool)[np.argmax(ps,axis=1)] # advisory only; not normalized multiclass probabilities
            agg={'rows':len(ix),'macro_f1':float(f1_score(ys,pred,average='macro',zero_division=0)),'micro_f1':float(f1_score(ys,pred,average='micro',zero_division=0)),'exact_match':float(np.mean(np.all(ys==pred,axis=1))),'suggestion_coverage':float(np.mean(pred.any(1))),'strict_coverage':float(np.mean((ps>=strict).any(1)))}
            if axis=='topic':
                yp=np.column_stack([ys[:,[labels.index(l) for l in ls]].any(1) for ls in PARENTS.values()]);pp=np.column_stack([pred[:,[labels.index(l) for l in ls]].any(1) for ls in PARENTS.values()]);agg['parent_macro_f1']=float(f1_score(yp,pp,average='macro',zero_division=0));agg['multilabel_rows']=int(np.sum(ys.sum(1)>1))
            report[axis][part+'_aggregate']=agg
    return bundle,report

def explain(bundle,row,x,axis,label):
    h=bundle['heads'][axis][label];f=bundle['features'];z=f.transform([row],np.asarray(x).reshape(1,-1),h['kind']);m,cal=h['model'];v=z.toarray()[0] if hasattr(z,'toarray') else z[0];weight=m.coef_[0];blocks={name:float(v[a:b]@weight[a:b]) for name,a,b in f.blocks(bundle['embedding_dimension'],h['kind'])};raw=float(m.intercept_[0]+sum(blocks.values()));p=float(probability(h['model'],z)[0]);return {'label':label,'probability':p,'suggested':p>=h['threshold'],'strict_candidate':p>=h['strict_threshold'],'raw_logit':raw,'intercept':float(m.intercept_[0]),'feature_block_contributions':blocks,'note':'Exact additive raw-logit contributions; calibrated probability is not causal explanation or certainty.'}

def enron_context(rows,x):
    """Fixed largest-group holdout on inspected historical Enron; never full-taxonomy training."""
    ix=np.array([i for i,r in enumerate(rows) if r['source']=='berkeley_enron' and len(r['topics'])==1],dtype=int)
    if not len(ix):return {'status':'SKIPPED: no mapped real labels'}
    rr=[]
    for i in ix:
        r=rows[i];s,sep,b=r['text'].partition('\n');rr.append(dict(r,subject=s if sep else '',body=b if sep else s))
    g=np.array([str(r['group']) for r in rr]);y=np.array([r['topics'][0] for r in rr]);labels=sorted(set(y));counts=Counter(g);largest=counts.most_common(1)[0][0];a=np.flatnonzero(g!=largest);b=np.flatnonzero(g==largest)
    if len(labels)<2 or set(y[a])!=set(labels) or set(y[b])!=set(labels):return {'status':'SKIPPED: insufficient largest-group support'}
    f=EmailFeatures().fit([rr[i] for i in a]);xx=x[ix];w=np.array([1/np.sqrt(counts[g[i]]) for i in a]);w/=w.mean();report={}
    for kind in ('semantic_context','separated_hybrid'):
        z=f.transform(rr,xx,kind);m=LogisticRegression(C=1,max_iter=500,class_weight='balanced',random_state=130).fit(z[a],y[a],sample_weight=w);report[kind]=summary(y[b],m.predict(z[b]),labels)
    majority=Counter(y[a]).most_common(1)[0][0]
    return {'status':'COMPLETE','train_rows':len(a),'test_rows':len(b),'train_groups':len(set(g[a])),'test_groups':len(set(g[b])),'majority_accuracy':float(np.mean(y[b]==majority)),'models':report,'note':'Previously inspected Enron coarse genres, largest-group sensitivity only; subject/body approximate. No selection or deployment.'}

def security_heads(old,x,groups,base):
    y=np.array([r[1] for r in old]);allparts=partitions(y,groups);eligible=np.array([likely_english(r[0]) for r in old]);parts={k:v[eligible[v]] for k,v in allparts.items()};text=[r[0] for r in old];z=np.hstack([x,np.stack([structure(t) for t in text])*.05]);a,c,d,e=(parts[k] for k in PARTS);heads={};report={'eligible_english_heuristic':int(eligible.sum()),'partitions':{k:len(v) for k,v in parts.items()},'note':'Original corpus mixed email/SMS and unknown language. Heuristic English subset; labels are corpus classes, not user consent. Original test is development replay.'}
    if any(set(y[ix])!={0,1,2} for ix in (a,c,d,e)):return heads,dict(report,status='SKIPPED: insufficient support')
    for axis,positive in [('phishing',1),('spam',2)]:
        yy=(y==positive).astype(int);candidates={};models={}
        for kind,mat in [('semantic',x),('semantic_structure',z)]:
            m=calibrated_head(mat,yy,parts);p=probability(m,mat[d]);t=diag_threshold(yy[d],p)
            if axis=='phishing':gate=strict_threshold(y[d],p,.005,.0025);score=basic(yy[d],p,gate['threshold']);rank=(int(gate['feasible_nonzero']),score['recall'],-score['brier']);t=gate['threshold']
            else:gate=None;score=basic(yy[d],p,t);rank=(score['macro_f1'],-score['brier'])
            candidates[kind]={'policy':score,'gate':gate};models[kind]=(rank,m,t,mat)
        k=max(models,key=lambda k:models[k][0]);_,m,t,mat=models[k];pt=probability(m,mat[e]);heads[axis]={'model':m,'kind':k,'threshold':t};report[axis]={'selected':k,'policy_candidates':candidates,'development_replay':basic(yy[e],pt,t)}
        if axis=='phishing':
            report[axis]['strict_replay']=binary_metrics(y[e],pt,t)
            report[axis]['exploratory_fixed_0_5']=basic(yy[e],pt,.5)
            for name,mask in [('nonphishing',y[e]!=1),('ham',y[e]==0)]:
                report[axis]['strict_replay'][name+'_group_false_flag_upper_95']=upper_error_bound(len(set(groups[e][mask&(pt>=t)])),len(set(groups[e][mask])))
    # Frozen comparison: same heuristic subset, no benchmark selection.
    _,p=infer(base,[text[i] for i in e],x[e]);report['frozen_phishing_replay']=binary_metrics(y[e],p,base['threshold']);return heads,report

def benchmark_metrics(rows,p,t):
    y=np.array([r['labels']['phishing'] for r in rows]);pred=p>=t
    if len(set(y))<2:return {'rows':len(y),'positives':int(y.sum()),'flagged':int(pred.sum()),'recall':float(pred[y==1].mean()) if np.any(y==1) else None,'fpr':float(pred[y==0].mean()) if np.any(y==0) else None,'roc_auc':None,'precision':None,'note':'One-class archive; no precision, accuracy or discrimination claim.'}
    result=basic(y,p,t);n=int(np.sum(y==0));fp=int(np.sum(pred&(y==0)));result['fpr_upper_95']=upper_error_bound(fp,n);g=np.array([r['family'] for r in rows]);result['family_count']=len(set(g));negative=set(g[y==0]);false=set(g[(y==0)&pred]);result['negative_family_any_false_flag_upper_95']=upper_error_bound(len(false),len(negative));return result

def save(path,obj):
    import joblib
    tmp=path.with_suffix('.tmp');joblib.dump(obj,tmp,compress=3);os.replace(tmp,path);return digest(path)

def main(argv=None,resource=None):
    p=argparse.ArgumentParser()
    for k in ('prepared','topic-run','embedding-dir','baseline','reference','output','public-root'):p.add_argument('--'+k,required=True)
    p.add_argument('--skip-external',action='store_true');p.add_argument('--skip-nazario',action='store_true');p.add_argument('--real-train');p.add_argument('--real-train-manifest');p.add_argument('--real-external');p.add_argument('--real-external-manifest');a=p.parse_args(argv);start=time.monotonic();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);verify(a.embedding_dir,'embedding')
    rows,splits,pr=load_prepared(a.prepared);tr=read_json(Path(a.topic_run)/'report.json')
    if (pr['records_sha256'],pr['splits_sha256'])!=(tr['prepared_sha256'],tr['splits_sha256']):raise ValueError('Prepared corpus provenance mismatch')
    tx,tk=verified_cache([(r['text'][:10000],0,r['id']) for r in rows],a.embedding_dir,Path(a.topic_run)/'embedding_cache');print('TOPIC CACHE VERIFIED',len(tx),flush=True)
    old,ox,oc=verified_matrix(a.reference,a.embedding_dir,a.baseline);base,br=load_local(a.baseline,a.embedding_dir);print('ORIGINAL PHISHING CACHE VERIFIED',len(ox),flush=True)
    result={'schema':VERSION,'resource':resource,'production_ready':False,'multilingual':'DEFERRED','cache':{'topic':len(tx),'phishing':len(ox),'topic_fingerprint':tk,'phishing_fingerprint':oc['fingerprint']},'external':{'status':'NOT REQUESTED'},'note':'No mailbox actions or personal data access. New topic model uses authored seeds and partial old positives; no real-mail accuracy claim without separate annotated data.'}
    legacy,ix=old_train(rows,splits);new=seeds()+priority_seeds();provenance={}
    for part,path,manifest in [('train',a.real_train,a.real_train_manifest),('external',a.real_external,a.real_external_manifest)]:
        if bool(path)!=bool(manifest):raise ValueError('Real corpus requires path and manifest')
        if path:
            rr,m=read_topic_csv(path,manifest,part)
            # Screen against prior prepared corpus and complete original security CSV before fitting.
            # Explicit source group is preserved for the later joint isolation step.
            screened,sc=screen_new([dict(r,labels={'topics':r['topics'],'importance':r['importance']},declared_group=r['group']) for r in rr],[r['text'] for r in rows],a.reference)
            rr=[dict(r,group=r['declared_group']) for r in screened];m['screening']=sc
            if not rr:raise ValueError('No real topic rows after screening')
            if m['source'] in {'imnim','triage','berkeley_enron','authored_v013'}:raise ValueError('Real source overlaps prior topics')
            provenance[part]=m;new+=rr
    if len(provenance)==2 and provenance['train']['source']==provenance['external']['source']:raise ValueError('Real external and train sources must differ')
    # Protect previous frozen topic examples from accidental new real-source overlap. Existing rows are reused only as training.
    full=legacy+new;keep,audit=isolate(full);newx=cached_embeddings([(r['text'][:10000],0) for r in new],a.embedding_dir,out/'english_topic_cache','cpu');xx=np.concatenate([tx[ix],newx]);trainrows=[full[i] for i in keep];bundle,report=train_axes(trainrows,xx[keep]);bundle['encoder_sha256']=digest(Path(a.embedding_dir)/'model.safetensors')
    result['topic_priority']={'origin_counts':dict(Counter(r['origin'] for r in trainrows)),'partitions':dict(Counter(r['part'] for r in trainrows)),'group_counts':{k:len({r['audit_group'] for r in trainrows if r['part']==k}) for k in (*PARTS,'external')},'isolation':audit,'real_sources':{k:{x:m[x] for x in ('source','license','collection_period','sha256','screening')} for k,m in provenance.items()},'metrics':report,'bundle_sha256':save(out/'english_topics.joblib',bundle),'note':'Authored families, legacy labels partial; old subject/body reconstructed approximately. Synthetic evaluation not independent real-world evidence. Strict gate group-level, insufficient evidence may reject all.'}
    result['enron_context_adaptation']=enron_context(rows,tx)
    print('ENGLISH TOPIC AND PRIORITY COMPLETE',flush=True);atomic_json(out/'report.json',result)
    g=group_records(old);heads,sr=security_heads(old,ox,g,base);result['english_security']=sr
    if heads:result['english_security']['bundle_sha256']=save(out/'english_security.joblib',{'schema':VERSION,'heads':heads,'encoder_sha256':bundle['encoder_sha256'],'advisory_only':True})
    print('ENGLISH SECURITY HEADS COMPLETE',flush=True);atomic_json(out/'report.json',result)
    if not a.skip_external:
        brs=read_zenodo(a.public_root);na=[];naudit={}
        if not a.skip_nazario:na,naudit=read_nazario(a.public_root)
        candidates=brs+na;protected=[r['text'] for r in rows]+[r[0] for r in old]+[r['text'] for r in new];retained,screen=screen_new(candidates,protected,a.reference)
        if not retained:result['external']={'status':'SKIPPED: all screened','screen':screen,'nazario_parse':naudit}
        else:
            ex=cached_embeddings([(r['text'],r['labels']['phishing']) for r in retained],a.embedding_dir,out/'english_external_cache','cpu');_,bp=infer(base,[r['text'] for r in retained],ex);pred={'frozen_v10':(bp,base['threshold'])}
            if 'phishing' in heads:
                h=heads['phishing'];z=ex if h['kind']=='semantic' else np.hstack([ex,np.stack([structure(r['text']) for r in retained])*.05]);pred['english_candidate']=(probability(h['model'],z),h['threshold'])
            metrics={}
            for key,mask in [('zenodo_all',[r['source']=='zenodo_v3' for r in retained]),('zenodo_generated',[r['source']=='zenodo_v3' and r['origin']=='generated_v3' for r in retained]),('zenodo_original',[r['source']=='zenodo_v3' and r['origin']=='original_v1' for r in retained]),('nazario_2025',[r['source']=='nazario_2025' for r in retained])]:
                ids=np.flatnonzero(mask)
                if len(ids):metrics[key]={k:benchmark_metrics([retained[i] for i in ids],v[ids],t) for k,(v,t) in pred.items()}
            result['external']={'status':'COMPLETE','screen':screen,'nazario_parse':naudit,'evaluated':len(retained),'retained_by_source':dict(Counter(r['source'] for r in retained)),'metrics':metrics,'independence_verified':False,'provenance':read_json(Path(a.public_root)/'PROVENANCE.json'),'note':'No external training/selection/tuning. Zenodo mainly synthetic; original-v1 provenance unverified, includes SMS. Nazario hand-labelled one-class archive, English heuristic; positive-only detection. Exact/prefix full-reference and approximate protected sample screening, not proof of independence.'}
        print('ENGLISH EXTERNAL EVALUATION COMPLETE',flush=True)
    result['elapsed_seconds']=round(time.monotonic()-start,3);atomic_json(out/'report.json',result);print(json.dumps(result,indent=2));print('V0.13 RESEARCH COMPLETE; advisory only',flush=True)
