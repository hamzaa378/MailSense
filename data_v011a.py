"""Public-data acquisition and dataset audit. No mailbox/network access except acquire.
Never execute downloaded code, open links in messages or extract tar members to disk.
"""
import argparse,csv,hashlib,json,re,tarfile,datetime as dt,collections,os
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr,parsedate_to_datetime
from pathlib import Path
import numpy as np
from acquire_v09 import digest
from research_v10 import atomic_json,group_records,partitions,template
from train_v09 import signature
from models_v09 import INTENTS
TOPICS=tuple(INTENTS)+('Events and invitations','Customer support')
PRIORITY=('High','Important','Normal','Low / informational')
SECURITY=('legitimate','spam','phishing')
SOURCES={
 'topics':('imnim/multiclass-email-classification','email_dataset.json','synthetic_seed'),
 'triage':('weijianzhg/email-triage-action-seed','data/train.parquet','synthetic_seed'),
}
MAP={'Business':'Work','Personal':'Personal','Promotions':'Promotions','Customer Support':'Customer support','Job Application':'Job and career','Finance & Bills':'Finance','Events & Invitations':'Events and invitations','Travel & Bookings':'Travel','Newsletters':'Newsletter','Reminders':None}
TRIAGE={'meeting_request':'Events and invitations','customer_support':'Customer support','finance':'Finance','travel':'Travel','newsletter':'Newsletter','promotion':'Promotions','personal':'Personal'}
ENRON_URL='https://bebop.berkeley.edu/enron/enron_with_categories.tar.gz'
ENRON_MAP={1:'Work',2:'Personal',3:'Work',4:None,5:'Job and career',6:'Work',7:None,8:None}

def sha(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()
def normalized(s):return ' '.join(str(s or '').split())
def record(source,origin,subject,body,topics=(),importance=None,security=None,action=None,lang='unknown',sender='',thread='',date='',raw_labels=None):
    subject=str(subject or '').strip()[:2000];body=str(body or '').strip()[:100000];text=(subject+'\n'+body).strip()
    if len(text)<10:raise ValueError('insufficient text')
    topics=sorted(set(topics))
    if set(topics)-set(TOPICS) or importance not in (None,*PRIORITY) or security not in (None,*SECURITY):raise ValueError('invalid annotation')
    return dict(id=sha(source+'\0'+text),content_sha256=sha(text),source=source,origin=origin,text=text,topics=topics,importance=importance,security=security,action=action,language=lang,sender_group=sha(sender.casefold()) if sender else '',thread_group=sha(source+'\0'+thread) if thread else '',date=date,raw_labels=raw_labels)

def topic_rows(path):
    data=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(data,list):raise ValueError('Expected JSON array')
    for r in data:
        # documented dataset fields; tolerate capitalization, but not unknown schemas
        r={k.casefold():v for k,v in r.items()};labels=r.get('labels',r.get('label',r.get('categories',r.get('category'))))
        if isinstance(labels,str):labels=[labels]
        if not isinstance(labels,list) or not labels or any(x not in MAP for x in labels):raise ValueError('Unexpected topic labels')
        body=r.get('body',r.get('email',r.get('content')))
        if not isinstance(body,str):raise ValueError('Missing email body')
        yield record('imnim','synthetic_seed',r.get('subject',''),body,[MAP[x] for x in labels if MAP[x]],lang='en',raw_labels=labels)

def triage_rows(rows):
    for r in rows:
        c=r['category'];p=r['priority'];action=r['action']
        if c not in (*TRIAGE,'spam','phishing','system_update','unknown') or p not in ('urgent','high','medium','low') or action not in ('reply','forward','archive','flag','mark_read','ignore'):raise ValueError('Unknown triage label')
        # No implication from a topic or action to actual security; synthetic spam/phishing kept separate.
        yield record('triage','synthetic_seed',r['subject'],r['body'],[TRIAGE[c]] if c in TRIAGE else [],{'urgent':'High','high':'High','medium':'Normal','low':'Low / informational'}[p],c if c in ('spam','phishing') else None,action,'en',raw_labels={'category':c,'priority':p,'source_round':str(r.get('source_round',''))})

def enron_rows(path):
    with tarfile.open(path,'r:gz') as t:
        # Pair files within directories, no extraction and no symlink following.
        items={m.name:m for m in t if m.isfile() and m.size<=2_000_000 and m.name.endswith(('.txt','.cats'))}
        for name,m in sorted(items.items()):
            if not name.endswith('.cats'):continue
            other=items.get(name[:-5]+'.txt')
            if other is None:continue
            labels=[]
            for line in t.extractfile(m).read().decode('ascii',errors='replace').splitlines():
                if re.fullmatch(r'\s*\d+\s*,\s*\d+\s*,\s*\d+\s*',line):labels.append(tuple(map(int,line.split(','))))
            if not labels:continue
            msg=BytesParser(policy=policy.default).parsebytes(t.extractfile(other).read());part=msg.get_body(preferencelist=('plain',)) if msg.is_multipart() else msg
            if part is None or part.get_content_type()!='text/plain':continue
            try:body=part.get_content()
            except Exception:continue
            # Only two annotators agreeing on coarse genre; no forced mapping for ambiguous logistic/empty messages.
            genres={b for a,b,n in labels if a==1 and n>=2};topics={ENRON_MAP.get(x) for x in genres}-{None}
            if len(topics)!=1 or len(genres)!=1:topics=set()
            try:date=parsedate_to_datetime(str(msg.get('Date',''))).date().isoformat()
            except Exception:date=''
            sender=parseaddr(str(msg.get('From','')))[1];thread=re.sub(r'^(?:(?:re|fw|fwd):\s*)+','',str(msg.get('Subject','')),flags=re.I).strip().casefold()
            try:r=record('berkeley_enron','human_annotated',msg.get('Subject',''),body,topics,lang='en',sender=sender,thread=thread,date=date,raw_labels=labels)
            except ValueError:continue
            # Retain duplicated annotation rows for conflict detection in the audit.
            yield r

def acquire(root,with_enron=False):
    from huggingface_hub import HfApi,hf_hub_download
    root=Path(root);root.mkdir(parents=True,exist_ok=True);api=HfApi()
    for key,(repo,name,origin) in SOURCES.items():
        folder=root/key;folder.mkdir(exist_ok=True);manifest=folder/'PROVENANCE.json'
        if manifest.exists():
            old=json.loads(manifest.read_text(encoding='utf-8'));revision=old['revision']
            if old['repo']!=repo:raise ValueError('source manifest mismatch')
        else:revision=api.repo_info(repo,repo_type='dataset').sha
        info=api.repo_info(repo,repo_type='dataset',revision=revision,files_metadata=True)
        hashes={}
        for filename in (name,'README.md'):
            p=Path(hf_hub_download(repo,filename,repo_type='dataset',revision=revision,local_dir=folder));h=digest(p)
            entry=next((s for s in info.siblings if s.rfilename==filename),None);expected=getattr(getattr(entry,'lfs',None),'sha256',None)
            if expected and expected!=h:raise ValueError('upstream checksum mismatch')
            hashes[filename]={'sha256':h,'upstream_lfs_verified':bool(expected)}
        atomic_json(manifest,dict(repo=repo,revision=revision,origin=origin,files=hashes));print(key,'ACQUIRED',revision,flush=True)
    if with_enron:
        import requests
        folder=root/'enron';folder.mkdir(exist_ok=True);p=folder/'enron.tar.gz';meta=folder/'PROVENANCE.json'
        if p.exists() and meta.exists() and digest(p)==json.loads(meta.read_text())['sha256']:return
        tmp=p.with_suffix('.partial');n=0
        with requests.get(ENRON_URL,stream=True,timeout=(30,120)) as response:
            response.raise_for_status()
            with tmp.open('wb') as f:
                for chunk in response.iter_content(65536):
                    n+=len(chunk)
                    if n>30_000_000:raise ValueError('archive size limit')
                    f.write(chunk)
        with tarfile.open(tmp,'r:gz') as archive:
            if not any(m.isfile() and m.name.endswith('.cats') for m in archive):raise ValueError('No annotations in archive')
        os.replace(tmp,p);atomic_json(meta,{'url':ENRON_URL,'sha256':digest(p),'origin':'human_annotated','upstream_hash':None});print('ENRON ACQUIRED',flush=True)

def verified(root,key,name):
    folder=Path(root)/key;meta=json.loads((folder/'PROVENANCE.json').read_text(encoding='utf-8'));p=folder/name
    if meta['repo']!=SOURCES[key][0] or not meta['revision'] or digest(p)!=meta['files'][name]['sha256']:raise ValueError('public corpus integrity mismatch')
    return p

def audit(rows):
    rows=list(rows);by=collections.defaultdict(list)
    for r in rows:by[sha(template(r['text']))].append(r)
    clean=[];conflicts=0;duplicates=0
    for group in by.values():
        if len({(tuple(r['topics']),r['importance'],r['security'],r['action']) for r in group})>1:conflicts+=len(group);continue
        # Prefer human origin, then deterministic id.
        group.sort(key=lambda r:(r['origin']!='human_annotated',r['id']));clean.append(group[0]);duplicates+=len(group)-1
    clean.sort(key=lambda r:r['id']);g=group_records([(r['text'],0,r['id']) for r in clean]) if clean else []
    # Merge approximate templates, sender and thread components; transitive linkage.
    parent=list(range(len(clean)));keys={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(clean):
        for key in [('template',str(g[i])),('sender',r['sender_group']),('thread',r['thread_group'])]:
            if not key[1]:continue
            if key in keys:
                a,b=root(i),root(keys[key]);parent[max(a,b)]=min(a,b)
            else:keys[key]=i
    for i,r in enumerate(clean):r['group']=clean[root(i)]['id']
    summary={'input':len(rows),'retained':len(clean),'duplicate_rows_removed':duplicates,'conflicting_rows_quarantined':conflicts,'groups':len({r['group'] for r in clean}),'by_origin':dict(collections.Counter(r['origin'] for r in clean)),'by_source':dict(collections.Counter(r['source'] for r in clean)),'topics':dict(collections.Counter(t for r in clean for t in r['topics'])),'importance':dict(collections.Counter(r['importance'] or 'unlabelled' for r in clean)),'security':dict(collections.Counter(r['security'] or 'unlabelled' for r in clean)),'language':dict(collections.Counter(r['language'] for r in clean)),'multi_topic':sum(len(r['topics'])>1 for r in clean),'missing_topic':sum(not r['topics'] for r in clean),'known_sender':sum(bool(r['sender_group']) for r in clean),'known_date':sum(bool(r['date']) for r in clean)}
    return clean,summary

def split_task(rows,task):
    # Topic primary only when unambiguous. Keep all labels in master records for future multilabel studies.
    pairs=[(r,r['topics'][0] if task=='topic' else r['importance']) for r in rows if (len(r['topics'])==1 if task=='topic' else r['importance'] is not None)]
    # Only synthetic seed partitioning here; human Enron held out by design. Groups crossing origins are excluded from seed.
    human={r['group'] for r in rows if r['origin']=='human_annotated'};seed=[(r,y) for r,y in pairs if r['origin']=='synthetic_seed' and r['group'] not in human]
    counts=collections.Counter(y for r,y in seed);eligible={y for y in counts if len({r['group'] for r,l in seed if l==y})>=6}
    selected=[(r,y) for r,y in seed if y in eligible];out={'supported':sorted(eligible),'unsupported':sorted((set(TOPICS) if task=='topic' else set(PRIORITY))-eligible),'seed_counts':dict(counts),'human_external_count':sum(r['origin']=='human_annotated' for r,y in pairs),'status':'NOT READY','partitions':{}}
    if len(eligible)<2:return out
    try:s=partitions([y for r,y in selected],[r['group'] for r,y in selected],seed=611)
    except ValueError as e:out['reason']=str(e);return out
    out['partitions']={k:[selected[i][0]['id'] for i in idx] for k,idx in s.items()};out['status']='SEED SPLIT READY; not real-mail validation';return out

def temporal(rows,cutoff):
    dt.date.fromisoformat(cutoff);known=[r for r in rows if r['date']];later={r['group'] for r in known if r['date']>=cutoff};return {'train':[r['id'] for r in known if r['date']<cutoff and r['group'] not in later],'test':[r['id'] for r in known if r['date']>=cutoff],'excluded_crossing_or_missing':len(rows)-sum(r['date']>=cutoff or (r['date']<cutoff and r['group'] not in later) for r in known)}

def source_holdout(rows,source):
    test=[r for r in rows if r['source']==source];groups={r['group'] for r in test}
    train=[r for r in rows if r['source']!=source and r['group'] not in groups]
    return {'train':[r['id'] for r in train],'test':[r['id'] for r in test],'excluded_linked':len(rows)-len(train)-len(test)}

def prepare(root,out):
    import pyarrow.parquet as pq
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=[verified(root,'topics',SOURCES['topics'][1]),verified(root,'triage',SOURCES['triage'][1])]
    rows=list(topic_rows(paths[0]))+list(triage_rows(pq.read_table(paths[1]).to_pylist()));p=root/'enron'/'enron.tar.gz'
    if p.exists():
        if digest(p)!=json.loads((p.parent/'PROVENANCE.json').read_text())['sha256']:raise ValueError('Enron hash mismatch')
        rows+=list(enron_rows(p));paths.append(p)
    clean,report=audit(rows);report['inputs']={str(p.name):digest(p) for p in paths};splits={t:split_task(clean,t) for t in ('topic','importance')};report['split_status']={k:{a:b for a,b in v.items() if a!='partitions'} for k,v in splits.items()};splits['source_holdouts']={s:source_holdout(clean,s) for s in sorted({r['source'] for r in clean})};splits['temporal_enron']=temporal([r for r in clean if r['source']=='berkeley_enron'],'2001-06-01');report['production_ready']=False;report['note']='Synthetic seed performance is not Gmail accuracy; sender and time metadata incomplete; approximate template grouping not exhaustive.'
    atomic_json(out/'records.json',clean);atomic_json(out/'splits.json',splits);report['records_sha256']=digest(out/'records.json');report['splits_sha256']=digest(out/'splits.json');atomic_json(out/'report.json',report);print(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);a=s.add_parser('acquire');a.add_argument('--root',required=True);a.add_argument('--with-enron',action='store_true');a=s.add_parser('prepare');a.add_argument('--root',required=True);a.add_argument('--output',required=True);a=p.parse_args()
    if a.cmd=='acquire':acquire(a.root,a.with_enron)
    else:prepare(a.root,a.output)
if __name__=='__main__':main()
